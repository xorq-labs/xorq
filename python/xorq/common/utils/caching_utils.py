from __future__ import annotations

import functools
import inspect
import os
import pathlib
import sys
from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import toolz
from attrs import field, frozen
from attrs.validators import instance_of

from xorq.backends._lazy import LazyBackend
from xorq.common.enums import BackendName
from xorq.common.exceptions import XorqError
from xorq.common.utils.env_utils import maybe_substitute_env_var
from xorq.common.utils.session_utils import is_session_held
from xorq.config import default_backend, env_config
from xorq.expr.relations import CachedNode, Read
from xorq.vendor.ibis import BaseBackend
from xorq.vendor.ibis.backends.profiles import normalize_connect_arguments
from xorq.vendor.ibis.expr import operations as ops


def get_xorq_cache_dir() -> pathlib.Path:
    # NOTE: modifying env var XORQ_CACHE_DIR won't have any impact after first import
    if path := env_config.XORQ_CACHE_DIR:
        return Path(path).expanduser()

    name = "xorq"
    if sys.platform == "win32":
        return Path(os.path.normpath(os.environ["LOCALAPPDATA"])).joinpath(
            name, "cache"
        )
    else:
        return Path(os.getenv("XDG_CACHE_HOME", f"~/.cache/{name}")).expanduser()


@frozen
class _ConnectConfig:
    """A backend's connect call as its profile records it: arguments bound to
    ``do_connect``'s parameters with defaults applied, then normalised as
    ``Profile.from_con`` normalises them (``normalize_connect_arguments``),
    with ``${ENV}`` references resolved.

    It reads like a ``Profile`` (``con_name``, ``kwargs_tuple``), so
    ``is_session_held`` takes it, and it is built without connecting a lazy
    backend or touching the network. ``kwargs_tuple`` holds resolved secrets,
    so it is kept out of the repr. It still takes part in equality, so pytest's
    field-by-field diff of two unequal configs prints it; compare keys, whose
    failure diff shows only reprs.
    """

    backend_cls: type
    kwargs_tuple: tuple[tuple[str, Any], ...] = field(repr=False)
    can_reconnect: bool

    @property
    def con_name(self) -> str:
        return self.backend_cls.name

    @classmethod
    def from_backend(cls, backend: BaseBackend) -> _ConnectConfig:
        match backend:
            case LazyBackend() if not backend.is_connected:
                # What the deferred connect() will be called with; it resolves
                # env references as BaseBackend.__init__ does, on connect.
                read = functools.partial(object.__getattribute__, backend)
                backend_cls = read("_backend_cls")
                args = tuple(map(_resolve_env_reference, read("_args")))
                kwargs = toolz.valmap(_resolve_env_reference, read("_kwargs"))
                can_reconnect = True
            case _:
                # BaseBackend.__init__ stored these already resolved.
                backend_cls = backend.__class__
                args = backend._con_args  # xorq-style: disable=protected-access
                kwargs = backend._con_kwargs  # xorq-style: disable=protected-access
                can_reconnect = getattr(backend, "_can_reconnect", True)
        arguments = normalize_connect_arguments(
            backend_cls.name, _bind_connect_arguments(backend_cls, args, kwargs)
        )
        return cls(
            backend_cls=backend_cls,
            kwargs_tuple=tuple(
                sorted(
                    (name, _canonical(_resolve_database(backend_cls, name, value)))
                    for name, value in arguments.items()
                )
            ),
            can_reconnect=can_reconnect,
        )


def _resolve_env_reference(value: Any) -> Any:
    """``value`` with a ``${ENV}`` reference resolved, as connecting would.

    Only a missing variable becomes an ``XorqError``; a malformed value (a bare
    ``"$"``) raises what connecting would raise."""
    try:
        return maybe_substitute_env_var(value)
    except KeyError as missing:
        # Name the variable only: never echo connect values, which hold secrets.
        raise XorqError(
            f"Environment variable {missing.args[0]!r} referenced by a "
            "connection's arguments is not set"
        ) from None


def _bind_connect_arguments(
    backend_cls: type, args: tuple, kwargs: dict[str, Any]
) -> dict[str, Any]:
    """``args`` and ``kwargs`` by ``do_connect`` parameter name, defaults applied
    so an omitted default equals a passed one."""
    signature = inspect.signature(backend_cls.do_connect)
    try:
        bound = signature.bind(None, *args, **kwargs)  # None stands in for self
    except TypeError:
        return {"args": args, **kwargs}
    bound.apply_defaults()
    self_name, *_ = signature.parameters
    return toolz.dissoc(bound.arguments, self_name)


def _resolve_database(backend_cls: type, name: str, value: Any) -> Any:
    """A local file database as its absolute path, so one file named relatively,
    absolutely or as a ``Path`` is one database. In-memory names (":memory:",
    ":memory:<name>") and URIs ("file:", "md:") stay as spelled; so does a
    relative name that parses as one ("data:x.db"), which then keys apart
    from the same file's absolute path (the safe direction). A relative path
    resolves against the cwd now, not when the backend connected."""
    match (backend_cls.name, name, value):
        case (BackendName.SQLITE | BackendName.DUCKDB, "database", str() | Path()):
            text = str(value)
            if not text or text.startswith(":") or _has_uri_scheme(text):
                return text
            return str(Path(text).resolve())
        case _:
            return value


def _has_uri_scheme(text: str) -> bool:
    # A one-letter "scheme" is a Windows drive ("C:\..."), not a URI.
    return len(urlsplit(text).scheme) > 1


def _canonical(value: Any) -> Hashable:
    """``value`` as a hashable, order-independent equivalent."""
    match value:
        case Mapping():
            return tuple(sorted((str(k), _canonical(v)) for k, v in value.items()))
        case list() | tuple():
            return tuple(map(_canonical, value))
        case set() | frozenset():
            return tuple(sorted(map(repr, value)))
        case Path():
            return str(value)
        case _:
            # isinstance(value, Hashable) holds for a frozen class holding
            # a list, which still fails to hash: only hashing tells.
            try:
                hash(value)
            except TypeError:
                return repr(value)
            return value


def database_key(backend: BaseBackend) -> tuple[str, Any]:
    """Which persistent tables ``backend`` names: backends with one key see the
    same persistent tables under the same names, so one query may read tables
    of all of them.

    Objects local to one connection are not covered: temporary tables, files
    registered with ``read_parquet``/``read_csv`` on one connection, ``ATTACH``
    or ``USE`` issued after connecting.

    A backend that holds its tables in its session (pandas, datafusion,
    in-memory sqlite or duckdb), or that was built around an existing
    connection (``from_connection``, which records no connect arguments), is
    identified by that connection alone. Any other is identified by its class
    and its connect arguments, normalised (see ``_ConnectConfig``): bound to
    ``do_connect``'s parameters with defaults applied, ``**kwargs`` flattened,
    a string port read as an int, ``${ENV}`` references resolved, and a local
    sqlite/duckdb database file made absolute. So positional vs keyword, an
    omitted vs an explicit default, a profile's ``get_con()`` vs the original
    call, and a relative vs an absolute path to one file share a key.

    Any other difference in the arguments splits the key, even when both
    reach one database: a default spelled out differently (postgres
    ``host=None`` vs ``"localhost"``), a client-side option (``autocommit``,
    sqlite ``type_map``, duckdb ``threads``), a sqlite ``file:`` URI vs its
    plain path. Split keys are the safe direction: fuse keeps the sources
    apart and ``find_backend`` raises, naming ``into_backend()``. A different
    role, warehouse or user splits it on purpose, since those can change
    which rows a query sees.

    Arguments whose meaning ambient state fixes at connect time are keyed as
    spelled, so two databases can share a key: a relative sqlite/duckdb path
    resolves against the cwd when the key is computed, not when the backend
    connected; a relative pyiceberg ``warehouse_path`` is not resolved; postgres
    ``host``/``database`` left ``None`` read ``PG*`` variables at connect.
    Never connects a lazy backend.
    """
    config = _ConnectConfig.from_backend(backend)
    match config:
        case _ConnectConfig(can_reconnect=False):
            return ("session", _session_id(backend))
        case _ if is_session_held(config):
            return ("session", _session_id(backend))
        case _:
            # the config itself, so its repr keeps resolved secrets hidden
            return ("db", config)


def _session_id(backend: BaseBackend) -> int:
    """The connection holding ``backend``'s session: clones share its ``con``.
    An unconnected lazy backend has no session yet, so it is its own."""
    match backend:
        case LazyBackend() if not backend.is_connected:
            return id(backend)
        case _:
            return id(getattr(backend, "con", backend))


def _profile_order(backend: BaseBackend) -> tuple[int, int]:
    """Earliest profile first; a profile-less backend (``Profile.from_con``
    records none for xorq_flight) sorts after the rest."""
    match backend._profile:  # xorq-style: disable=protected-access
        case None:
            return (1, 0)
        case profile:
            return (0, profile.idx)


def find_backend(op: ops.Node, use_default=False) -> tuple[BaseBackend, bool]:
    """Return the backend that executes ``op`` and whether ``op`` has an unbound table.

    Raises
    ------
    XorqError
        If ``op`` reads tables from more than one database (see
        ``database_key``): no single backend can execute it.
    """
    node_types = (
        ops.UnboundTable,
        ops.DatabaseTable,
        ops.SQLQueryResult,
        CachedNode,
        Read,
    )
    tables = tuple(op.find(node_types))
    has_unbound = any(isinstance(table, ops.UnboundTable) for table in tables)
    found = tuple(
        {
            id(table.source): table.source
            for table in tables
            if not isinstance(table, ops.UnboundTable)
        }.values()
    )
    match found:
        case () if use_default:
            return default_backend(), has_unbound
        case ():
            raise XorqError("Expression depends on no backends")
        case (backend,):
            return backend, has_unbound
        case _:
            keys = frozenset(map(database_key, found))
            if len(keys) > 1:
                raise XorqError(
                    f"Expression reads tables from {len(keys)} different "
                    "databases; no single backend can run it. Move tables into "
                    "one backend with into_backend() first."
                )
            # Connections to one database are interchangeable: take the
            # earliest profile so the choice does not depend on hash order.
            return min(found, key=_profile_order), has_unbound


@frozen
class CacheKey:
    """A cache key paired with the storage parameters needed to locate its file."""

    key: str = field(validator=instance_of(str))
    relative_path: str = field(validator=instance_of(str))
