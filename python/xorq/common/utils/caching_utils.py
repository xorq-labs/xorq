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
class ConnectConfig:
    """A backend's connect call as ``do_connect`` sees it: arguments bound to
    their parameter names with defaults applied, ``**kwargs`` flattened, and
    ``${ENV}`` references resolved.

    It reads like a ``Profile`` (``con_name``, ``kwargs_tuple``), so
    ``is_session_held`` takes it, and it is built without connecting a lazy
    backend or touching the network.
    """

    backend_cls: type
    kwargs_tuple: tuple[tuple[str, Any], ...]
    can_reconnect: bool

    @property
    def con_name(self) -> str:
        return self.backend_cls.name

    @classmethod
    def from_backend(cls, backend: BaseBackend) -> ConnectConfig:
        match backend:
            case LazyBackend() if not backend.is_connected:
                # What the deferred connect() will be called with; it resolves
                # env references as BaseBackend.__init__ does, on connect.
                read = functools.partial(object.__getattribute__, backend)
                backend_cls = read("_backend_cls")
                args = tuple(map(maybe_substitute_env_var, read("_args")))
                kwargs = toolz.valmap(maybe_substitute_env_var, read("_kwargs"))
                can_reconnect = True
            case _:
                # BaseBackend.__init__ stored these already resolved.
                backend_cls = backend.__class__
                args = backend._con_args  # xorq-style: disable=protected-access
                kwargs = backend._con_kwargs  # xorq-style: disable=protected-access
                can_reconnect = getattr(backend, "_can_reconnect", True)
        arguments = _bind_connect_arguments(backend_cls, args, kwargs)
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


def _bind_connect_arguments(
    backend_cls: type, args: tuple, kwargs: dict[str, Any]
) -> dict[str, Any]:
    """``args`` and ``kwargs`` by ``do_connect`` parameter name, defaults applied
    (so an omitted default equals a passed one) and ``**kwargs`` flattened."""
    signature = inspect.signature(backend_cls.do_connect)
    try:
        bound = signature.bind(None, *args, **kwargs)  # None stands in for self
    except TypeError:
        return {"args": args, **kwargs}
    bound.apply_defaults()
    self_name, *_ = signature.parameters
    var_keyword = next(
        (
            parameter.name
            for parameter in signature.parameters.values()
            if parameter.kind is inspect.Parameter.VAR_KEYWORD
        ),
        None,
    )
    return {
        name: value
        for name, value in bound.arguments.items()
        if name not in (self_name, var_keyword)
    } | bound.arguments.get(var_keyword, {})


def _resolve_database(backend_cls: type, name: str, value: Any) -> Any:
    """A local file database as its resolved path, so one file named relatively,
    absolutely or as a ``Path`` is one database. In-memory names (":memory:",
    ":memory:<name>") and URIs ("file:", "md:") stay as spelled."""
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
        case Hashable():
            return value
        case _:
            return repr(value)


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
    and normalised connect arguments (see ``ConnectConfig``): connections to
    one database share a key however they spell it, while one database reached
    with a different role, warehouse or user does not, since those can change
    which rows a query sees. Never connects a lazy backend.
    """
    config = ConnectConfig.from_backend(backend)
    match config:
        case ConnectConfig(can_reconnect=False):
            return ("session", _session_id(backend))
        case _ if is_session_held(config):
            return ("session", _session_id(backend))
        case _:
            return ("db", (config.backend_cls, config.kwargs_tuple))


def _session_id(backend: BaseBackend) -> int:
    """The connection holding ``backend``'s session: clones share its ``con``.
    An unconnected lazy backend has no session yet, so it is its own."""
    match backend:
        case LazyBackend() if not backend.is_connected:
            return id(backend)
        case _:
            return id(getattr(backend, "con", backend))


def _profile_order(backend: BaseBackend) -> tuple[int, int]:
    """Earliest profile first; a profile-less backend sorts after the rest."""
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
            raise XorqError("Expression depends on no backends, and found no default")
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
