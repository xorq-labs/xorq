from __future__ import annotations

import os
import pathlib
import sys
from pathlib import Path
from typing import Any

from attrs import field, frozen
from attrs.validators import instance_of

from xorq.common.exceptions import XorqError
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


def database_key(backend: BaseBackend) -> tuple[str, Any]:
    """Where a table of ``backend`` resolves: backends with one key hold the
    same tables under the same names, so one query may read from all of them.

    A session-held backend (pandas, datafusion, in-memory sqlite or duckdb)
    keeps its tables in its own connection, so only that connection identifies
    them. Any other backend, and a profile-less one (xorq_flight), is identified
    by its resolved connect arguments (``db_identity``): two connections to one
    database share a key, while one database reached with a different role,
    warehouse or user does not, since those can change which rows a query sees.
    """
    match backend._profile:  # xorq-style: disable=protected-access
        case None:
            return ("db", backend.db_identity)
        case profile if is_session_held(profile):
            return ("session", id(getattr(backend, "con", backend)))
        case _:
            return ("db", backend.db_identity)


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
