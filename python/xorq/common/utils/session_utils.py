"""Whether a profile's data is held by its session, read from the profile alone.

Asking a backend would connect a lazy one, so these read the profile's
connection kwargs instead.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from functools import cache
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, urlsplit

from xorq.common.constants import DATAFUSION_BACKEND_NAMES
from xorq.common.enums import BackendName


if TYPE_CHECKING:
    from xorq.vendor.ibis.backends.profiles import Profile


@cache
def _sqlite_reads_uris_by_default() -> bool:
    """Whether this process's sqlite reads a "file:" name as a URI unasked.

    A build or config option (SQLITE_USE_URI, SQLITE_CONFIG_URI) decides it,
    so ask the library: as a URI the probe opens an in-memory database. As a
    plain path it is relative to the cwd, and fails unless the cwd holds a
    ``file:`` directory tree that spells it, in which case it creates a file
    there and this reads True.
    """
    try:
        with closing(sqlite3.connect(f"file:{os.devnull}/x?mode=memory")):
            return True
    except sqlite3.OperationalError:
        return False


def is_in_memory_sqlite(profile: Profile) -> bool:
    """Whether *profile* opens a sqlite database private to its connection.

    Such a database holds per-session data under one config, so only the idx
    identifies it. Read from the profile, as ``Backend.is_in_memory`` is not:
    asking the backend would connect a lazy one. sqlite opens a path-like
    database by its string, so ``Path(":memory:")`` is in memory too.

    The spelling decides, so some profiles read otherwise than their
    connection, accepted as known limits:

    - ``SqliteBackend.from_connection`` records no database, so it reads as
      in memory whatever the connection opened.
    - A URI whose query repeats ``mode`` (``file:x?mode=memory&mode=rwc``)
      reads as in memory, though sqlite opens it as a file.
    - A shared-cache URI (``file:<name>?mode=memory&cache=shared``) reads as
      private to its connection, though every connection to that name in the
      process shares it, so two of them are refused as two sessions.
    """
    if profile.con_name != BackendName.SQLITE:
        return False
    kwargs = dict(profile.kwargs_tuple)
    database = kwargs.get("database")
    if database is None or str(database) in ("", ":memory:"):
        return True
    reads_uri = kwargs.get("uri") or _sqlite_reads_uris_by_default()
    if not (reads_uri and str(database).startswith("file:")):
        return False
    parts = urlsplit(str(database))
    return parts.path in ("", ":memory:") or ("mode", "memory") in parse_qsl(
        parts.query
    )


def is_in_memory_duckdb(profile: Profile) -> bool:
    """Whether *profile* opens a duckdb database private to its connection.

    duckdb opens ":memory:" when no database is given. A named in-memory
    database (":memory:<name>") is shared by the connections open to that
    name in one process, so its config identifies the data, as a file's does.
    """
    if profile.con_name != BackendName.DUCKDB:
        return False
    return str(dict(profile.kwargs_tuple).get("database", ":memory:")) == ":memory:"


def is_session_held(profile: Profile) -> bool:
    """Whether *profile*'s tables live in its session, not where its config points.

    Two same-config connections of such a profile may hold different tables
    under one name, so only the idx tells their data apart. pandas and
    datafusion register their tables in the session; sqlite and duckdb hold
    them there when their database is in memory. This reads the profile, not
    the table, so a table read from a file into such a session still counts
    as session-held.
    """
    return (
        profile.con_name in (BackendName.PANDAS, *DATAFUSION_BACKEND_NAMES)
        or is_in_memory_sqlite(profile)
        or is_in_memory_duckdb(profile)
    )
