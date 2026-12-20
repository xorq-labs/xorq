"""SQL Server helpers: the ADBC connection, and the cache-key rules.

Importable without the ``mssql`` extra: dasher registers the rules below at
import time, so nothing here imports ``adbc_driver_manager`` at module scope.

The driver is the Columnar ADBC ``mssql`` driver, installed out of band with
``dbc install mssql`` (https://dbc.columnar.tech) and found by the ADBC driver
manager through its manifest. The ``mssql`` extra carries only
``adbc-driver-manager``.
"""

from __future__ import annotations

import urllib.parse
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from xorq.common.exceptions import XorqError, XorqTypeError
from xorq.common.utils.adbc_utils import ADBCBase


if TYPE_CHECKING:
    import pyarrow as pa
    from adbc_driver_manager import dbapi

    import xorq.vendor.ibis.expr.operations as ops
    from xorq.backends.mssql import Backend as MSSQLBackend


__all__ = [
    "DRIVER_NAME",
    "INSTALL_HINT",
    "MSSQLADBC",
    "MSSQLDriverNotFound",
    "MSSQLFreshnessUnavailable",
    "adbc_connect",
    "ingestable",
    "ingestable_type",
    "make_uri",
    "normalize_mssql_backend",
    "normalize_mssql_databasetable",
    "resolve_mssql_schema",
]


DRIVER_NAME = "mssql"
INSTALL_HINT = (
    "install the SQL Server ADBC driver with `dbc install mssql` "
    "(https://dbc.columnar.tech)"
)


class MSSQLDriverNotFound(XorqError, RuntimeError):
    """The ADBC driver manager could not load the ``mssql`` driver."""


class MSSQLFreshnessUnavailable(XorqError):
    """No data-sensitive cache key can be built for a SQL Server table yet.

    Raised by the global (freshness) rule for every SQL Server table, and by
    the snapshot rule for a ``#temp`` table, which no key can describe.
    """


def make_uri(
    *,
    host: str,
    port: int | str,
    user: str | None,
    password: str | None,
    database: str | None,
    params: Mapping[str, Any] | None = None,
) -> str:
    """A ``sqlserver://`` URI for the ADBC driver.

    User and password are percent-encoded, so any character may appear in
    them; ``params`` become the query string (``database`` among them).
    """
    userinfo = ""
    if user is not None:
        userinfo = urllib.parse.quote(str(user), safe="")
        if password is not None:
            userinfo += ":" + urllib.parse.quote(str(password), safe="")
        userinfo += "@"
    query = {
        **({"database": database} if database is not None else {}),
        **{key: _uri_value(value) for key, value in (params or {}).items()},
    }
    netloc = f"{userinfo}{host}:{int(port)}"
    return urllib.parse.urlunsplit(
        ("sqlserver", netloc, "", urllib.parse.urlencode(query), "")
    )


def _uri_value(value: Any) -> str:
    match value:
        case bool():
            return "true" if value else "false"
        case _:
            return str(value)


def adbc_connect(uri: str, *, autocommit: bool = True) -> dbapi.Connection:
    """Open an ADBC connection to SQL Server.

    A driver the manager cannot load raises ``MSSQLDriverNotFound`` naming the
    install command; every other failure (a refused connection, a bad login)
    propagates as the driver reported it. The driver manager prefixes its own
    load failures with ``[Driver Manager]`` and the driver prefixes its errors
    with ``[mssql]``, so the test cannot mistake one for the other.
    """
    from adbc_driver_manager import ProgrammingError, dbapi  # noqa: PLC0415

    try:
        return dbapi.connect(driver=DRIVER_NAME, uri=uri, autocommit=autocommit)
    except ProgrammingError as e:
        if "[Driver Manager]" not in str(e):
            raise
        raise MSSQLDriverNotFound(
            f"could not load the SQL Server ADBC driver; {INSTALL_HINT}"
        ) from e


def ingestable_type(typ: pa.DataType, name: str) -> pa.DataType:
    """The Arrow type ``typ`` is bulk loaded into SQL Server as.

    The ADBC driver refuses the Arrow types SQL Server has no column type for.
    The ones a wider type holds exactly are widened (SQL Server's ``tinyint``
    is unsigned, so ``int8`` widens too):

    ============  ======================
    ``int8``      ``int16`` (smallint)
    ``uint8``     ``int16`` (smallint)
    ``uint16``    ``int32`` (int)
    ``uint32``    ``int64`` (bigint)
    ``uint64``    ``decimal(20, 0)``
    ``date64``    ``date32`` (date)
    ``decimal256`` with precision <= 38: ``decimal128``
    ============  ======================

    Nested types (struct, list, map, union), ``null``, ``duration`` and a
    ``decimal256`` wider than 38 digits raise ``XorqTypeError`` naming the
    column. A timezone-aware timestamp is loaded as its UTC wall-clock time
    (``datetime2`` has no zone).
    """
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.types as pat  # noqa: PLC0415

    def refuse(why: str) -> XorqTypeError:
        return XorqTypeError(
            f"cannot load column {name!r} of Arrow type {typ} into SQL Server: "
            f"{why}; cast or drop the column before moving it"
        )

    if pat.is_int8(typ) or pat.is_uint8(typ):
        return pa.int16()
    if pat.is_uint16(typ):
        return pa.int32()
    if pat.is_uint32(typ):
        return pa.int64()
    if pat.is_uint64(typ):
        return pa.decimal128(20, 0)
    if pat.is_date64(typ):
        return pa.date32()
    if pat.is_decimal256(typ):
        if typ.precision > 38:
            raise refuse("SQL Server decimals hold at most 38 digits")
        return pa.decimal128(typ.precision, typ.scale)
    if pat.is_nested(typ):
        raise refuse("SQL Server has no nested column type")
    if pat.is_null(typ):
        raise refuse("SQL Server has no null-typed column; give it a type")
    if pat.is_duration(typ):
        raise refuse("SQL Server has no interval type")
    return typ


def ingestable(data: Any) -> pa.Table | pa.RecordBatchReader:
    """``data`` (a table, a reader or any Arrow stream) with every column cast
    to its ``ingestable_type``; unchanged when no column needs it. A stream
    stays a stream: batches are cast as they are read.
    """
    import pyarrow as pa  # noqa: PLC0415

    if not isinstance(data, (pa.Table, pa.RecordBatchReader)):
        data = pa.RecordBatchReader.from_stream(data)
    schema = data.schema
    target = pa.schema(
        [field.with_type(ingestable_type(field.type, field.name)) for field in schema],
        metadata=schema.metadata,
    )
    return data if target.equals(schema) else data.cast(target)


class MSSQLADBC(ADBCBase):
    """Bulk ingest over a connection of its own, from a backend's settings.

    Columns are cast to what SQL Server can hold first (``ingestable``).
    """

    __slots__ = ("uri",)

    ingest_install_hint = INSTALL_HINT

    def __init__(self, uri: str) -> None:
        self.uri = uri

    def get_conn(self, **kwargs: Any) -> dbapi.Connection:
        # autocommit off: ADBCBase.adbc_ingest commits once at the end
        return adbc_connect(self.uri, autocommit=False)

    def adbc_ingest(
        self, table_name: str, record_batch_reader: Any, **kwargs: Any
    ) -> None:
        # cast before the connection opens: a refused column fails with no
        # table created and no login spent
        return super().adbc_ingest(
            table_name, ingestable(record_batch_reader), **kwargs
        )


def normalize_mssql_backend(con: MSSQLBackend) -> tuple:
    """Connection identity for a SQL Server backend: host, port and database.

    No user, password or TLS option, so a key does not change with who
    connects. ``xorq_dasher``'s backend rule is a ``match con.name`` with no
    ``mssql`` case and a raising default, so without this every snapshot key
    dies with ``no normalization rule for backend 'mssql'``.
    """
    host, port, database = con.address
    return ("backend.mssql", host, port, database)


def normalize_mssql_databasetable(dt: ops.DatabaseTable) -> tuple:
    """Always raises, until a SQL Server freshness signal is implemented.

    This is the global (data-sensitive) rule, reached by ``ParquetCache`` and
    every other ``ModificationTimeStrategy`` cache, and by anything else that
    hashes through the global ``HASHER``. Without it ``xorq_dasher``'s
    per-backend dispatch raises ``KeyError: 'mssql'``; routing to an
    identity-only key instead would let those caches serve stale results
    forever, so refuse before any statement is sent.
    """
    raise MSSQLFreshnessUnavailable(
        f"cannot compute a data-sensitive hash of SQL Server table "
        f"{dt.name!r}: no SQL Server change signal is implemented yet. If "
        f"this came from a cache (`ParquetCache`, or `xorq run-cached` by "
        f"default), use `.cache(ParquetSnapshotCache.from_kwargs())` instead "
        f"-- from the command line, `xorq run-cached --cache-type snapshot` "
        f"-- and drop the cached entry when the table's data changes. To "
        f"handle this in code, catch "
        f"`xorq.common.utils.mssql_utils.MSSQLFreshnessUnavailable`."
    )


def resolve_mssql_schema(dt: ops.DatabaseTable, memo: dict | None = None) -> str:
    """The schema ``dt`` actually names, for its snapshot key.

    The backend identity is host, port and database only, and an unqualified
    ``con.table("t")`` has an empty namespace. SQL Server resolves an
    unqualified name through the login's default schema (``SCHEMA_NAME()``),
    which differs between logins, so two logins can read two different
    ``t``s through equal identities. The resolved schema tells them apart.

    A ``#temp`` (or ``##global``) table is refused: it is session-scoped,
    invisible to the separate connections this backend streams on, and gone
    when the session ends, so no later reader can see what a key names.
    """
    if dt.name.startswith("#"):
        raise MSSQLFreshnessUnavailable(
            f"{dt.name!r} is a SQL Server temporary table, which no cache key "
            f"can describe: it belongs to one session and is dropped when that "
            f"session ends. Cache the query that populates it instead."
        )
    if (database := dt.namespace.database) is not None:
        return database
    con = dt.source
    if memo is None:
        return con.current_database
    # Keyed by ``id``: backends compare equal by profile, and the memo lives
    # only as long as the call whose tables keep every ``con`` alive.
    key = (resolve_mssql_schema, id(con))
    if key not in memo:
        memo[key] = con.current_database
    return memo[key]
