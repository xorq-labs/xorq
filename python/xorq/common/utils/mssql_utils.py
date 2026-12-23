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
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

import sqlglot.expressions as sge

from xorq.common.exceptions import XorqError, XorqInputError, XorqTypeError
from xorq.common.utils.adbc_utils import ADBCBase
from xorq.common.utils.env_utils import (
    EnvConfigable,
    env_templates_dir,
    parse_bool_env,
)


if TYPE_CHECKING:
    import pyarrow as pa
    from adbc_driver_manager import dbapi

    import xorq.vendor.ibis.expr.operations as ops
    from xorq.backends.mssql import Backend as MSSQLBackend


__all__ = [
    "DRIVER_NAME",
    "INSTALL_HINT",
    "MSSQLADBC",
    "MSSQLConfig",
    "MSSQLDriverNotFound",
    "MSSQLFreshnessUnavailable",
    "adbc_connect",
    "bracket_quote",
    "get_mssql_change_signal",
    "ingestable",
    "ingestable_type",
    "make_connection",
    "make_connection_kwargs",
    "make_uri",
    "normalize_mssql_backend",
    "normalize_mssql_databasetable",
    "rename_statement",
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
    """No data-sensitive cache key can be built for a SQL Server table.

    Raised by the global (freshness) rule for a table change tracking does
    not cover, and by both rules for a ``#temp`` table, which no key can
    describe.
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
    if password is not None and user is None:
        raise XorqInputError(
            "a SQL Server password was given without a user; pass `user` too"
        )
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
    # an IPv6 address is bracketed in a URI, so its colons are not the port's
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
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


ENV_PREFIX = "MSSQL_"

# One field per line of the template, named without the prefix: ``host`` is
# read from MSSQL_HOST, ``trust_server_certificate`` from
# MSSQL_TRUST_SERVER_CERTIFICATE.
MSSQLConfig = EnvConfigable.subclass_from_env_file(
    env_templates_dir.joinpath(".env.mssql.template"), prefix=ENV_PREFIX
)

# Passed to the backend as ``$MSSQL_USER`` / ``$MSSQL_PASSWORD``, not as their
# values: the backend substitutes them when it connects, and a saved profile
# keeps the reference, so the password is never written to it.
_BY_REFERENCE = frozenset({"user", "password"})


def make_connection_kwargs() -> dict[str, Any]:
    """``Backend.do_connect`` keyword arguments from the MSSQL_* variables.

    An unset or empty variable is left out, so ``do_connect``'s default
    applies. ``port`` becomes an int and ``trust_server_certificate`` a bool
    (true/false, 1/0, yes/no, on/off); any other value raises ``ValueError``.
    """
    config = MSSQLConfig.from_env()

    def convert(name: str, value: str) -> Any:
        match name:
            case "port":
                return int(value)
            case "trust_server_certificate":
                return parse_bool_env(value)
            case _ if name in _BY_REFERENCE:
                return f"${ENV_PREFIX}{name.upper()}"
            case _:
                return value

    return {
        name: convert(name, value)
        for name in config.varnames
        if name != "env_file" and (value := config[name])
    }


def make_connection(**kwargs: Any) -> MSSQLBackend:
    """Connect to SQL Server with the MSSQL_* variables; ``kwargs`` override
    them. See ``.env.mssql.template`` for the variables."""
    from xorq.backends.mssql import connect  # noqa: PLC0415

    return connect(**(make_connection_kwargs() | kwargs))


def bracket_quote(name: str) -> str:
    """Bracket-quote a T-SQL identifier, doubling any ``]`` in it.

    Done by hand because the supported sqlglot floor (23.6.3) does not double
    ``]`` when it quotes a T-SQL identifier, so a name holding ``]`` would end
    its quoting early.
    """
    return "[" + name.replace("]", "]]") + "]"


def rename_statement(old: str, new: str, catalog: str | None, db: str | None) -> str:
    """``sp_rename`` of table ``old`` to ``new``, run in ``catalog``.

    Every identifier is bracket-quoted (``]`` doubled), so any name is taken
    literally; ``old`` names the table as ``schema.table`` (the procedure
    resolves it in the database it runs in), ``new`` is the bare new name.
    """
    procedure = "sys.sp_rename"
    if catalog:
        procedure = f"{bracket_quote(catalog)}.{procedure}"
    source = ".".join(bracket_quote(part) for part in (db, old) if part is not None)
    return (
        f"EXEC {procedure} "
        f"{sge.National(this=source).sql('tsql')}, "
        f"{sge.National(this=new).sql('tsql')}"
    )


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
    ``timestamp[ns]``  ``timestamp[us]``, see below
    ============  ======================

    Nested types (struct, list, map, union), ``null``, ``duration`` and a
    ``decimal256`` wider than 38 digits raise ``XorqTypeError`` naming the
    column. A timezone-aware timestamp is loaded as its UTC wall-clock time
    (``datetime2`` has no zone).

    A nanosecond timestamp loads as microseconds because the driver reads
    every timestamp back at microseconds: a value with sub-microsecond
    digits would return zeroed under a type that claims them, so
    ``ingestable`` refuses it (the cast is a checked one) and a value of
    whole microseconds round-trips exactly.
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
    if pat.is_timestamp(typ) and typ.unit == "ns":
        return pa.timestamp("us", tz=typ.tz)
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
    to its ``ingestable_type``, and checked for values SQL Server cannot
    hold; unchanged when no column needs either. A stream stays a stream:
    its batches are checked and cast as they are read, so a refused value
    in a later batch fails the load midway.

    Refused, with ``XorqTypeError`` naming the column: a float NaN or
    infinity (a SQL Server ``float`` holds neither, and the driver's bulk
    load otherwise fails with an opaque Msg 7339), and a nanosecond
    timestamp with sub-microsecond digits (see ``ingestable_type``).
    """
    data, _ = _ingestable(data)
    return data


def _ingestable(
    data: Any,
) -> tuple[pa.Table | pa.RecordBatchReader, list[XorqTypeError]]:
    """``ingestable``, and the list a stream's refusal is recorded in: the
    driver reports an error raised while it reads a stream as its own
    OperationalError, so ``MSSQLADBC.adbc_ingest`` re-raises the refusal."""
    import pyarrow as pa  # noqa: PLC0415

    refusals: list[XorqTypeError] = []
    if not isinstance(data, (pa.Table, pa.RecordBatchReader)):
        data = pa.RecordBatchReader.from_stream(data)
    schema = data.schema
    target = pa.schema(
        [field.with_type(ingestable_type(field.type, field.name)) for field in schema],
        metadata=schema.metadata,
    )
    if target.equals(schema) and not any(map(_is_float, schema.types)):
        return data, refusals
    if isinstance(data, pa.Table):
        return _checked_cast(data, target), refusals

    def batches() -> Iterator[pa.RecordBatch]:
        for batch in data:
            try:
                yield _checked_cast(batch, target)
            except XorqTypeError as e:
                refusals.append(e)
                raise

    return pa.RecordBatchReader.from_batches(target, batches()), refusals


def _is_float(typ: pa.DataType) -> bool:
    import pyarrow.types as pat  # noqa: PLC0415

    return pat.is_floating(typ)


def _checked_cast(
    data: pa.Table | pa.RecordBatch, target: pa.Schema
) -> pa.Table | pa.RecordBatch:
    """``data`` cast to ``target``, column by column, so a refusal names its
    column."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.compute as pc  # noqa: PLC0415

    def refuse(name: str, typ: pa.DataType, why: str) -> XorqTypeError:
        return XorqTypeError(
            f"cannot load column {name!r} of Arrow type {typ} into SQL Server: {why}"
        )

    columns = []
    for column, field, to in zip(data.columns, data.schema, target):
        if _is_float(field.type) and column.null_count < len(column):
            finite = column if field.type.bit_width > 16 else column.cast(pa.float32())
            if not pc.all(pc.is_finite(finite)).as_py():
                raise refuse(
                    field.name,
                    field.type,
                    "it holds NaN or infinity, which a SQL Server float cannot "
                    "store; replace them (with NULL, say) before loading",
                )
        try:
            columns.append(column.cast(to.type))
        except pa.ArrowInvalid as e:
            if not (pa.types.is_timestamp(field.type) and field.type.unit == "ns"):
                raise
            raise refuse(
                field.name,
                field.type,
                "it holds sub-microsecond digits, and SQL Server timestamps "
                "read back at microsecond precision; truncate it to "
                "microseconds (cast to timestamp[us]) before loading",
            ) from e
    return type(data).from_arrays(columns, schema=target)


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
        data, refusals = _ingestable(record_batch_reader)
        try:
            return super().adbc_ingest(table_name, data, **kwargs)
        except Exception as e:
            if refusals:
                raise refusals[0] from e
            raise


def normalize_mssql_backend(con: MSSQLBackend) -> tuple:
    """Connection identity for a SQL Server backend: host, port and database.

    No user, password or TLS option, so a key does not change with who
    connects. ``xorq_dasher``'s backend rule is a ``match con.name`` with no
    ``mssql`` case and a raising default, so without this every snapshot key
    dies with ``no normalization rule for backend 'mssql'``.
    """
    host, port, database = con.address
    return ("backend.mssql", host, port, database)


# The freshness probe. One statement, catalog metadata only: it never reads
# the table's rows, and a login with nothing but SELECT on the table may run
# it (measured on SQL Server 2025: CHANGETABLE would need VIEW CHANGE
# TRACKING, the index usage and partition-stats DMVs VIEW ... PERFORMANCE
# STATE). Each column covers a change the others miss (kata 6wbd):
#
# - CHANGE_TRACKING_CURRENT_VERSION(): the database's change-tracking
#   version, bumped by every committed INSERT, UPDATE, DELETE, MERGE or bulk
#   load on a tracked table (not by a read, nor by a rolled-back write). It
#   is database-wide, so a write to ANOTHER tracked table is a spurious miss,
#   never a stale hit.
# - CHANGE_TRACKING_MIN_VALID_VERSION(object_id): TRUNCATE TABLE does not
#   bump the current version; it raises this one to it. NULL when the table
#   is not tracked, which is how an untracked table is recognised.
# - the row count (sys.partitions, heap or clustered index): a table tracked
#   since version v with no write after it has min-valid = current = v, and
#   TRUNCATE leaves both there; only the count (and modify_date) moves.
# - modify_date: ALTER TABLE ... DISABLE/ENABLE CHANGE_TRACKING bumps it,
#   and nothing else in the key sees a write made while tracking was off.
# - object_id and create_date: a dropped and recreated table.
#
# Run in the table's own database (sp_executesql there), because the
# change-tracking version is per database.
_FRESHNESS_QUERY = """\
SELECT o.type, o.object_id, o.create_date, o.modify_date,
  CHANGE_TRACKING_MIN_VALID_VERSION(o.object_id),
  CHANGE_TRACKING_CURRENT_VERSION(),
  (SELECT SUM(p.rows) FROM sys.partitions AS p
   WHERE p.object_id = o.object_id AND p.index_id IN (0, 1))
FROM sys.objects AS o
WHERE o.object_id = OBJECT_ID({name})"""


def _freshness_statement(dt: ops.DatabaseTable) -> str:
    catalog, schema = dt.namespace.catalog, dt.namespace.database
    name = ".".join(
        bracket_quote(part) for part in (schema, dt.name) if part is not None
    )
    query = _FRESHNESS_QUERY.format(name=sge.National(this=name).sql("tsql"))
    if catalog is None:
        return query
    procedure = f"{bracket_quote(catalog)}.[sys].[sp_executesql]"
    return f"EXEC {procedure} {sge.National(this=query).sql('tsql')}"


def _refuse(dt: ops.DatabaseTable, why: str) -> MSSQLFreshnessUnavailable:
    return MSSQLFreshnessUnavailable(
        f"cannot compute a data-sensitive hash of SQL Server table "
        f"{dt.name!r}: {why} If this came from a cache (`ParquetCache`, "
        f"`SourceCache`, or `xorq run-cached` by default), either enable "
        f"change tracking on the table (`ALTER DATABASE ... SET "
        f"CHANGE_TRACKING = ON`, then `ALTER TABLE ... ENABLE "
        f"CHANGE_TRACKING`, which needs a primary key), or use "
        f"`.cache(ParquetSnapshotCache.from_kwargs())` instead -- from the "
        f"command line, `xorq run-cached --cache-type snapshot` -- and drop "
        f"the cached entry when the table's data changes. To handle this in "
        f"code, catch `xorq.common.utils.mssql_utils.MSSQLFreshnessUnavailable`."
    )


def get_mssql_change_signal(dt: ops.DatabaseTable) -> tuple:
    """The change-tracking state of ``dt``: a tuple that moves whenever its
    data does (see ``_FRESHNESS_QUERY`` for what each part covers).

    Raises ``MSSQLFreshnessUnavailable`` for a ``#temp`` table (before any
    statement), for a name that is not a user table, and for a table that
    change tracking does not cover.
    """
    if dt.name.startswith("#"):
        raise _refuse(dt, "it is a temporary table, which belongs to one session.")
    rows = dt.source.fetch_rows(_freshness_statement(dt))
    if not rows:
        raise _refuse(dt, "no such table is visible to this login.")
    [(typ, object_id, create_date, modify_date, min_valid, current, n_rows)] = rows
    if typ.strip() != "U":
        raise _refuse(dt, f"it is not a user table (sys.objects type {typ!r}).")
    if min_valid is None or current is None:
        raise _refuse(dt, "change tracking is not enabled on it.")
    return (
        int(object_id),
        create_date.isoformat(),
        modify_date.isoformat(),
        int(min_valid),
        int(current),
        int(n_rows or 0),
    )


def normalize_mssql_databasetable(dt: ops.DatabaseTable) -> tuple:
    """The global (data-sensitive) rule for a SQL Server table.

    Reached by ``ParquetCache``, ``SourceCache`` and every other
    ``ModificationTimeStrategy`` cache, and by anything else that hashes
    through the global ``HASHER``. Keyed on the table's change-tracking state
    (``get_mssql_change_signal``), so an INSERT, UPDATE, DELETE or TRUNCATE
    changes the key and a read does not. A table without change tracking is
    refused: a name-only key would serve stale results after any write.
    """
    from xorq.common.utils.dasher._gap_rules import (  # noqa: PLC0415
        normalize_ibis_schema,
    )

    return (
        "ibis.DatabaseTable.mssql",
        dt.name,
        normalize_ibis_schema(dt.schema),
        dt.namespace,
        dt.source,
        get_mssql_change_signal(dt),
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
