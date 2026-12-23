"""The SQL Server 2025 backend, over the ADBC ``mssql`` driver.

Connection layout (kata 1m7c): one ADBC connection per result stream. The
backend's own connection (``self.con``, autocommit) runs metadata reads, DDL
and in-memory-table ingests; every ``to_pyarrow_batches`` opens a connection of
its own, so an open stream never shares a session with the next statement,
which SQL Server refuses without MARS. That is also why in-memory tables are
durable ``gen_name()`` tables, dropped when their expression is collected, and
never ``#temp`` tables: a session-scoped table is invisible to the stream's
connection.

The driver is installed out of band with ``dbc install mssql``; the ``mssql``
extra carries only ``adbc-driver-manager``.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import ParseResult, parse_qsl, unquote_plus

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import sqlglot as sg
import sqlglot.expressions as sge
from adbc_driver_manager import dbapi

import xorq.common.exceptions as exc
import xorq.vendor.ibis as ibis
import xorq.vendor.ibis.backends as ibis_backends
import xorq.vendor.ibis.backends.sql.compilers as sc
import xorq.vendor.ibis.expr.datatypes as dt
import xorq.vendor.ibis.expr.operations as ops
import xorq.vendor.ibis.expr.schema as sch
import xorq.vendor.ibis.expr.types as ir
from xorq.common.utils.defer_utils import read_csv_schema_kwargs
from xorq.common.utils.enums import IngestMode
from xorq.common.utils.mssql_utils import (
    MSSQLADBC,
    adbc_connect,
    ingestable,
    make_connection,
    make_uri,
    rename_statement,
)
from xorq.config import default_backend
from xorq.vendor.ibis import util
from xorq.vendor.ibis.backends.sql import SQLBackend
from xorq.vendor.ibis.backends.sql.compilers.base import C
from xorq.vendor.ibis.formats.pandas import PandasData


if TYPE_CHECKING:
    import pandas as pd
    import polars as pl


__all__ = [
    "Backend",
    "connect",
]


DEFAULT_PORT = 1433
DEFAULT_SCHEMA = "dbo"


def _information_schema(view: str, catalog: str | None) -> sge.Table:
    # Upper case on purpose: under a case-sensitive (BIN2) catalog collation
    # the INFORMATION_SCHEMA views and their columns match only as spelled.
    return sg.table(view, db="INFORMATION_SCHEMA", catalog=catalog, quoted=False)


def _from_string(typ: str, nullable: bool) -> dt.DataType:
    return sc.mssql.compiler.type_mapper.from_string(typ, nullable=nullable)


def _driver_scale(scale: int | None) -> int | None:
    """The timestamp scale a read can deliver.

    The ADBC mssql driver returns datetime, datetime2, smalldatetime and
    datetimeoffset as microsecond Arrow timestamps, so datetime2(7) and
    datetimeoffset(7) lose their last digit on every read; the schema says
    so rather than promise nanoseconds. (The driver also tags the naive types
    tz=UTC; the cast to this schema in the reader drops the tag without
    shifting, since the driver stored the wall-clock value as the UTC
    instant. datetimeoffset arrives normalized to UTC with its offset lost,
    which is what Timestamp(timezone='UTC') describes.)
    """
    return scale if scale is None else min(scale, 6)


def _decode_vector(column: pa.Array, typ: pa.DataType) -> pa.Array:
    """Parse a vector column the driver delivers as JSON array text.

    The ADBC mssql driver has no vector TDS support, so SQL Server sends a
    vector as varchar(max) text such as '[1.0000000e+000,2.5000000e+000]';
    a json column needs nothing, being string-backed in Arrow already.
    """
    return pa.array(
        [None if v is None else json.loads(v) for v in column.to_pylist()], type=typ
    )


_HEX_DIGITS = np.frombuffer(b"0123456789abcdef", dtype=np.uint8)
# where the 32 hex digits go in the 36-character 8-4-4-4-12 form
_UUID_DIGIT_POSITIONS = np.array([i for i in range(36) if i not in (8, 13, 18, 23)])


def _uuid_text(column: pa.ExtensionArray) -> pa.StringArray:
    """An ``arrow.uuid`` column as canonical lowercase 8-4-4-4-12 text.

    The driver delivers ``uniqueidentifier`` as the ``arrow.uuid`` extension
    with its 16 bytes already in RFC 4122 order (it undoes SQL Server's
    mixed-endian GUID layout), so the text is the bytes in hex, in order:
    what ``str(uuid.UUID(bytes=...))``, postgres and duckdb give. A plain
    cast would reinterpret the bytes as UTF-8, failing or returning garbage.
    """
    storage = column.storage
    n = len(storage)
    if n == 0:
        return pa.array([], pa.string())
    start = storage.offset * 16
    raw = np.frombuffer(storage.buffers()[1], dtype=np.uint8)[start : start + n * 16]
    raw = raw.reshape(n, 16)
    digits = np.empty((n, 32), dtype=np.uint8)
    digits[:, 0::2] = _HEX_DIGITS[raw >> 4]
    digits[:, 1::2] = _HEX_DIGITS[raw & 0x0F]
    text = np.full((n, 36), ord("-"), dtype=np.uint8)
    text[:, _UUID_DIGIT_POSITIONS] = digits
    offsets = np.arange(0, 36 * (n + 1), 36, dtype=np.int32)
    validity = storage.is_valid().buffers()[1] if storage.null_count else None
    return pa.Array.from_buffers(
        pa.string(),
        n,
        [validity, pa.py_buffer(offsets), pa.py_buffer(text)],
        null_count=storage.null_count,
    )


def _is_uuid(typ: pa.DataType) -> bool:
    return isinstance(typ, pa.BaseExtensionType) and typ.extension_name == "arrow.uuid"


def _conform_column(column: pa.Array, typ: pa.DataType) -> pa.Array:
    """``column`` as the driver delivered it, as the schema's ``typ``."""
    if pa.types.is_list(typ) and pa.types.is_string(column.type):
        return _decode_vector(column, typ)
    if _is_uuid(column.type):
        if pa.types.is_string(typ) or pa.types.is_large_string(typ):
            return _uuid_text(column).cast(typ)
        return column.storage.cast(typ)
    if (
        pa.types.is_decimal(column.type)
        and pa.types.is_decimal(typ)
        and column.type.scale > typ.scale
    ):
        return _narrow_decimal(column, typ)
    return column.cast(typ)


def _narrow_decimal(column: pa.Array, typ: pa.DataType) -> pa.Array:
    """A decimal column the server typed wider than the expression, as ``typ``.

    SQL Server sizes arithmetic and AVG results by its own rules (avg of
    decimal(10,2) is decimal(38,6), d * d decimal(21,4)) and ibis types them
    narrower. The extra digits are rounded half away from zero, as
    ``CAST(... AS decimal(p, s))`` does on SQL Server, postgres and duckdb,
    so ``to_pyarrow`` and ``execute`` agree with each other and with duckdb's
    ``execute``. A value too large for ``typ``'s precision raises rather than
    wrap, as the unchecked cast ibis's ``PyArrowData`` makes would.
    """
    rounded = pc.round(column, ndigits=typ.scale, round_mode="half_towards_infinity")
    return rounded.cast(typ)


def _conform(
    data: pa.RecordBatch | pa.Table, schema: pa.Schema
) -> pa.RecordBatch | pa.Table:
    """``data`` (the driver's columns, in order) as ``schema``.

    Column by column, so a type the driver delivers differently from the
    schema's Arrow type gets its own conversion (``_conform_column``).
    """

    def conform(column: pa.Array | pa.ChunkedArray, typ: pa.DataType) -> Any:
        if isinstance(column, pa.ChunkedArray):
            chunks = [_conform_column(chunk, typ) for chunk in column.chunks]
            return pa.chunked_array(chunks, type=typ)
        return _conform_column(column, typ)

    return type(data).from_arrays(
        [conform(column, field.type) for column, field in zip(data.columns, schema)],
        schema=schema,
    )


def _without_ordering(query: sge.Expression) -> sge.Expression:
    """``query`` without its top-level ``ORDER BY``, for ``SELECT ... INTO``.

    SQL Server refuses an ``ORDER BY`` in a derived table unless ``TOP`` or
    ``OFFSET`` goes with it (Msg 1033), and a table keeps no row order, so
    the ordering means nothing there. With a limit or offset it selects the
    rows, and stays.
    """
    if (
        isinstance(query, sge.Select)
        and query.args.get("order")
        and not (query.args.get("limit") or query.args.get("offset"))
    ):
        query = query.copy()
        query.set("order", None)
    return query


def _close_all(closeables: tuple[Any, ...]) -> None:
    for closeable in closeables:
        with contextlib.suppress(Exception):
            closeable.close()


class _StreamResources:
    """The cursor and connection one stream owns, closed exactly once: by the
    stream's end, or when the last reference (the generator's frame) goes,
    which covers a generator that never started."""

    __slots__ = ("__weakref__", "_finalizer")

    def __init__(self, *closeables: Any) -> None:
        self._finalizer = weakref.finalize(self, _close_all, closeables)

    def close(self) -> None:
        self._finalizer()


# Cursor methods whose result streams from the connection after they return.
_STREAMING_FETCHES = frozenset(("fetch_record_batch", "fetch_arrow"))


def _owned_reader(reader: pa.RecordBatchReader, owner: Any) -> pa.RecordBatchReader:
    """``reader``, keeping ``owner`` (and so its connection) alive for as
    long as the returned reader is."""

    def batches(owner: Any = owner) -> Iterator[pa.RecordBatch]:
        yield from reader

    return pa.RecordBatchReader.from_stream(
        pa.RecordBatchReader.from_batches(reader.schema, batches())
    )


class _OwningCursor:
    """An ADBC cursor that owns its connection: closing the cursor (or
    leaving a ``with`` block, or dropping the last reference) closes both.
    Everything else is the cursor's own API."""

    __slots__ = ("__weakref__", "_cursor", "_resources")

    def __init__(
        self, cursor: dbapi.Cursor, con: dbapi.Connection, *closeables: Any
    ) -> None:
        self._cursor = cursor
        self._resources = _StreamResources(cursor, con, *closeables)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._cursor, name)
        if not callable(attr):
            return attr
        # A method bound to the inner cursor would not keep this wrapper
        # alive, so in ``con.raw_sql(q).fetchall()`` the wrapper is collected
        # (closing the cursor and connection) before ``fetchall`` runs. These
        # closures hold ``self`` for the call; a streaming result holds it
        # for as long as the reader lives.
        if name in _STREAMING_FETCHES:

            def call(*args: Any, **kwargs: Any) -> pa.RecordBatchReader:
                stream = getattr(self._cursor, name)(*args, **kwargs)
                return _owned_reader(pa.RecordBatchReader.from_stream(stream), self)

        else:

            def call(*args: Any, **kwargs: Any) -> Any:
                return getattr(self._cursor, name)(*args, **kwargs)

        return functools.wraps(attr)(call)

    def __iter__(self) -> Iterator[tuple]:
        # a generator, so iteration holds ``self`` (see ``__getattr__``)
        yield from self._cursor

    def __enter__(self) -> _OwningCursor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._resources.close()


class _Memtables:
    """The durable tables a backend made for memtables, and their drops.

    A drop must never wait. The finalizer that asks for one can run during
    garbage collection, on any thread, while a stream of this process still
    reads the table, and SQL Server makes ``DROP TABLE`` wait for that
    stream's schema lock, without end (the driver has no timeout). So each
    drop runs on a connection of its own (the backend's may carry an open
    result) with ``LOCK_TIMEOUT 0``; one that would wait stays pending, and
    is tried again when a stream closes, at the next drop and at
    ``disconnect``.
    """

    def __init__(self, try_drop: Callable[[str], bool]) -> None:
        self._try_drop = try_drop
        # reentrant: a collection on a thread holding it may run a finalizer
        # that takes it again
        self._lock = threading.RLock()
        self._live: set[str] = set()  # made, not yet dropped
        self._pending: set[str] = set()  # to drop

    def add(self, name: str) -> None:
        with self._lock:
            self._live.add(name)

    def release(self, name: str) -> None:
        """Drop ``name``'s table now if nothing holds it, or later."""
        with self._lock:
            if name in self._live:
                self._pending.add(name)
        self.flush()

    def release_all(self) -> None:
        with self._lock:
            self._pending |= self._live
        self.flush()

    def flush(self) -> None:
        """Try each pending drop once; the lock is not held while it runs."""
        with self._lock:
            names = tuple(self._pending)
        for name in names:
            if self._try_drop(name):
                with self._lock:
                    self._pending.discard(name)
                    self._live.discard(name)

    def stream_closed(self) -> _StreamClosed:
        """A closeable for a stream's resources, last: once the stream's
        connection has closed, its locks are gone, so retry the drops."""
        return _StreamClosed(self)


class _StreamClosed:
    __slots__ = ("_memtables",)

    def __init__(self, memtables: _Memtables) -> None:
        self._memtables = memtables

    def close(self) -> None:
        self._memtables.flush()


def _closing_batches(
    reader: pa.RecordBatchReader, schema: pa.Schema, resources: _StreamResources
) -> Iterator[pa.RecordBatch]:
    try:
        for batch in reader:
            yield _conform(batch, schema)
    finally:
        resources.close()


def _closing_reader(
    reader: pa.RecordBatchReader, schema: pa.Schema, *closeables: Any
) -> pa.RecordBatchReader:
    """``reader`` cast to ``schema``, releasing ``closeables`` on exhaustion,
    ``close()`` or collection.

    ``from_batches`` alone keeps its generator alive through ``close()``
    (pyarrow 21), so the connection would stay open until the reader is
    collected. Re-importing it through the C stream interface makes
    ``close()`` release the exported stream, which drops the generator and
    with it ``_StreamResources``.
    """
    batches = _closing_batches(reader, schema, _StreamResources(*closeables))
    return pa.RecordBatchReader.from_stream(
        pa.RecordBatchReader.from_batches(schema, batches)
    )


class Backend(
    SQLBackend, ibis_backends.CanCreateDatabase, ibis_backends.CanListCatalog
):
    name = "mssql"
    compiler = sc.mssql.compiler
    supports_create_or_replace = False
    supports_temporary_tables = False
    # One ADBC connection per result stream (kata 1m7c): every stream opens its
    # own connection, and the backend's connection never carries an open
    # result, so a SessionPool has nothing it may safely share.
    supports_shared_sessions = False
    _secret_keys = ("password",)
    _top_level_methods = ("connect_env",)

    @classmethod
    def connect_env(cls, **kwargs: Any) -> Backend:
        """Connect with the MSSQL_* environment variables (``.env.mssql.template``):
        MSSQL_HOST, MSSQL_PORT, MSSQL_USER, MSSQL_PASSWORD, MSSQL_DATABASE and
        MSSQL_TRUST_SERVER_CERTIFICATE. An unset or empty one keeps the
        ``do_connect`` default; keyword arguments override them all.
        """
        return make_connection(**kwargs)

    @property
    def version(self) -> str:
        with self._safe_raw_sql("SELECT @@VERSION") as cur:
            [(version,)] = cur.fetchall()
        return version

    @functools.cached_property
    def address(self) -> tuple[str, int, str]:
        """``(host, port, database)``: where this backend connects, and the
        whole of its cache-key identity (no user, password or TLS option).

        Read from the connect arguments, defaults applied; a database left to
        the login's default is resolved on the connection, once.
        """
        bound = inspect.signature(self.do_connect).bind(
            *self._con_args, **self._con_kwargs
        )
        bound.apply_defaults()
        arguments = bound.arguments
        database = arguments["database"]
        return (
            arguments["host"],
            int(arguments["port"]),
            database if database is not None else self.current_catalog,
        )

    def do_connect(
        self,
        host: str = "localhost",
        user: str | None = None,
        password: str | None = None,
        port: int | str = DEFAULT_PORT,
        database: str | None = None,
        trust_server_certificate: bool = False,
        **kwargs: Any,
    ) -> None:
        """Connect to SQL Server 2025.

        Parameters
        ----------
        host
            Server address.
        user
            Login name (SQL authentication).
        password
            Login password.
        port
            Server port.
        database
            The database (catalog) to use; the login's default database when
            ``None``.
        trust_server_certificate
            Skip TLS certificate validation. For a local test container with
            a self-signed certificate only.
        kwargs
            Further connection-string parameters for the ADBC driver, passed
            through as URI query parameters (e.g. ``encrypt="strict"``, or
            ``**{"app name": "xorq"}`` for a key that is not an identifier).
            Named ``kwargs`` so that a profile records
            each one as its own argument (``normalize_connect_arguments``
            flattens ``**kwargs``), and a clone or a reloaded build keeps it.
        """
        params = kwargs
        if trust_server_certificate:
            params = {"TrustServerCertificate": True} | params
        self._uri = make_uri(
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
            params=params,
        )
        self.con = adbc_connect(self._uri)

    def _from_url(self, url: ParseResult, **kwarg_overrides: Any) -> Backend:
        """Connect from ``mssql://user:password@host:port/database``."""
        kwargs = {
            key: value
            for key, value in (
                ("user", url.username and unquote_plus(url.username)),
                ("password", url.password and unquote_plus(url.password)),
                ("host", url.hostname),
                ("port", url.port),
                ("database", url.path[1:].split("/")[0] or None),
            )
            if value is not None
        }
        kwargs |= dict(parse_qsl(url.query)) | kwarg_overrides
        self._convert_kwargs(kwargs)
        return self.connect(**kwargs)

    @functools.cached_property
    def _memtables(self) -> _Memtables:
        return _Memtables(self._try_drop_table)

    def _try_drop_table(self, name: str) -> bool:
        """Drop ``name`` if no lock stands in the way, without waiting: True
        once it is gone, False if a lock held it (or the server could not be
        reached), for a later try."""
        table = sg.table(name, quoted=self.compiler.quoted)
        drop = sge.Drop(kind="TABLE", this=table, exists=True).sql(self.dialect)
        try:
            con = self._new_connection()
        except Exception:
            return False
        try:
            with con.cursor() as cur:
                cur.execute("SET LOCK_TIMEOUT 0")
                cur.execute(drop)
        except Exception:
            return False
        finally:
            con.close()
        return True

    def _finalize_memtable(self, name: str) -> None:
        self._memtables.release(name)

    def disconnect(self) -> None:
        """Drop the tables made for memtables, then close the connection.

        A table an open stream still reads is dropped when that stream
        closes."""
        self._memtables.release_all()
        super().disconnect()

    def _new_connection(self) -> dbapi.Connection:
        """A fresh autocommit connection with this backend's settings."""
        return adbc_connect(self._uri)

    @property
    def adbc(self) -> MSSQLADBC:
        """Bulk ingest over a connection of its own."""
        return MSSQLADBC(self._uri)

    def clone(self, **kwargs: Any) -> Backend:
        """A new backend connected with this one's arguments, ``kwargs`` on top.

        The arguments come from the profile, which holds what the caller
        passed (an ``$ENV`` reference stays a reference), so the clone's
        profile carries no secret this one did not.
        """
        base = (
            self._profile.kwargs_dict
            if self._profile is not None
            else dict(self._con_kwargs)
        )
        return self.connect(**(dict(base) | kwargs))

    # -- raw SQL ---------------------------------------------------------

    def raw_sql(self, query: str | sg.Expression, **kwargs: Any) -> _OwningCursor:
        """Run ``query`` and return its cursor, on a connection of its own.

        Not on the backend's connection: an unread result left there blocks
        the next statement on it, silently, as SQL Server does without MARS.
        The returned cursor owns its connection and closes it with
        ``close()`` (or ``with``, or collection). Being a separate session,
        it does not see ``#temp`` tables or ``SET`` options of the
        backend's; with autocommit, what it writes is visible at once.
        """
        with contextlib.suppress(AttributeError):
            query = query.sql(self.dialect)
        con = self._new_connection()
        try:
            cur = con.cursor()
            cur.execute(query, **kwargs)
        except Exception:
            con.close()
            raise
        return _OwningCursor(cur, con, self._memtables.stream_closed())

    def fetch_rows(self, query: str | sg.Expression) -> list[tuple]:
        """Run a short read on the backend's own connection and return every
        row. The result is read in full here, so the connection carries no
        open result afterwards (unlike ``raw_sql``'s cursor, which gets a
        connection of its own for that reason)."""
        with self._safe_raw_sql(query) as cur:
            return cur.fetchall()

    @contextlib.contextmanager
    def _safe_raw_sql(
        self, query: str | sg.Expression, *args: Any, **kwargs: Any
    ) -> Iterator[dbapi.Cursor]:
        with contextlib.suppress(AttributeError):
            query = query.sql(self.dialect)
        with self.con.cursor() as cur:
            cur.execute(query, *args, **kwargs)
            yield cur

    @contextlib.contextmanager
    def begin(self) -> Iterator[dbapi.Cursor]:
        with self.con.cursor() as cur:
            yield cur

    def _execute(self, *statements: str | sg.Expression) -> None:
        for statement in statements:
            with self._safe_raw_sql(statement):
                pass

    # -- catalogs, schemas, tables ----------------------------------------

    @property
    def current_catalog(self) -> str:
        with self._safe_raw_sql(sg.select(self.compiler.f.db_name())) as cur:
            [(catalog,)] = cur.fetchall()
        return catalog

    @property
    def current_database(self) -> str:
        with self._safe_raw_sql(sg.select(self.compiler.f.schema_name())) as cur:
            [(schema,)] = cur.fetchall()
        return schema

    def list_catalogs(self, *, like: str | None = None) -> list[str]:
        query = sg.select(C.name).from_(sg.table("databases", db="sys"))
        with self._safe_raw_sql(query) as cur:
            results = list(map(itemgetter(0), cur.fetchall()))
        return self._filter_with_like(results, like=like)

    def list_databases(
        self, *, like: str | None = None, catalog: str | None = None
    ) -> list[str]:
        query = sg.select(sg.column("SCHEMA_NAME")).from_(
            _information_schema("SCHEMATA", catalog)
        )
        with self._safe_raw_sql(query) as cur:
            results = list(map(itemgetter(0), cur.fetchall()))
        return self._filter_with_like(results, like=like)

    def create_database(
        self, name: str, /, *, catalog: str | None = None, force: bool = False
    ) -> None:
        self._check_current_catalog(catalog, "create_database")
        create = sge.Create(
            kind="SCHEMA", this=sg.to_identifier(name, quoted=self.compiler.quoted)
        ).sql(self.dialect)
        if force:
            # CREATE SCHEMA must open its batch, hence EXEC
            create = (
                f"IF SCHEMA_ID({sge.convert(name).sql(self.dialect)}) IS NULL "
                f"EXEC({sge.convert(create).sql(self.dialect)})"
            )
        self._execute(create)

    def drop_database(
        self, name: str, /, *, catalog: str | None = None, force: bool = False
    ) -> None:
        self._check_current_catalog(catalog, "drop_database")
        self._execute(
            sge.Drop(
                kind="SCHEMA",
                this=sg.to_identifier(name, quoted=self.compiler.quoted),
                exists=force,
            )
        )

    def _check_current_catalog(self, catalog: str | None, method: str) -> None:
        if catalog is not None and catalog != self.current_catalog:
            raise exc.UnsupportedOperationError(
                f"{method} works in the connected database only; connect with "
                f"database={catalog!r} to change {catalog!r}"
            )

    def list_tables(
        self, *, like: str | None = None, database: tuple[str, str] | str | None = None
    ) -> list[str]:
        table_loc = self._to_sqlglot_table(database)
        catalog, db = self._to_catalog_db_tuple(table_loc)
        query = (
            sg.select(sg.column("TABLE_NAME"))
            .from_(_information_schema("TABLES", catalog))
            .where(
                sg.column("TABLE_SCHEMA").eq(
                    sge.convert(db) if db is not None else self.compiler.f.schema_name()
                )
            )
            .distinct()
        )
        with self._safe_raw_sql(query) as cur:
            out = cur.fetchall()
        return self._filter_with_like(map(itemgetter(0), out), like)

    def table(
        self,
        name: str,
        /,
        *,
        database: tuple[str, str] | str | None = None,
    ) -> ir.Table:
        """The table ``name``, with any ``hierarchyid`` column read as its
        string form (``/1/2/``): the ADBC driver cannot read hierarchyid, so
        those columns are cast server-side over the underlying table."""
        catalog, db = self._to_catalog_db_tuple(self._to_sqlglot_table(database))
        schema, hierarchyids = self._describe(name, catalog=catalog, database=db)
        table = ops.DatabaseTable(
            name,
            # a non-string placeholder, so the cast below is not elided
            schema=sch.Schema(
                {
                    col: dt.Binary(nullable=typ.nullable)
                    if col in hierarchyids
                    else typ
                    for col, typ in schema.items()
                }
            ),
            source=self,
            namespace=ops.Namespace(catalog=catalog, database=db),
        ).to_expr()
        if not hierarchyids:
            return table
        return table.select(
            *(
                table[col].cast(schema[col]).name(col)
                if col in hierarchyids
                else table[col]
                for col in schema.names
            )
        )

    def get_schema(
        self, name: str, *, catalog: str | None = None, database: str | None = None
    ) -> sch.Schema:
        schema, _ = self._describe(name, catalog=catalog, database=database)
        return schema

    def _describe(
        self, name: str, *, catalog: str | None, database: str | None
    ) -> tuple[sch.Schema, frozenset[str]]:
        """The table's schema, and the names of its ``hierarchyid`` columns
        (in the schema as strings)."""
        columns = (
            "COLUMN_NAME",
            "DATA_TYPE",
            "IS_NULLABLE",
            "NUMERIC_PRECISION",
            "NUMERIC_SCALE",
            "DATETIME_PRECISION",
        )
        query = (
            sg.select(*map(sg.column, columns))
            .from_(_information_schema("COLUMNS", catalog))
            .where(
                sg.column("TABLE_NAME").eq(sge.National(this=name)),
                sg.column("TABLE_SCHEMA").eq(
                    sge.National(this=database)
                    if database is not None
                    else self.compiler.f.schema_name()
                ),
            )
            .order_by(sg.column("ORDINAL_POSITION"))
        )
        with self._safe_raw_sql(query) as cur:
            meta = cur.fetchall()

        if not meta:
            fqn = sg.table(name, db=database, catalog=catalog).sql(self.dialect)
            raise exc.TableNotFound(fqn)

        vectors = (
            self._vector_types(name, catalog=catalog, database=database)
            if any(row[1].lower() == "vector" for row in meta)
            else {}
        )

        mapping = {}
        for (
            col,
            typ,
            is_nullable,
            numeric_precision,
            numeric_scale,
            datetime_precision,
        ) in meta:
            newtyp = _from_string(vectors.get(col, typ), nullable=is_nullable == "YES")
            # No string length: the vendored dt.String has none, and
            # copy(length=...) raised for every bounded (n)varchar column.
            if typ.lower() == "float":
                newcls = dt.Float64 if numeric_precision == 53 else dt.Float32
                newtyp = newcls(nullable=newtyp.nullable)
            elif newtyp.is_decimal():
                newtyp = newtyp.copy(precision=numeric_precision, scale=numeric_scale)
            elif newtyp.is_timestamp():
                newtyp = newtyp.copy(scale=_driver_scale(datetime_precision))
            mapping[col] = newtyp
        hierarchyids = frozenset(
            row[0] for row in meta if row[1].lower() == "hierarchyid"
        )
        return sch.Schema(mapping), hierarchyids

    def _vector_types(
        self, name: str, *, catalog: str | None, database: str | None
    ) -> dict[str, str]:
        """``vector(n, base)`` per vector column, from sys.columns.

        INFORMATION_SCHEMA.COLUMNS reports a vector only as ``vector``, which
        cannot tell float32 from float16.
        """
        fqn = sg.table(name, db=database, catalog=catalog, quoted=True).sql(
            self.dialect
        )
        sys_columns = sg.table("columns", db="sys", catalog=catalog, quoted=False)
        query = (
            sg.select(
                sg.column("name"),
                sg.column("vector_dimensions"),
                sg.column("vector_base_type_desc"),
            )
            .from_(sys_columns)
            .where(
                sg.column("object_id").eq(
                    self.compiler.f.object_id(sge.National(this=fqn))
                ),
                sg.not_(sg.column("vector_dimensions").is_(sge.Null())),
            )
        )
        with self._safe_raw_sql(query) as cur:
            rows = cur.fetchall()
        return {
            col: f"vector({dims}, {base})" if base else f"vector({dims})"
            for col, dims, base in rows
        }

    def _get_schema_using_query(self, query: str) -> sch.Schema:
        # sys.dm_exec_describe_first_result_set rather than the
        # sp_describe_first_result_set procedure: the same algorithm, and its
        # columns can be selected. The query is the caller's own SQL, quoted
        # as an N'' literal.
        tsql = sge.National(this=str(query)).sql(self.dialect)
        describe = f"""
        SELECT name, is_nullable, system_type_name, precision, scale,
               error_number, error_message
        FROM sys.dm_exec_describe_first_result_set({tsql}, NULL, 0)
        ORDER BY column_ordinal
        """  # noqa: S608
        with self._safe_raw_sql(describe) as cur:
            rows = cur.fetchall()

        schema = {}
        for (
            name,
            nullable,
            system_type_name,
            precision,
            scale,
            err_num,
            err_msg,
        ) in rows:
            if err_num is not None:
                raise exc.XorqInputError(f".sql failed with message: {err_msg}")
            newtyp = _from_string(system_type_name, nullable=nullable)
            if system_type_name == "float":
                newcls = dt.Float64 if precision == 53 else dt.Float32
                newtyp = newcls(nullable=newtyp.nullable)
            elif newtyp.is_decimal():
                newtyp = newtyp.copy(precision=precision, scale=scale)
            elif newtyp.is_timestamp():
                newtyp = newtyp.copy(scale=_driver_scale(scale))
            schema[name if name is not None else util.gen_name("col")] = newtyp
        return sch.Schema(schema)

    # -- writing -----------------------------------------------------------

    def _target(
        self, name: str, database: Any
    ) -> tuple[sge.Table, str | None, str | None]:
        catalog, db = self._to_catalog_db_tuple(self._to_sqlglot_table(database))
        table = sg.table(name, db=db, catalog=catalog, quoted=self.compiler.quoted)
        return table, catalog, db

    def create_table(
        self,
        name: str,
        /,
        obj: ir.Table
        | pd.DataFrame
        | pa.Table
        | pa.RecordBatchReader
        | pl.DataFrame
        | pl.LazyFrame
        | None = None,
        *,
        schema: sch.IntoSchema | None = None,
        database: str | tuple[str, str] | None = None,
        temp: bool = False,
        overwrite: bool = False,
    ) -> ir.Table:
        """Create a table.

        An expression is written server-side (``SELECT ... INTO``); in-memory
        data (a pyarrow table or reader, a pandas or polars frame) is bulk
        loaded over ADBC; ``schema`` alone creates an empty table.

        ``temp`` is refused: a ``#temp`` table belongs to one session, and
        this backend reads each result on a connection of its own.
        """
        if temp:
            raise exc.UnsupportedOperationError(
                "temporary tables are not supported on mssql: a #temp table is "
                "visible to one session only, and each result streams on a "
                "connection of its own"
            )
        if obj is None and schema is None:
            raise ValueError("Either `obj` or `schema` must be specified")
        if schema is not None:
            schema = ibis.schema(schema)

        target, catalog, db = self._target(name, database)
        if obj is None:
            create = sge.Create(
                kind="TABLE",
                this=sge.Schema(
                    this=target, expressions=schema.to_sqlglot(self.dialect)
                ),
            )
            self._execute(
                *(
                    (sge.Drop(kind="TABLE", this=target, exists=True),)
                    if overwrite
                    else ()
                ),
                create,
            )
        elif isinstance(obj, ir.Expr):
            self._create_table_as(target, name, catalog, db, obj, overwrite)
        else:
            self._ingest(name, obj, schema, catalog, db, overwrite)
        return self.table(name, database=(catalog, db))

    def _create_table_as(
        self,
        target: sge.Table,
        name: str,
        catalog: str | None,
        db: str | None,
        obj: ir.Table,
        overwrite: bool,
    ) -> None:
        self._run_pre_execute_hooks(obj)
        query = _without_ordering(self.compiler.to_sqlglot(obj))
        if not overwrite:
            self._execute(sge.Create(kind="TABLE", this=target, expression=query))
            return
        # Build under a fresh name, then swap it in within one transaction:
        # a failing query, drop or rename leaves the old table in place.
        temp_name = util.gen_name(f"{self.name}_table")
        temp = sg.table(temp_name, db=db, catalog=catalog, quoted=self.compiler.quoted)
        self._execute(sge.Create(kind="TABLE", this=temp, expression=query))
        try:
            self._execute("SET XACT_ABORT ON", "BEGIN TRANSACTION")
            self._execute(sge.Drop(kind="TABLE", this=target, exists=True))
            self._rename(temp_name, name, catalog, db)
            self._execute("COMMIT TRANSACTION")
        except Exception:
            self._execute("IF @@TRANCOUNT > 0 ROLLBACK TRANSACTION")
            self._execute(sge.Drop(kind="TABLE", this=temp, exists=True))
            raise
        finally:
            self._execute("SET XACT_ABORT OFF")

    def _rename(self, old: str, new: str, catalog: str | None, db: str | None) -> None:
        self._execute(rename_statement(old, new, catalog, db))

    def _ingest(
        self,
        name: str,
        obj: Any,
        schema: sch.Schema | None,
        catalog: str | None,
        db: str | None,
        overwrite: bool,
    ) -> None:
        data = self._to_arrow(obj, schema)
        self.adbc.adbc_ingest(
            name,
            data,
            mode=IngestMode.REPLACE if overwrite else IngestMode.CREATE,
            catalog_name=catalog,
            db_schema_name=db,
        )

    @staticmethod
    def _to_arrow(
        obj: Any, schema: sch.Schema | None
    ) -> pa.Table | pa.RecordBatchReader:
        match obj:
            case pa.RecordBatchReader():
                return obj if schema is None else obj.cast(schema.to_pyarrow())
            case pa.Table():
                table = obj
            case _:
                op = ibis.memtable(obj).op()
                table = op.data.to_pyarrow(op.schema)
        return table if schema is None else table.cast(schema.to_pyarrow())

    def _register_in_memory_table(self, op: ops.InMemoryTable) -> None:
        # A durable table, not #temp: the stream that reads it runs on a
        # connection of its own. Dropped (see ``_Memtables``) when the
        # expression is collected, or at ``disconnect``.
        if null_columns := [name for name, typ in op.schema.items() if typ.is_null()]:
            raise exc.XorqTypeError(
                "SQL Server cannot hold `null` typed columns; got null typed "
                f"columns: {null_columns}"
            )
        data = op.data.to_pyarrow(schema=op.schema)
        with self.con.cursor() as cur:
            cur.adbc_ingest(op.name, ingestable(data), mode=IngestMode.CREATE)
        self._memtables.add(op.name)

    def read_record_batches(
        self,
        record_batches: pa.RecordBatchReader | pa.Table,
        table_name: str | None = None,
        mode: str = IngestMode.CREATE,
        catalog_name: str | None = None,
        db_schema_name: str | None = None,
        **kwargs: Any,
    ) -> ir.Table:
        """Bulk load ``record_batches`` into a durable table over ADBC.

        ``mode`` is an ``IngestMode``: ``create`` fails on an existing table,
        ``append`` on an absent one, ``replace`` overwrites it, and
        ``create_append`` creates the table if it is absent.
        """
        table_name = table_name or util.gen_name("mssql_record_batches")
        self.adbc.adbc_ingest(
            table_name,
            record_batches,
            mode=IngestMode(mode),
            catalog_name=catalog_name,
            db_schema_name=db_schema_name,
            **kwargs,
        )
        return self.table(table_name, database=(catalog_name, db_schema_name))

    def read_parquet(
        self,
        path: str | Path,
        table_name: str | None = None,
        mode: str = IngestMode.CREATE,
        ingest_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ir.Table:
        """Read a parquet file through the default backend and bulk load it."""
        record_batches = (
            default_backend().read_parquet(path, **kwargs).to_pyarrow_batches()
        )
        return self.read_record_batches(
            record_batches,
            table_name=table_name or util.gen_name("ls-read-parquet"),
            mode=mode,
            **(ingest_kwargs or {}),
        )

    def read_csv(
        self,
        path: str | Path,
        table_name: str | None = None,
        schema: sch.Schema | None = None,
        mode: str = IngestMode.CREATE,
        ingest_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ir.Table:
        """Read a csv file through the default backend and bulk load it."""
        reader = default_backend()
        record_batches = reader.read_csv(
            path, **read_csv_schema_kwargs(reader, schema), **kwargs
        ).to_pyarrow_batches()
        return self.read_record_batches(
            record_batches,
            table_name=table_name or util.gen_name("ls-read-csv"),
            mode=mode,
            **(ingest_kwargs or {}),
        )

    # -- reading -----------------------------------------------------------

    @util.experimental
    def to_pyarrow_batches(
        self,
        expr: ir.Expr,
        /,
        *,
        params: Mapping[ir.Scalar, Any] | None = None,
        limit: int | str | None = None,
        chunk_size: int = 1_000_000,
        **_: Any,
    ) -> pa.ipc.RecordBatchReader:
        """Stream the result of ``expr`` on a connection of its own.

        The query runs now, so errors raise here; the connection closes when
        the reader is exhausted, closed or collected. ``chunk_size`` is
        advisory: batches are the driver's.
        """
        self._run_pre_execute_hooks(expr)
        table = expr.as_table()
        sql = self.compile(table, limit=limit, params=params)
        schema = table.schema().to_pyarrow()
        con = self._new_connection()
        cur = con.cursor()
        try:
            cur.execute(sql)
            reader = cur.fetch_record_batch()
        except Exception:
            cur.close()
            con.close()
            raise
        return _closing_reader(
            reader, schema, cur, con, self._memtables.stream_closed()
        )

    # Every stream is already isolated: see ``to_pyarrow_batches``.
    _to_isolated_pyarrow_batches = to_pyarrow_batches

    def _fetch_from_cursor(
        self, cursor: dbapi.Cursor, schema: sch.Schema
    ) -> pd.DataFrame:
        table = _conform(cursor.fetch_arrow_table(), schema.to_pyarrow())
        df = table.to_pandas(timestamp_as_object=True)
        return PandasData.convert_table(df, schema)


def connect(**kwargs: Any) -> Backend:
    """Connect to SQL Server; see ``Backend.do_connect``."""
    return Backend().connect(**kwargs)
