"""Probe Microsoft's ``mssql-python`` against SQL Server 2025, beside the ADBC probe.

Kind: probe. Run by hand; nothing in CI runs it. It is the ``mssql-python``
twin of ``scripts/mssql_adbc_probe.py`` and runs the same tests, so the two
drivers can be compared row for row. It imports that script's type table,
SQL text and comparison helpers (so it needs ``adbc-driver-manager`` too, and
the Columnar ``mssql`` ADBC driver for the throughput section). No ``xorq``
import.

It measures four things and prints a results table for each:

1. MARS. On one connection, open a multi-batch stream with ``arrow_reader``
   and, before draining it, run a second statement on the same connection
   from a thread (a SELECT, then a CREATE TABLE plus ``bulkcopy_arrow``).
   As in the ADBC probe, a statement still running after ``--mars-wait``
   seconds is reported as blocked. Cases: no option, the ODBC MARS keyword in
   the connection string, and ``attrs_before={SQL_COPT_SS_MARS_ENABLED: 1}``.
   ``bulkcopy_arrow`` always opens its own connection (mssql_py_core), so in
   the ingest case the statements that share the streaming connection are the
   CREATE TABLE and the SELECT COUNT(*).
2. Types. The ADBC probe's ``probe_types`` table, read column by column with
   ``cursor.arrow()`` (VectorTypeSupport=v1); the vector column is read again
   under each ``VectorTypeSupport`` setting.
3. Ingest. ``bulkcopy_arrow`` has no create mode, so each fetched column is
   bulk-copied into a new table declared with the column's own SQL type
   (rowversion: binary(8)) and read back. For a like-for-like ADBC row, the
   column ADBC fetched is ``adbc_ingest(mode="append")``-ed into a table of
   the same SQL type and read back with ADBC (the ADBC probe itself tests
   ``mode="create"``).
4. Throughput. The same 1,000,000 functional_alltypes-shaped rows fetched to
   Arrow and ingested by both drivers, ``--bench-runs`` times each; it prints
   the median wall time and rows/s. Two shapes: the compose table's own DDL
   (two varchar(max) columns) and the same with varchar(32).

Recipe (the compose engine, sa password a throwaway)::

    uv venv --managed-python -p 3.12 /tmp/mssql-py-probe
    uv pip install -p /tmp/mssql-py-probe mssql-python adbc-driver-manager pyarrow
    uvx dbc install mssql
    /tmp/mssql-py-probe/bin/python scripts/mssql_python_probe.py \\
      --uri 'mssql://sa:1bis_Testing%21@localhost:1433?database=master'

mssql-python's wheels bring the ODBC driver (``mssql-python-odbc``, Microsoft
ODBC Driver 18) and libodbcinst; on Debian/Ubuntu it still needs the system
packages libltdl7, libkrb5-3 and libgssapi-krb5-2 (its README), and
``mssql-python-rs`` links libssl.so.3.

The probe creates a database ``xorq_mssqlpy_probe`` (``--database``) with the
ADBC probe's ``PROBE_COLLATION``, works only inside it, and drops it at the
end. Throughput rows are copied from ``ibis_testing.dbo.functional_alltypes``
(``--bench-source``), which it only reads.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable
from functools import partial
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))

import adbc_driver_manager  # noqa: E402
import mssql_python  # noqa: E402
import pyarrow as pa  # noqa: E402
from adbc_driver_manager import dbapi as adbc_dbapi  # noqa: E402
from mssql_adbc_probe import (  # noqa: E402
    DEFAULT_URI,
    MARS_ROWS,
    MARS_SQL,
    PROBE_COLLATION,
    TYPE_CASES,
    as_float32,
    clip,
    emit,
    read_columns,
    short,
    to_py,
    verdict,
    with_query,
)
from mssql_adbc_probe import (
    connect as adbc_connect,
)


SQL_COPT_SS_MARS_ENABLED = 1224
VECTOR_SUPPORT = ("off", "v1", "v2")


def odbc_string(uri: str, **extra: str) -> str:
    """Translate the ADBC probe's ``mssql://`` URI into an ODBC connection string."""
    parts = urllib.parse.urlsplit(uri)
    query = dict(urllib.parse.parse_qsl(parts.query))
    password = urllib.parse.unquote(parts.password or "")
    fields = {
        "Server": f"{parts.hostname},{parts.port or 1433}",
        "UID": urllib.parse.unquote(parts.username or ""),
        "PWD": "{" + password.replace("}", "}}") + "}",
        "Database": query.get("database", "master"),
        "Encrypt": "no",
        "TrustServerCertificate": "yes",
        **extra,
    }
    return ";".join(f"{k}={v}" for k, v in fields.items())


def connect(
    uri: str, attrs_before: dict | None = None, **extra: str
) -> mssql_python.Connection:
    return mssql_python.connect(
        odbc_string(uri, **extra), autocommit=True, attrs_before=attrs_before
    )


def run(conn: mssql_python.Connection, sql: str) -> pa.Table | None:
    cur = conn.cursor()
    try:
        cur.execute(sql)
        return cur.arrow() if cur.description else None
    finally:
        cur.close()


# ---------------------------------------------------------------- MARS ----


def second_statement(conn: mssql_python.Connection, case: str, out: dict) -> None:
    try:
        cur = conn.cursor()
        if case == "select":
            cur.execute("SELECT 1 AS x")
            out["result"] = cur.arrow().to_pylist()
        else:
            cur.execute("CREATE TABLE mars_probe_t (x int)")
            cur.bulkcopy_arrow(
                "mars_probe_t", pa.table({"x": pa.array([1, 2], pa.int32())})
            )
            cur.execute("SELECT COUNT(*) AS n FROM mars_probe_t")
            out["result"] = cur.arrow().to_pylist()
        cur.close()
    except Exception as exc:
        out["error"] = short(exc)


MARS_OPTIONS = (
    ("(none)", {}, None),
    ("MARS_Connection=yes (conn string)", {"MARS_Connection": "yes"}, None),
    (
        "attrs_before SQL_COPT_SS_MARS_ENABLED=1",
        {},
        {SQL_COPT_SS_MARS_ENABLED: 1},
    ),
)


def mars_case(
    uri: str, extra: dict, attrs: dict | None, case: str, wait: float
) -> dict:
    try:
        conn = connect(uri, attrs, **extra)
    except Exception as exc:
        return {
            "first": "-",
            "second": "connect fails",
            "stream": "-",
            "detail": short(exc),
        }
    run(conn, "IF OBJECT_ID('mars_probe_t') IS NOT NULL DROP TABLE mars_probe_t")
    stream = conn.cursor()
    stream.execute(MARS_SQL)
    reader = stream.arrow_reader(batch_size=65536)
    first = reader.read_next_batch().num_rows
    out: dict = {}
    worker = threading.Thread(
        target=second_statement, args=(conn, case, out), daemon=True
    )
    worker.start()
    worker.join(wait)
    if not worker.is_alive():
        outcome = "errors" if "error" in out else "succeeds"
    else:
        outcome = f"blocks (>{wait:g}s)"
    try:
        total = first + sum(batch.num_rows for batch in reader)
        stream_state = "intact" if total == MARS_ROWS else f"short ({total} rows)"
    except Exception as exc:
        stream_state = f"errors: {short(exc)}"
    try:
        reader.close()
        stream.close()
    except Exception:
        pass
    if outcome.startswith("blocks"):
        worker.join(wait)
        after = (
            "still blocked after drain"
            if worker.is_alive()
            else f"completed after stream drained: {out.get('error') or out.get('result')}"
        )
    else:
        after = out.get("error") or str(out.get("result"))
    return {"first": first, "second": outcome, "stream": stream_state, "detail": after}


def mars(uri: str, wait: float) -> None:
    rows = [
        (label, case, mars_case(uri, extra, attrs, case, wait))
        for label, extra, attrs in MARS_OPTIONS
        for case in ("select", "ingest")
    ]
    emit("\n== MARS: second statement on one connection while a stream is open ==")
    emit(f"first batch of the stream: {rows[0][2]['first']} of {MARS_ROWS} rows")
    emit(
        f"{'connection option':<42} {'case':<7} {'second stmt':<14} {'stream':<8} detail"
    )
    for label, case, r in rows:
        emit(f"{label:<42} {case:<7} {r['second']:<14} {r['stream']:<8} {r['detail']}")


# --------------------------------------------------------------- types ----


def py_verdict(expected: object, got: object) -> str:
    """The ADBC probe's verdict, plus the shapes only mssql-python returns."""
    if isinstance(got, list) and isinstance(expected, list):
        # vector(n) is float32 in the engine: compare at float32 precision.
        if got == expected:
            return "exact"
        return "exact at f32" if as_float32(got) == as_float32(expected) else "differs"
    return verdict(expected, got)


def read_column(conn: mssql_python.Connection, name: str) -> pa.ChunkedArray:
    return run(conn, f"SELECT {name} FROM probe_types ORDER BY id").column(0)


def create_probe_types(conn: mssql_python.Connection) -> None:
    cols = ", ".join(
        f"{name} {typ}" + ("" if typ == "rowversion" else " NULL")
        for name, typ, _, _ in TYPE_CASES
    )
    run(conn, f"CREATE TABLE probe_types (id int NOT NULL, {cols})")
    insertable = [(name, lit) for name, _, lit, _ in TYPE_CASES if lit is not None]
    names = ", ".join(name for name, _ in insertable)
    values = ", ".join(lit for _, lit in insertable)
    nulls = ", ".join("NULL" for _ in insertable)
    run(
        conn,
        f"INSERT INTO probe_types (id, {names}) VALUES (1, {values}), (2, {nulls})",
    )


def compare(src: pa.ChunkedArray, dst: pa.ChunkedArray) -> tuple[str, str]:
    if src.type == dst.type and src.equals(dst):
        return "equal", ""
    if [to_py(s) for s in src] == [to_py(s) for s in dst]:
        return "equal values", f"back as {dst.type}"
    return "differs", f"back as {dst.type}: {clip(to_py(dst[0]))}"


def typed_target(conn: mssql_python.Connection, table: str, name: str, typ: str) -> str:
    target = "binary(8)" if typ == "rowversion" else typ
    run(conn, f"CREATE TABLE {table} ({name} {target} NULL)")
    return target


def ingest_back(
    conn: mssql_python.Connection, name: str, typ: str, src: pa.ChunkedArray
) -> tuple:
    """bulkcopy_arrow one column into a table of its own SQL type, read it back."""
    table = f"probe_ing_{name}"
    try:
        typed_target(conn, table, name, typ)
        cur = conn.cursor()
        cur.bulkcopy_arrow(table, pa.table({name: src}), keep_nulls=True)
        cur.close()
        dst = run(conn, f"SELECT {name} FROM {table}").column(0)
    except Exception as exc:
        return "ingest error", short(exc)
    return compare(src, dst)


def adbc_ingest_back(
    conn: mssql_python.Connection,
    adbc: adbc_dbapi.Connection,
    name: str,
    typ: str,
    src: pa.ChunkedArray,
) -> tuple:
    """The ADBC side of the same test: adbc_ingest(mode="append") of the column
    ADBC fetched into a table of the same SQL type, read back with ADBC."""
    table = f"probe_adbc_{name}"
    try:
        typed_target(conn, table, name, typ)
        with adbc.cursor() as cur:
            cur.adbc_ingest(table, pa.table({name: src}), mode="append")
            cur.execute(f"SELECT {name} FROM {table}")
            dst = cur.fetch_arrow_table().column(0)
    except Exception as exc:
        return "ingest error", short(exc)
    return compare(src, dst)


def types(uri: str) -> None:
    conn = connect(uri, VectorTypeSupport="v1")
    create_probe_types(conn)
    try:
        run(conn, "SELECT * FROM probe_types")
        emit("\nSELECT * of the whole table: ok")
    except Exception as exc:
        emit(f"\nSELECT * of the whole table: {short(exc)}")

    columns, errors = {}, {}
    for name, *_ in TYPE_CASES:
        try:
            columns[name] = read_column(conn, name)
        except Exception as exc:
            errors[name] = short(exc)

    emit(
        "\n== Types: SQL type -> Arrow type via cursor.arrow() "
        "(VectorTypeSupport=v1; row 1 values, row 2 NULLs) =="
    )
    emit(f"{'SQL type':<18} {'Arrow type':<34} {'value':<14} {'NULL':<8} fetched")
    for name, typ, _, expected in TYPE_CASES:
        if name in errors:
            emit(f"{typ:<18} {'-':<34} {'read error':<14} {'-':<8} {errors[name]}")
            continue
        col = columns[name]
        got = to_py(col[0])
        null = "ok" if typ == "rowversion" or not col[1].is_valid else "NOT NULL"
        emit(
            f"{typ:<18} {str(col.type)[:34]:<34} {py_verdict(expected, got):<14} "
            f"{null:<8} {clip(got)}"
        )

    emit("\n== vector(3) under each VectorTypeSupport setting ==")
    emit(f"{'VectorTypeSupport':<18} {'Arrow type':<40} fetched / field metadata")
    for setting in VECTOR_SUPPORT:
        try:
            vconn = connect(uri, VectorTypeSupport=setting)
            col = read_column(vconn, "c_vector")
            meta = run(vconn, "SELECT c_vector FROM probe_types ORDER BY id")
            meta = meta.schema.field(0).metadata
            vconn.close()
            emit(f"{setting:<18} {str(col.type)[:40]:<40} {clip(to_py(col[0]))} {meta}")
        except Exception as exc:
            emit(f"{setting:<18} {'-':<40} {short(exc)}")

    adbc = adbc_connect(uri)
    adbc_columns, adbc_errors = read_columns(adbc)
    emit(
        "\n== Ingest of each fetched column into a table of its own SQL type, read back =="
    )
    emit(
        "mssql-python: bulkcopy_arrow of its fetched column; "
        "ADBC: adbc_ingest(mode='append') of the ADBC-fetched column"
    )
    emit(
        f"{'target':<18} {'mssql-python':<14} {'ADBC append':<14} "
        "detail (mssql-python | ADBC)"
    )
    for name, typ, _, _ in TYPE_CASES:
        target = "binary(8)" if typ == "rowversion" else typ
        if name in columns:
            py_same, py_detail = ingest_back(conn, name, typ, columns[name])
        else:
            py_same, py_detail = "no read", ""
        if name in adbc_columns:
            ad_same, ad_detail = adbc_ingest_back(
                conn, adbc, name, typ, adbc_columns[name]
            )
        else:
            ad_same, ad_detail = "no read", adbc_errors.get(name, "")[:60]
        emit(
            f"{target:<18} {py_same:<14} {ad_same:<14} {py_detail[:110]} | {ad_detail[:110]}"
        )
    adbc.close()
    conn.close()


# ---------------------------------------------------------- throughput ----

BENCH_COLUMNS = (
    ("id", "int"),
    ("bool_col", "bit"),
    ("tinyint_col", "smallint"),
    ("smallint_col", "smallint"),
    ("int_col", "int"),
    ("bigint_col", "bigint"),
    ("float_col", "real"),
    ("double_col", "float"),
    ("date_string_col", "varchar({n})"),
    ("string_col", "varchar({n})"),
    ("timestamp_col", "datetime2(7)"),
    ("year", "int"),
    ("month", "int"),
)
# The ingest source both drivers get: identical bytes, plain (not large) strings,
# naive microsecond timestamps.
BENCH_SCHEMA = pa.schema(
    [
        ("id", pa.int32()),
        ("bool_col", pa.bool_()),
        ("tinyint_col", pa.int16()),
        ("smallint_col", pa.int16()),
        ("int_col", pa.int32()),
        ("bigint_col", pa.int64()),
        ("float_col", pa.float32()),
        ("double_col", pa.float64()),
        ("date_string_col", pa.string()),
        ("string_col", pa.string()),
        ("timestamp_col", pa.timestamp("us")),
        ("year", pa.int32()),
        ("month", pa.int32()),
    ]
)


def bench_ddl(table: str, strlen: str) -> str:
    cols = ", ".join(
        f"[{name}] {typ.format(n=strlen)} NULL" for name, typ in BENCH_COLUMNS
    )
    return f"CREATE TABLE {table} ({cols})"


def timed(fn: Callable[[], object], runs: int) -> tuple[float, object]:
    times, result = [], None
    for _ in range(runs):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times), result


def py_fetch(conn: mssql_python.Connection, select: str, batch_size: int) -> int:
    cur = conn.cursor()
    cur.execute(select)
    n = cur.arrow(batch_size=batch_size).num_rows
    cur.close()
    return n


def py_fetch_reader(conn: mssql_python.Connection, select: str) -> int:
    cur = conn.cursor()
    cur.execute(select)
    n = sum(b.num_rows for b in cur.arrow_reader(batch_size=65536))
    cur.close()
    return n


def adbc_fetch(adbc: adbc_dbapi.Connection, select: str) -> int:
    with adbc.cursor() as cur:
        cur.execute(select)
        return cur.fetch_arrow_table().num_rows


def adbc_fetch_reader(adbc: adbc_dbapi.Connection, select: str) -> int:
    with adbc.cursor() as cur:
        cur.execute(select)
        return sum(b.num_rows for b in cur.fetch_record_batch())


def py_bulk(
    conn: mssql_python.Connection, src: pa.Table, dst: str, table_lock: bool
) -> None:
    cur = conn.cursor()
    cur.bulkcopy_arrow(dst, src, timeout=0, table_lock=table_lock)
    cur.close()


def adbc_append(adbc: adbc_dbapi.Connection, src: pa.Table, dst: str) -> None:
    with adbc.cursor() as cur:
        cur.adbc_ingest(dst, src, mode="append")


def timed_ingest(
    conn: mssql_python.Connection,
    strlen: str,
    fn: Callable[[str], None],
    runs: int,
) -> tuple[float, int]:
    """Time ``fn`` into a freshly created bench_dst each run; return the median."""
    times = []
    for _ in range(runs):
        run(conn, "IF OBJECT_ID('bench_dst') IS NOT NULL DROP TABLE bench_dst")
        run(conn, bench_ddl("bench_dst", strlen))
        start = time.perf_counter()
        fn("bench_dst")
        times.append(time.perf_counter() - start)
    n = run(conn, "SELECT COUNT(*) AS n FROM bench_dst").column(0)[0].as_py()
    run(conn, "DROP TABLE bench_dst")
    return statistics.median(times), n


def bench(uri: str, adbc_uri: str, rows: int, runs: int, source: str) -> None:
    conn = connect(uri)
    results = []
    src_names = ", ".join(f"f.[{name}]" for name, _ in BENCH_COLUMNS[1:])
    names = ", ".join(f"[{name}]" for name, _ in BENCH_COLUMNS)
    adbc = adbc_connect(adbc_uri)
    ingest_src = None
    for shape, strlen in (("varchar(max)", "max"), ("varchar(32)", "32")):
        table = f"bench_src_{strlen}"
        run(conn, bench_ddl(table, strlen))
        run(
            conn,
            f"INSERT INTO {table} WITH (TABLOCK) ({names}) "
            f"SELECT TOP ({rows}) CAST(ROW_NUMBER() OVER (ORDER BY (SELECT NULL)) AS int), "
            f"{src_names} FROM {source} f CROSS JOIN {source} g",
        )
        select = f"SELECT * FROM {table}"
        for label, fn in (
            (
                "mssql-python arrow() (batch 8192)",
                partial(py_fetch, conn, select, 8192),
            ),
            (
                "mssql-python arrow(batch_size=65536)",
                partial(py_fetch, conn, select, 65536),
            ),
            (
                "mssql-python arrow_reader(65536) drain",
                partial(py_fetch_reader, conn, select),
            ),
            ("ADBC fetch_arrow_table", partial(adbc_fetch, adbc, select)),
            ("ADBC fetch_record_batch drain", partial(adbc_fetch_reader, adbc, select)),
        ):
            try:
                med, n = timed(fn, runs)
                results.append(("fetch", shape, label, med, n))
            except Exception as exc:
                results.append(("fetch", shape, label, None, short(exc)))

        if ingest_src is None:
            cur = conn.cursor()
            cur.execute(f"{select} ORDER BY id")
            ingest_src = cur.arrow(batch_size=65536).cast(BENCH_SCHEMA)
            cur.close()
        for label, fn in (
            (
                "mssql-python bulkcopy_arrow",
                partial(py_bulk, conn, ingest_src, table_lock=False),
            ),
            (
                "mssql-python bulkcopy_arrow table_lock",
                partial(py_bulk, conn, ingest_src, table_lock=True),
            ),
            ("ADBC adbc_ingest append", partial(adbc_append, adbc, ingest_src)),
        ):
            try:
                med, n = timed_ingest(conn, strlen, fn, runs)
                results.append(("ingest", shape, label, med, n))
            except Exception as exc:
                results.append(("ingest", shape, label, None, short(exc)))
    adbc.close()
    conn.close()

    emit(
        f"\n== Throughput: {rows:,} functional_alltypes-shaped rows, "
        f"median of {runs} runs =="
    )
    emit(
        f"{'op':<7} {'strings':<13} {'method':<40} {'median s':>9} {'rows/s':>12} rows"
    )
    for op, shape, label, med, n in results:
        if med is None:
            emit(f"{op:<7} {shape:<13} {label:<40} {'-':>9} {'-':>12} {n}")
        else:
            emit(f"{op:<7} {shape:<13} {label:<40} {med:>9.2f} {n / med:>12,.0f} {n:,}")


# ---------------------------------------------------------------- main ----


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--uri", default=DEFAULT_URI, help="admin URI (default: %(default)s)"
    )
    parser.add_argument("--database", default="xorq_mssqlpy_probe")
    parser.add_argument(
        "--mars-wait", type=float, default=10.0, help="seconds before 'blocks'"
    )
    parser.add_argument("--bench-rows", type=int, default=1_000_000)
    parser.add_argument("--bench-runs", type=int, default=3)
    parser.add_argument(
        "--bench-source", default="ibis_testing.dbo.functional_alltypes"
    )
    parser.add_argument("--skip-mars", action="store_true")
    parser.add_argument("--skip-types", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    admin = connect(args.uri)
    version = run(admin, "SELECT @@VERSION AS v").column(0)[0].as_py().splitlines()[0]
    emit(f"server:  {version.strip()}")
    emit(
        f"driver:  mssql-python {mssql_python.__version__} "
        f"(ODBC provider {mssql_python.native_provider or 'default'})"
    )
    adbc_admin = adbc_connect(args.uri)
    adbc_info = adbc_admin.adbc_get_info()
    adbc_admin.close()
    emit(
        f"adbc:    {adbc_info.get('driver_name')} {adbc_info.get('driver_version')},"
        f" adbc-driver-manager {adbc_driver_manager.__version__}"
    )
    emit(f"python:  {sys.version.split()[0]}, pyarrow {pa.__version__}")
    db = args.database
    drop = (
        f"IF DB_ID('{db}') IS NOT NULL BEGIN "
        f"ALTER DATABASE [{db}] SET SINGLE_USER WITH ROLLBACK IMMEDIATE; DROP DATABASE [{db}] END"
    )
    run(admin, drop)
    run(admin, f"CREATE DATABASE [{db}] COLLATE {PROBE_COLLATION}")
    uri = with_query(args.uri, database=db)
    try:
        if not args.skip_mars:
            mars(uri, args.mars_wait)
        if not args.skip_types:
            types(uri)
        if not args.skip_bench:
            bench(uri, uri, args.bench_rows, args.bench_runs, args.bench_source)
    finally:
        run(admin, drop)


if __name__ == "__main__":
    main()
