"""Probe the ADBC ``mssql`` driver against SQL Server 2025: MARS and Arrow types.

Kind: probe. Run by hand when the driver, the engine image or the type mapping
changes; nothing in CI runs it. No ``xorq`` import: it needs only
``adbc-driver-manager``, ``pyarrow`` and the Columnar ``mssql`` ADBC driver.

It measures two things and prints a results table for each:

1. MARS. On one connection, start streaming a multi-batch result with
   ``fetch_record_batch`` and, before exhausting it, run a second statement on
   the same connection (a SELECT, then a CREATE TABLE plus ``adbc_ingest``).
   The second statement runs on a thread: if it has not finished after
   ``--mars-wait`` seconds it is reported as blocked, and the probe then drains
   the stream to see whether the second statement completes once the stream is
   done. Every case runs with the plain URI and again with
   ``MultipleActiveResultSets=true`` appended to it.
2. Types. One table with a column per SQL Server type (every type
   ``MSSQLType`` in ``vendor/ibis/backends/sql/datatypes.py`` maps, plus
   datetimeoffset, uniqueidentifier, decimal(38,s), nvarchar(max),
   varbinary(max), json and vector(n)), one row of known values and one row of
   NULLs, read back with ``fetch_arrow_table``. For each column it reports the
   Arrow type and whether the value is exact; a type the driver cannot read is
   reported as a read error. Then it ``adbc_ingest``s each readable column
   into a new table and reports the SQL type ingest created and whether
   reading it back gives the same Arrow column.

Recipe (any container runtime; the SA password is a throwaway)::

    docker run -d --name mssql-probe -p 14333:1433 -e ACCEPT_EULA=Y \\
      -e MSSQL_PID=Developer -e 'MSSQL_SA_PASSWORD=Probe!Passw0rd123' \\
      mcr.microsoft.com/mssql/server:2025-latest
    uvx dbc install mssql
    uv venv --managed-python /tmp/mssql-probe
    uv pip install -p /tmp/mssql-probe adbc-driver-manager pyarrow
    /tmp/mssql-probe/bin/python scripts/mssql_adbc_probe.py \\
      --uri 'mssql://sa:Probe%21Passw0rd123@localhost:14333?database=master'
    docker rm -f mssql-probe

``--uri`` defaults to the URI above. The probe creates a database
``xorq_adbc_probe`` (``--database``) with collation
``SQL_Latin1_General_CP1_CI_AS``, works only inside it, and drops it at the
end, so it also runs against the repo's compose engine, whose UTF-8 server
collation would otherwise refuse the text/ntext columns::

    python scripts/mssql_adbc_probe.py \\
      --uri 'mssql://sa:1bis_Testing%21@localhost:1433?database=master'
"""

from __future__ import annotations

import argparse
import datetime as dt
import decimal
import json
import struct
import sys
import threading
import urllib.parse

import adbc_driver_manager
import pyarrow as pa
from adbc_driver_manager import dbapi


DEFAULT_URI = "mssql://sa:Probe%21Passw0rd123@localhost:14333?database=master"
# The probe database's collation, fixed whatever the server's: text and ntext
# columns are refused under a UTF-8 collation (error 4188, "The legacy LOB types
# do not support UTF-8 or UTF-16 encodings"), and compose.yaml's engine defaults
# to Latin1_General_100_BIN2_UTF8. This is SQL Server's own default collation.
PROBE_COLLATION = "SQL_Latin1_General_CP1_CI_AS"
MARS_ROWS = 500_000
MARS_SQL = (
    f"SELECT TOP ({MARS_ROWS}) a.object_id, b.name "
    "FROM sys.all_objects a CROSS JOIN sys.all_objects b"
)

D = decimal.Decimal
UID = "6F9619FF-8B86-D011-B42D-00C04FC964FF"
JSON_VALUE = {"a": [1, 2, {"b": None}], "c": "é"}

# (column, SQL type, SQL literal for the value row, expected value)
# The expected value is what an exact round trip gives back after `as_py`;
# timestamps and times are compared as nanosecond strings (see `to_py`).
TYPE_CASES = (
    ("c_bit", "bit", "1", True),
    ("c_tinyint", "tinyint", "255", 255),
    ("c_smallint", "smallint", "-32768", -32768),
    ("c_int", "int", "-2147483648", -2147483648),
    ("c_bigint", "bigint", "9223372036854775807", 9223372036854775807),
    ("c_real", "real", "1.5", 1.5),
    ("c_float", "float", "1.000000000000001", 1.000000000000001),
    (
        "c_decimal_18_4",
        "decimal(18,4)",
        "12345678901234.5678",
        D("12345678901234.5678"),
    ),
    (
        "c_decimal_38_10",
        "decimal(38,10)",
        "1234567890123456789012345678.0123456789",
        D("1234567890123456789012345678.0123456789"),
    ),
    ("c_decimal_38_0", "decimal(38,0)", "-" + "9" * 38, D("-" + "9" * 38)),
    ("c_numeric_10_2", "numeric(10,2)", "-12345678.90", D("-12345678.90")),
    ("c_money", "money", "922337203685477.5807", D("922337203685477.5807")),
    ("c_smallmoney", "smallmoney", "-214748.3648", D("-214748.3648")),
    ("c_date", "date", "'2024-02-29'", dt.date(2024, 2, 29)),
    ("c_time", "time(7)", "'23:59:59.1234567'", "23:59:59.123456700"),
    (
        "c_datetime",
        "datetime",
        "'2024-02-29 13:14:15.997'",
        "2024-02-29 13:14:15.997000000",
    ),
    (
        "c_datetime2",
        "datetime2(7)",
        "'2024-02-29 13:14:15.1234567'",
        "2024-02-29 13:14:15.123456700",
    ),
    (
        "c_datetime2_3",
        "datetime2(3)",
        "'2024-02-29 13:14:15.123'",
        "2024-02-29 13:14:15.123000000",
    ),
    (
        "c_smalldatetime",
        "smalldatetime",
        "'2024-02-29 13:14:00'",
        "2024-02-29 13:14:00.000000000",
    ),
    (
        "c_datetimeoffset",
        "datetimeoffset(7)",
        "'2024-02-29 13:14:15.1234567 +05:30'",
        "2024-02-29 07:44:15.123456700 UTC",
    ),
    ("c_char", "char(5)", "'ab'", "ab   "),
    ("c_varchar", "varchar(50)", "'hello'", "hello"),
    (
        "c_varchar_max",
        "varchar(max)",
        "REPLICATE(CAST('x' AS varchar(max)), 10000)",
        "x" * 10000,
    ),
    ("c_nchar", "nchar(3)", "N'é'", "é  "),
    ("c_nvarchar", "nvarchar(50)", "N'é中文🙂'", "é中文🙂"),
    (
        "c_nvarchar_max",
        "nvarchar(max)",
        "REPLICATE(CAST(N'中' AS nvarchar(max)), 10000)",
        "中" * 10000,
    ),
    ("c_text", "text", "'legacy text'", "legacy text"),
    ("c_ntext", "ntext", "N'legacy ntext é'", "legacy ntext é"),
    ("c_binary", "binary(4)", "0x0102", b"\x01\x02\x00\x00"),
    ("c_varbinary", "varbinary(50)", "0x00FF10", b"\x00\xff\x10"),
    (
        "c_varbinary_max",
        "varbinary(max)",
        "CAST(REPLICATE(CAST('ab' AS varchar(max)), 5000) AS varbinary(max))",
        b"ab" * 5000,
    ),
    ("c_image", "image", "0xDEADBEEF", b"\xde\xad\xbe\xef"),
    ("c_uniqueidentifier", "uniqueidentifier", f"'{UID}'", UID),
    ("c_xml", "xml", "'<a b=\"1\">x</a>'", '<a b="1">x</a>'),
    ("c_hierarchyid", "hierarchyid", "'/1/2/'", "/1/2/"),
    ("c_sql_variant", "sql_variant", "CAST(42 AS int)", 42),
    ("c_json", "json", f"'{json.dumps(JSON_VALUE, ensure_ascii=False)}'", JSON_VALUE),
    ("c_vector", "vector(3)", "'[0.1, -2.5, 3e10]'", [0.1, -2.5, 3e10]),
    # MSSQLType maps TIMESTAMP (rowversion) to binary; the server fills it.
    ("c_rowversion", "rowversion", None, "8 bytes"),
)


def emit(line: str = "") -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def connect(uri: str) -> dbapi.Connection:
    return dbapi.connect(driver="mssql", db_kwargs={"uri": uri}, autocommit=True)


def with_query(uri: str, **params: str) -> str:
    scheme, netloc, path, query, fragment = urllib.parse.urlsplit(uri)
    merged = {**dict(urllib.parse.parse_qsl(query)), **params}
    return urllib.parse.urlunsplit(
        (scheme, netloc, path, urllib.parse.urlencode(merged), fragment)
    )


def run(conn: dbapi.Connection, sql: str) -> pa.Table | None:
    with conn.cursor() as cur:
        cur.execute(sql)
        try:
            return cur.fetch_arrow_table()
        except dbapi.Error:
            return None


def short(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {' '.join(str(exc).split())}"[:300]


# ---------------------------------------------------------------- MARS ----


def second_statement(conn: dbapi.Connection, case: str, out: dict) -> None:
    try:
        with conn.cursor() as cur:
            if case == "select":
                cur.execute("SELECT 1 AS x")
                out["result"] = cur.fetch_arrow_table().to_pylist()
            else:
                cur.execute("CREATE TABLE mars_probe_t (x int)")
                cur.adbc_ingest(
                    "mars_probe_t",
                    pa.table({"x": pa.array([1, 2], pa.int32())}),
                    mode="append",
                )
                cur.execute("SELECT COUNT(*) AS n FROM mars_probe_t")
                out["result"] = cur.fetch_arrow_table().to_pylist()
    except Exception as exc:
        out["error"] = short(exc)


def mars_case(uri: str, case: str, wait: float) -> dict:
    conn = connect(uri)
    run(conn, "IF OBJECT_ID('mars_probe_t') IS NOT NULL DROP TABLE mars_probe_t")
    stream = conn.cursor()
    stream.execute(MARS_SQL)
    reader = stream.fetch_record_batch()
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
    stream.close()
    after = ""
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
    rows = []
    for label, case_uri in (
        ("(none)", uri),
        (
            "MultipleActiveResultSets=true",
            with_query(uri, MultipleActiveResultSets="true"),
        ),
    ):
        for case in ("select", "ingest"):
            rows.append((label, case, mars_case(case_uri, case, wait)))
    emit("\n== MARS: second statement on one connection while a stream is open ==")
    emit(f"first batch of the stream: {rows[0][2]['first']} of {MARS_ROWS} rows")
    emit(
        f"{'connection option':<30} {'case':<7} {'second stmt':<14} {'stream':<8} detail"
    )
    for label, case, r in rows:
        emit(f"{label:<30} {case:<7} {r['second']:<14} {r['stream']:<8} {r['detail']}")


# --------------------------------------------------------------- types ----


def fmt_ns(scalar: pa.Scalar) -> str:
    """Render a timestamp or time scalar at nanosecond precision, unit-agnostic."""
    typ = scalar.type
    per_unit = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}[typ.unit]
    ns = scalar.value * per_unit
    whole, frac = divmod(ns, 10**9)
    if pa.types.is_time(typ):
        return f"{dt.time(whole // 3600, whole // 60 % 60, whole % 60):%H:%M:%S}.{frac:09d}"
    base = dt.datetime(1970, 1, 1) + dt.timedelta(seconds=whole)
    suffix = f" {typ.tz}" if typ.tz else ""
    return f"{base.year:04d}-{base:%m-%d %H:%M:%S}.{frac:09d}{suffix}"


def to_py(scalar: pa.Scalar) -> object:
    if not scalar.is_valid:
        return None
    if pa.types.is_timestamp(scalar.type) or pa.types.is_time(scalar.type):
        return fmt_ns(scalar)
    if pa.types.is_struct(scalar.type):
        return {field.name: to_py(scalar[field.name]) for field in scalar.type}
    return scalar.as_py()


def as_float32(values: list) -> list:
    return [struct.unpack("f", struct.pack("f", v))[0] for v in values]


def verdict(expected: object, got: object) -> str:
    """Compare a fetched value to the expected one, naming any qualification."""
    if expected == "8 bytes":
        return "exact" if isinstance(got, bytes) and len(got) == 8 else "differs"
    if got == expected:
        return "exact"
    if isinstance(got, str) and isinstance(expected, dict):
        return "exact as text" if json.loads(got) == expected else "differs"
    if isinstance(got, str) and isinstance(expected, list):
        # vector(n) is float32 in the engine: compare at float32 precision.
        return (
            "exact as text"
            if as_float32(json.loads(got)) == as_float32(expected)
            else "differs"
        )
    if isinstance(got, str) and got == f"{expected} UTC":
        return "exact, +UTC"
    if str(got).upper() == str(expected).upper():
        return f"exact as {type(got).__name__}"
    return "differs"


def clip(value: object) -> str:
    text = repr(value)
    return text if len(text) <= 56 else text[:53] + "..."


def sql_types(conn: dbapi.Connection, table: str) -> dict[str, str]:
    rows = run(
        conn,
        "SELECT c.name AS col, TYPE_NAME(c.user_type_id) AS typ, "
        "CAST(c.max_length AS int) AS len, CAST(c.precision AS int) AS p, "
        "CAST(c.scale AS int) AS s FROM sys.columns c "
        f"WHERE c.object_id = OBJECT_ID('{table}') ORDER BY c.column_id",
    ).to_pylist()
    out = {}
    for r in rows:
        typ, length = r["typ"], r["len"]
        if typ in ("decimal", "numeric"):
            typ = f"{typ}({r['p']},{r['s']})"
        elif typ in ("varchar", "nvarchar", "varbinary", "char", "nchar", "binary"):
            n = length // 2 if typ.startswith("n") else length
            typ = f"{typ}(max)" if length == -1 else f"{typ}({n})"
        elif typ in ("datetime2", "datetimeoffset", "time"):
            typ = f"{typ}({r['s']})"
        out[r["col"]] = typ
    return out


def read_columns(conn: dbapi.Connection) -> tuple[dict, dict]:
    columns, errors = {}, {}
    for name, *_ in TYPE_CASES:
        try:
            columns[name] = run(
                conn, f"SELECT {name} FROM probe_types ORDER BY id"
            ).column(0)
        except Exception as exc:
            errors[name] = short(exc)
    return columns, errors


def ingest_back(conn: dbapi.Connection, name: str, src: pa.ChunkedArray) -> tuple:
    table = f"probe_ing_{name}"
    try:
        with conn.cursor() as cur:
            cur.adbc_ingest(table, pa.table({name: src}), mode="create")
        created = sql_types(conn, table).get(name, "?")
        dst = run(conn, f"SELECT {name} FROM {table}").column(0)
    except Exception as exc:
        return "-", "ingest error", short(exc)
    if src.type == dst.type and src.equals(dst):
        return created, "equal", ""
    if [to_py(s) for s in src] == [to_py(s) for s in dst]:
        return created, "equal values", f"back as {dst.type}"
    return created, "differs", f"back as {dst.type}: {clip(to_py(dst[0]))}"


DTO_OPTIONS = (
    {},
    {"mssql.query.datetimeoffset_precision": "preserve_precision"},
    {"mssql.query.datetimeoffset_type": "timestamp_with_offset"},
)


def datetime_options(uri: str) -> None:
    """Show what the driver's datetimeoffset options change for each timestamp type."""
    emit(
        "\n== Timestamp types under the driver's mssql.query.datetimeoffset_* options =="
    )
    emit(f"{'option':<52} {'SQL type':<18} {'Arrow type':<30} fetched")
    for opts in DTO_OPTIONS:
        conn = dbapi.connect(
            driver="mssql", db_kwargs={"uri": uri, **opts}, autocommit=True
        )
        label = (
            ", ".join(f"{k.rsplit('.', 1)[1]}={v}" for k, v in opts.items())
            or "(default)"
        )
        for name, typ, _, _ in TYPE_CASES:
            if not typ.startswith(("datetime", "smalldatetime")):
                continue
            col = run(conn, f"SELECT {name} FROM probe_types ORDER BY id").column(0)
            emit(
                f"{label:<52} {typ:<18} {str(col.type)[:30]:<30} {clip(to_py(col[0]))}"
            )


def types(uri: str) -> None:
    conn = connect(uri)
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

    try:
        run(conn, "SELECT * FROM probe_types")
        emit("\nSELECT * of the whole table: ok")
    except Exception as exc:
        emit(f"\nSELECT * of the whole table: {short(exc)}")
    columns, errors = read_columns(conn)

    emit(
        "\n== Types: SQL type -> Arrow type via fetch_arrow_table (row 1 values, row 2 NULLs) =="
    )
    emit(f"{'SQL type':<18} {'Arrow type':<30} {'value':<14} {'NULL':<5} fetched")
    for name, typ, _, expected in TYPE_CASES:
        if name in errors:
            emit(f"{typ:<18} {'-':<30} {'read error':<14} {'-':<5} {errors[name]}")
            continue
        col = columns[name]
        got = to_py(col[0])
        null = "ok" if typ == "rowversion" or not col[1].is_valid else "NOT NULL"
        emit(
            f"{typ:<18} {str(col.type):<30} {verdict(expected, got):<14} {null:<5} {clip(got)}"
        )

    emit("\n== adbc_ingest of each fetched Arrow column into a new table, read back ==")
    emit(
        f"{'SQL type':<18} {'Arrow type':<30} {'ingest created':<18} {'round trip':<13} detail"
    )
    for name, typ, _, _ in TYPE_CASES:
        if name not in columns:
            continue
        created, same, detail = ingest_back(conn, name, columns[name])
        emit(
            f"{typ:<18} {str(columns[name].type):<30} {created:<18} {same:<13} {detail}"
        )
    datetime_options(uri)


# ---------------------------------------------------------------- main ----


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--uri", default=DEFAULT_URI, help="admin URI (default: %(default)s)"
    )
    parser.add_argument("--database", default="xorq_adbc_probe")
    parser.add_argument(
        "--mars-wait", type=float, default=10.0, help="seconds before 'blocks'"
    )
    parser.add_argument("--skip-mars", action="store_true")
    parser.add_argument("--skip-types", action="store_true")
    args = parser.parse_args()

    admin = connect(args.uri)
    info = admin.adbc_get_info()
    version = run(admin, "SELECT @@VERSION AS v").column(0)[0].as_py().splitlines()[0]
    emit(f"server:  {version.strip()}")
    emit(
        f"driver:  {info.get('driver_name')} {info.get('driver_version')}"
        f" (arrow {info.get('driver_arrow_version')})"
    )
    emit(
        f"python:  adbc-driver-manager {adbc_driver_manager.__version__}, pyarrow {pa.__version__}"
    )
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
    finally:
        run(admin, drop)


if __name__ == "__main__":
    main()
