"""Type conversions between the ADBC driver's Arrow and an expression's schema
(review findings kata ca26, d519, rx5k).

Every read path (``to_pyarrow``, ``to_pyarrow_batches``, ``execute``, the
backend's own ``execute`` and ``into_backend``) must return the same values,
typed as the expression's schema says.
"""

from __future__ import annotations

import decimal
import uuid
from collections.abc import Callable, Iterator

import pandas as pd
import pyarrow as pa
import pytest

import xorq.api as xo
from xorq.backends.mssql import Backend
from xorq.common.exceptions import XorqTypeError
from xorq.vendor.ibis import util
from xorq.vendor.ibis.expr import types as ir


pytestmark = pytest.mark.mssql


# -- uniqueidentifier (ca26) ------------------------------------------------

# Asymmetric in every group, so a mixed-endian (SQL Server GUID) byte order
# would show; the second is the review's ASCII case, whose raw bytes are
# valid UTF-8 ('ABCDEFGHIJKLMNOP') and so once read back as that text.
UUIDS = (
    uuid.UUID("0e984725-c51c-4bf4-9960-e1c80e27aba0"),
    uuid.UUID("41424344-4546-4748-494a-4b4c4d4e4f50"),
)


@pytest.fixture
def uuid_table(con: Backend) -> Iterator[ir.Table]:
    name = util.gen_name("mssql_uuid")
    con._execute(f"CREATE TABLE [{name}] (id int, u uniqueidentifier)")
    values = ", ".join(f"({i}, '{u}')" for i, u in enumerate(UUIDS))
    con._execute(f"INSERT INTO [{name}] VALUES {values}, ({len(UUIDS)}, NULL)")
    try:
        yield con.table(name).order_by("id")
    finally:
        con.drop_table(name, force=True)


def test_uniqueidentifier_is_a_uuid_column(uuid_table: ir.Table) -> None:
    assert uuid_table.schema()["u"].is_uuid()


def test_the_driver_bytes_are_in_rfc_order(con: Backend, uuid_table: ir.Table) -> None:
    # the server's own text form agrees with the canonical text read back
    name = uuid_table.op().parent.name
    rows = con.fetch_rows(
        f"SELECT LOWER(CAST(u AS char(36))) FROM [{name}] ORDER BY id"
    )
    assert [r[0] for r in rows] == [*map(str, UUIDS), None]


ARROW_READS: dict[str, Callable[[Backend, ir.Table], pa.Table]] = {
    "to_pyarrow": lambda con, t: t.to_pyarrow(),
    "backend.to_pyarrow": lambda con, t: con.to_pyarrow(t),
    "to_pyarrow_batches": lambda con, t: t.to_pyarrow_batches().read_all(),
    "into_duckdb": lambda con, t: t.into_backend(xo.duckdb.connect()).to_pyarrow(),
}


@pytest.mark.parametrize("read", ARROW_READS.values(), ids=ARROW_READS.keys())
def test_uuid_reads_as_canonical_text(
    con: Backend, uuid_table: ir.Table, read: Callable
) -> None:
    result = read(con, uuid_table)
    assert result.schema.field("u").type == pa.string()
    assert result.column("u").to_pylist() == [*map(str, UUIDS), None]


PANDAS_READS: dict[str, Callable[[Backend, ir.Table], object]] = {
    "execute": lambda con, t: t.execute(),
    "backend.execute": lambda con, t: con.execute(t),
}


@pytest.mark.parametrize("read", PANDAS_READS.values(), ids=PANDAS_READS.keys())
def test_uuid_executes_as_uuid_objects(
    con: Backend, uuid_table: ir.Table, read: Callable
) -> None:
    assert read(con, uuid_table).u.tolist() == [*UUIDS, None]


def test_a_uuid_column_filters_on_a_uuid_literal(uuid_table: ir.Table) -> None:
    expr = uuid_table.filter(uuid_table.u == xo.literal(str(UUIDS[0]), "uuid"))
    assert expr.select("id").to_pyarrow().column("id").to_pylist() == [0]


def test_uuid_batches_read_across_many_rows(con: Backend) -> None:
    # several driver batches, and a slice offset into each
    values = [uuid.uuid4() for _ in range(70_000)] + [None]
    data = pa.table(
        {
            "id": pa.array(range(len(values)), pa.int32()),
            "u": pa.array([v and v.bytes for v in values], pa.uuid()),
        }
    )
    name = util.gen_name("mssql_uuid_many")
    try:
        t = con.create_table(name, data)
        result = t.order_by("id").to_pyarrow()
        assert result.column("u").to_pylist() == [v and str(v) for v in values]
    finally:
        con.drop_table(name, force=True)


def test_an_arrow_uuid_column_ingests_as_uniqueidentifier(con: Backend) -> None:
    data = pa.table({"u": pa.array([UUIDS[0].bytes, None], pa.uuid())})
    name = util.gen_name("mssql_uuid_ingest")
    try:
        t = con.create_table(name, data)
        assert t.schema()["u"].is_uuid()
        assert con.fetch_rows(f"SELECT CAST(u AS char(36)) FROM [{name}]") == [
            (str(UUIDS[0]).upper(),),
            (None,),
        ]
        assert t.to_pyarrow().column("u").to_pylist() == [str(UUIDS[0]), None]
    finally:
        con.drop_table(name, force=True)


def test_a_fixed_size_binary_column_ingests_as_binary(con: Backend) -> None:
    data = pa.table({"b": pa.array([UUIDS[0].bytes, None], pa.binary(16))})
    name = util.gen_name("mssql_fsb_ingest")
    try:
        t = con.create_table(name, data)
        assert t.schema()["b"].is_binary()
        assert t.to_pyarrow().column("b").to_pylist() == [UUIDS[0].bytes, None]
    finally:
        con.drop_table(name, force=True)


def test_a_uuid_typed_memtable_round_trips(con: Backend) -> None:
    mt = xo.memtable({"u": [str(UUIDS[0]), None]}, schema={"u": "uuid"})
    assert con.to_pyarrow(mt).column("u").to_pylist() == [str(UUIDS[0]), None]
    assert con.execute(mt).u.tolist() == [UUIDS[0], None]


# -- decimals (d519) ----------------------------------------------------------

D = decimal.Decimal

DECIMALS = pa.table(
    {
        "id": pa.array([1, 2, 3], pa.int32()),
        "d": pa.array([D("1.10"), D("-2.55"), D("3.34")], pa.decimal128(10, 2)),
        "e": pa.array([D("3.000"), D("7.125"), None], pa.decimal128(12, 3)),
    }
)

# SQL Server types each result wider than ibis does (avg(decimal(10,2)) is
# decimal(38,6), d * d decimal(21,4), d + e decimal(13,3)), so the reader
# narrows it to the expression's type, rounding half away from zero as a
# SQL CAST does on SQL Server, postgres and duckdb.
DECIMAL_CASES: dict[str, tuple[Callable[[ir.Table], ir.Table], list]] = {
    "sum": (lambda t: t.aggregate(v=t.d.sum()), [D("1.89")]),
    "mean": (lambda t: t.aggregate(v=t.d.mean()), [D("0.63")]),
    # avg(e) = 5.0625
    "mean_wider_scale": (lambda t: t.aggregate(v=t.e.mean()), [D("5.063")]),
    # 1.21, 6.5025, 11.1556
    "product": (
        lambda t: t.order_by("id").select(v=t.d * t.d),
        [D("1.21"), D("6.50"), D("11.16")],
    ),
    # 3.3, -18.16875
    "product_mixed": (
        lambda t: t.order_by("id").select(v=t.d * t.e),
        [D("3.30"), D("-18.17"), None],
    ),
    # 4.1, 4.575
    "sum_mixed": (
        lambda t: t.order_by("id").select(v=t.d + t.e),
        [D("4.10"), D("4.58"), None],
    ),
    "division": (
        lambda t: t.order_by("id").select(v=t.d / 3),
        [1.1 / 3, -2.55 / 3, 3.34 / 3],
    ),
    "division_by_decimal": (
        lambda t: t.order_by("id").select(v=t.d / t.e),
        [1.1 / 3, -2.55 / 7.125, None],
    ),
}


@pytest.fixture(scope="module")
def decimal_tables(con: Backend) -> Iterator[tuple[ir.Table, ir.Table]]:
    name = util.gen_name("mssql_decimal")
    try:
        yield (
            con.create_table(name, DECIMALS),
            xo.duckdb.connect().create_table(name, DECIMALS),
        )
    finally:
        con.drop_table(name, force=True)


@pytest.mark.parametrize(
    ("case", "expected"), DECIMAL_CASES.values(), ids=DECIMAL_CASES.keys()
)
def test_decimal_results(
    decimal_tables: tuple[ir.Table, ir.Table], case: Callable, expected: list
) -> None:
    mssql, duckdb = decimal_tables
    expr = case(mssql)
    typ = expr.schema()["v"].to_pyarrow()
    for result in (expr.to_pyarrow(), expr.to_pyarrow_batches().read_all()):
        assert result.schema.field("v").type == typ
        assert result.column("v").to_pylist() == pytest.approx(expected)
    assert _nulls_as_none(expr.execute().v) == pytest.approx(expected)
    # duckdb's execute agrees, but for a tie, which its pandas conversion
    # rounds half to even; its to_pyarrow drops the extra digits instead
    # (an unchecked pyarrow cast)
    if case is not DECIMAL_CASES["mean_wider_scale"][0]:
        assert _nulls_as_none(case(duckdb).execute().v) == pytest.approx(expected)


def _nulls_as_none(series: pd.Series) -> list:
    return [None if pd.isna(v) else v for v in series]


def test_decimal_narrowing_rounds_like_a_server_cast(con: Backend) -> None:
    rows = con.fetch_rows(
        "SELECT CAST(3.34 * 3.34 AS decimal(10, 2)), "
        "CAST(-2.55 * 7.125 AS decimal(10, 2)), CAST(5.0625 AS decimal(12, 3))"
    )
    assert rows == [(D("11.16"), D("-18.17"), D("5.063"))]


def test_a_decimal_too_wide_for_its_type_raises(con: Backend) -> None:
    # never silently wrapped: 99999999.99 squared has no decimal(10, 2) form
    data = pa.table({"d": pa.array([D("99999999.99")], pa.decimal128(10, 2))})
    name = util.gen_name("mssql_decimal_wide")
    try:
        t = con.create_table(name, data)
        with pytest.raises(pa.ArrowInvalid, match="precision"):
            t.select(v=t.d * t.d).to_pyarrow()
    finally:
        con.drop_table(name, force=True)


# -- NaN / Inf and nanosecond timestamps on ingest (rx5k) ---------------------

INGESTS: dict[str, Callable[[Backend, pa.Table, str], object]] = {
    "memtable": lambda con, data, name: con.to_pyarrow(xo.memtable(data)),
    "create_table": lambda con, data, name: con.create_table(name, data),
    "read_record_batches": lambda con, data, name: con.read_record_batches(
        pa.RecordBatchReader.from_batches(data.schema, data.to_batches()), name
    ),
    "into_backend": lambda con, data, name: (
        xo.duckdb.connect().create_table(name, data).into_backend(con).to_pyarrow()
    ),
}


@pytest.mark.parametrize("ingest", INGESTS.values(), ids=INGESTS.keys())
@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
def test_a_non_finite_float_is_refused_naming_the_column(
    con: Backend, ingest: Callable, value: float
) -> None:
    data = pa.table({"ok": [1.0, 2.0], "f": [1.5, value]})
    name = util.gen_name("mssql_nonfinite")
    try:
        with pytest.raises(XorqTypeError, match=r"column 'f'.*NaN or infinity"):
            ingest(con, data, name)
        assert name not in con.list_tables()
    finally:
        con.drop_table(name, force=True)


@pytest.mark.parametrize("ingest", INGESTS.values(), ids=INGESTS.keys())
def test_finite_floats_and_nulls_still_load(con: Backend, ingest: Callable) -> None:
    data = pa.table({"f": pa.array([1.5, None, -0.0, 1e308], pa.float64())})
    name = util.gen_name("mssql_finite")
    try:
        ingest(con, data, name)
    finally:
        con.drop_table(name, force=True)


NS = pa.array([1_700_000_000_123_456_789, None], pa.timestamp("ns"))


@pytest.mark.parametrize("ingest", INGESTS.values(), ids=INGESTS.keys())
def test_sub_microsecond_timestamps_are_refused_naming_the_column(
    con: Backend, ingest: Callable
) -> None:
    # the driver reads every timestamp back at microseconds, so the last
    # three digits would come back as zeros under a type claiming them
    name = util.gen_name("mssql_ns")
    try:
        with pytest.raises(XorqTypeError, match=r"column 'ts'.*microsecond"):
            ingest(con, pa.table({"ts": NS}), name)
    finally:
        con.drop_table(name, force=True)


@pytest.mark.parametrize("tz", (None, "UTC"))
def test_whole_microsecond_ns_timestamps_round_trip(con: Backend, tz: str) -> None:
    ns = pa.array([1_700_000_000_123_456_000, None], pa.timestamp("ns", tz=tz))
    data = pa.table({"ts": ns})
    assert con.to_pyarrow(xo.memtable(data)).equals(data)
