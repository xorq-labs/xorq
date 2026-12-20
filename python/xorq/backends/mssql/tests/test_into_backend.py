"""into_backend to and from SQL Server, and the deferred reads into it.

Into mssql, a remote table is ingested over ADBC (``read_record_batches``, on
a connection of its own) as a durable ``gen_name()`` placeholder table that is
dropped when the query finishes; out of mssql, the result streams through the
ADBC reader on its own connection. Every test checks that no placeholder
table is left behind.

The shared fan-out shapes run against mssql as the target, as they do for
duckdb and datafusion.
"""

from __future__ import annotations

import decimal
import gc
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

import xorq.api as xo
from xorq.backends.mssql import Backend
from xorq.backends.tests.into_backend_fanout import *  # noqa: F403
from xorq.caching import ParquetSnapshotCache
from xorq.common.exceptions import XorqTypeError
from xorq.common.utils.defer_utils import deferred_read_csv, deferred_read_parquet
from xorq.common.utils.mssql_utils import MSSQLADBC
from xorq.tests.util import assert_frame_equal
from xorq.vendor.ibis import util
from xorq.vendor.ibis.expr import types as ir


COLUMNS = ("id", "int_col", "string_col", "double_col")


@pytest.fixture
def target(con: Backend) -> Backend:
    """The fan-out shapes' target backend: SQL Server."""
    return con


@pytest.fixture
def no_leaked_tables(con: Backend, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail the test if a table it ingested (an into_backend placeholder, a
    memtable, a read) is still there afterwards.

    The names are recorded where they are ingested rather than diffed from
    ``list_tables``: the shared test engine has other writers.
    """
    created = []
    adbc_ingest = MSSQLADBC.adbc_ingest
    register = Backend._register_in_memory_table

    def recording_ingest(self, table_name, *args, **kwargs):
        created.append(table_name)
        return adbc_ingest(self, table_name, *args, **kwargs)

    def recording_register(self, op):
        created.append(op.name)
        return register(self, op)

    monkeypatch.setattr(MSSQLADBC, "adbc_ingest", recording_ingest)
    monkeypatch.setattr(Backend, "_register_in_memory_table", recording_register)
    yield
    gc.collect()  # memtable tables are dropped when their expression is collected
    leaked = sorted(set(created) & set(con.list_tables()))
    for name in leaked:
        con.drop_table(name, force=True)
    assert not leaked, f"tables left behind: {leaked}"


pytestmark = pytest.mark.usefixtures("no_leaked_tables")


@pytest.fixture
def small(alltypes: ir.Table) -> ir.Table:
    return alltypes.select(*COLUMNS).filter(lambda t: t.id < 50)


def test_into_backend_partition_window_count(  # noqa: F811
    df: pd.DataFrame, target: Backend
) -> None:
    # Shadows the shared shape, whose empty count is duckdb's: duckdb re-scans
    # a PARTITION BY-only window's input below the SQL. SQL Server reads the
    # placeholder through one ingest, so the count is the SQL's own.
    rt = xo.memtable(df).into_backend(target, "t")
    expr = rt.mutate(s=rt.v.sum().over(xo.window(group_by="k")))
    assert reader_counts(expr) == [1]  # noqa: F405
    assert expr.execute().sort_values("id").s.tolist() == [30, 30, 70, 70]


def _sorted(df: pd.DataFrame, by: str = "id") -> pd.DataFrame:
    return df.sort_values(by).reset_index(drop=True)


@pytest.fixture(params=("duckdb", "datafusion"))
def other(request: pytest.FixtureRequest) -> xo.Backend:
    return getattr(xo, request.param).connect()


def test_mssql_into_other(small: ir.Table, other: xo.Backend) -> None:
    expected = _sorted(small.execute())
    moved = small.into_backend(other, "from_mssql")
    assert _sorted(moved.execute()).equals(expected)
    # and a query on the other engine over the moved rows
    agg = moved.group_by("int_col").agg(n=moved.id.count()).order_by("int_col")
    assert agg.execute().n.sum() == len(expected)


def test_other_into_mssql(small: ir.Table, other: xo.Backend, con: Backend) -> None:
    df = _sorted(small.execute())
    local = other.create_table("to_mssql", df)
    moved = local.into_backend(con)
    # a join on SQL Server between the ingested placeholder and a real table
    joined = moved.join(con.table("functional_alltypes"), "id").select(
        moved.id, moved.string_col, other_int=con.table("functional_alltypes").int_col
    )
    result = _sorted(joined.execute())
    assert result.id.tolist() == df.id.tolist()
    assert result.other_int.tolist() == df.int_col.tolist()


def test_mssql_into_mssql_across_connections(
    small: ir.Table, mssql_settings: dict
) -> None:
    other = xo.mssql.connect(**mssql_settings)
    try:
        moved = small.into_backend(other)
        expected = _sorted(small.execute())
        assert _sorted(moved.execute()).equals(expected)
    finally:
        other.disconnect()


def test_round_trip_mssql_duckdb_mssql(small: ir.Table, con: Backend) -> None:
    ddb = xo.duckdb.connect()
    expr = (
        small.into_backend(ddb)
        .mutate(doubled=lambda t: t.int_col * 2)
        .into_backend(con)
        .filter(lambda t: t.doubled > 4)
    )
    df = small.execute()
    expected = _sorted(df[df.int_col * 2 > 4].assign(doubled=lambda d: d.int_col * 2))
    assert_frame_equal(_sorted(expr.execute()), expected, check_dtype=False)


def test_cached_into_backend(small: ir.Table, tmp_path: Path) -> None:
    # a snapshot cache: a data-sensitive cache (ParquetCache) refuses an mssql
    # source until a SQL Server freshness signal exists (MSSQLFreshnessUnavailable)
    ddb = xo.duckdb.connect()
    expr = (
        small.into_backend(ddb)
        .group_by("int_col")
        .agg(n=lambda t: t.id.count())
        .cache(ParquetSnapshotCache.from_kwargs(relative_path=tmp_path))
    )
    first = expr.execute()
    assert list(tmp_path.rglob("*.parquet"))
    second = expr.execute()
    assert_frame_equal(_sorted(first, "int_col"), _sorted(second, "int_col"))


def test_into_mssql_to_pyarrow_batches(con: Backend) -> None:
    df = pd.DataFrame({"id": [1, 2, 3], "MixedCase": ["a", "b", "c"]})
    moved = xo.memtable(df).into_backend(con)
    result = moved.to_pyarrow_batches().read_pandas()
    # a mixed-case column name survives the ingest and the query, quoted
    assert_frame_equal(_sorted(result), df)


def test_deferred_read_parquet_into_mssql(con: Backend, parquet_dir: Path) -> None:
    expr = deferred_read_parquet(
        parquet_dir / "awards_players.parquet", con, "awards_players_pq"
    )
    expected = len(pd.read_parquet(parquet_dir / "awards_players.parquet"))
    try:
        assert expr.count().execute() == expected
        # mode="replace" (defer_utils._ADBC_BACKENDS): a second execution
        # re-ingests over the existing table instead of failing on it
        assert expr.count().execute() == expected
    finally:
        con.drop_table("awards_players_pq", force=True)


def test_deferred_read_csv_into_mssql(con: Backend, csv_dir: Path) -> None:
    expr = deferred_read_csv(csv_dir / "awards_players.csv", con, "awards_players_csv")
    expected = pd.read_csv(csv_dir / "awards_players.csv")
    try:
        assert expr.count().execute() == len(expected)
        assert expr.count().execute() == len(expected)
        assert set(expr.columns) == set(expected.columns)
    finally:
        con.drop_table("awards_players_csv", force=True)


def test_read_parquet_into_mssql(con: Backend, parquet_dir: Path) -> None:
    t = con.read_parquet(parquet_dir / "awards_players.parquet")
    try:
        expected = pd.read_parquet(parquet_dir / "awards_players.parquet")
        assert t.count().execute() == len(expected)
    finally:
        con.drop_table(t.get_name(), force=True)


def test_read_csv_into_mssql(con: Backend, csv_dir: Path) -> None:
    # not awards_players.csv or batting.csv: their all-empty columns infer as
    # `null`, which SQL Server cannot hold (test_unsupported_arrow_types_refused)
    t = con.read_csv(csv_dir / "diamonds.csv")
    try:
        expected = pd.read_csv(csv_dir / "diamonds.csv")
        assert t.count().execute() == len(expected)
    finally:
        con.drop_table(t.get_name(), force=True)


@pytest.mark.parametrize(
    ("array", "expected"),
    (
        pytest.param(
            pa.array([-128, 127, None], pa.int8()), [-128, 127, None], id="int8"
        ),
        pytest.param(pa.array([0, 255], pa.uint8()), [0, 255], id="uint8"),
        pytest.param(pa.array([0, 65535], pa.uint16()), [0, 65535], id="uint16"),
        pytest.param(
            pa.array([0, 2**32 - 1], pa.uint32()), [0, 2**32 - 1], id="uint32"
        ),
        pytest.param(
            pa.array([0, 2**64 - 1], pa.uint64()),
            [decimal.Decimal(0), decimal.Decimal(2**64 - 1)],
            id="uint64",
        ),
        pytest.param(
            pa.array([decimal.Decimal("1.25")], pa.decimal256(10, 2)),
            [decimal.Decimal("1.25")],
            id="decimal256-narrow",
        ),
        pytest.param(
            pa.array([datetime(2024, 1, 2)], pa.date64()),
            [datetime(2024, 1, 2).date()],
            id="date64",
        ),
    ),
)
def test_widened_arrow_types_round_trip(
    con: Backend, array: pa.Array, expected: list
) -> None:
    # types SQL Server lacks are widened to one that holds every value
    # (mssql_utils.ingestable_type), from duckdb as from pyarrow
    name = util.gen_name("mssql_widened")
    try:
        con.read_record_batches(pa.table({"c": array}), name)
        assert con.table(name).to_pyarrow().column("c").to_pylist() == expected
    finally:
        con.drop_table(name, force=True)


def test_unsigned_memtable_on_mssql(con: Backend) -> None:
    # a memtable registered on mssql directly widens the same way, and the
    # expression's schema narrows it back on the way out
    table = pa.table({"u": pa.array([1, 255], pa.uint8())})
    assert con.to_pyarrow(xo.memtable(table)).equals(table)


def test_unsigned_from_duckdb_into_mssql(con: Backend) -> None:
    ddb = xo.duckdb.connect()
    src = ddb.sql("SELECT 255::UTINYINT AS u8, 4294967295::UINTEGER AS u32")
    result = src.into_backend(con).to_pyarrow()
    assert result.to_pylist() == [{"u8": 255, "u32": 4294967295}]


@pytest.mark.parametrize(
    "array",
    (
        pytest.param(pa.array([{"a": 1}]), id="struct"),
        pytest.param(pa.array([[1, 2]]), id="list"),
        pytest.param(
            pa.array([[("a", 1)]], pa.map_(pa.string(), pa.int64())), id="map"
        ),
        pytest.param(pa.array([None, None], pa.null()), id="null"),
        pytest.param(pa.array([1], pa.duration("s")), id="duration"),
        pytest.param(
            pa.array([decimal.Decimal("1.25")], pa.decimal256(50, 2)),
            id="decimal256-wide",
        ),
    ),
)
def test_unsupported_arrow_types_refused(con: Backend, array: pa.Array) -> None:
    # refused before a connection opens, naming the column, with no table made
    name = util.gen_name("mssql_unsupported")
    try:
        with pytest.raises(XorqTypeError, match="cannot load column 'c'"):
            con.read_record_batches(pa.table({"c": array}), name)
        assert name not in con.list_tables()
    finally:
        con.drop_table(name, force=True)


def test_nested_column_refused_through_into_backend(con: Backend) -> None:
    ddb = xo.duckdb.connect()
    src = ddb.sql("SELECT 1 AS id, {'a': 1} AS s")
    with pytest.raises(XorqTypeError, match="cannot load column 's'"):
        src.into_backend(con).execute()


@pytest.mark.parametrize(
    "typ",
    (
        pytest.param(pa.large_string(), id="large_string"),
        pytest.param(pa.string_view(), id="string_view"),
    ),
)
def test_wide_string_types_ingest_as_nvarchar(con: Backend, typ: pa.DataType) -> None:
    moved = xo.memtable(pa.table({"s": pa.array(["a", None, "ü"], typ)})).into_backend(
        con
    )
    assert sorted(moved.execute().s.tolist(), key=str) == sorted(
        ["a", None, "ü"], key=str
    )


@pytest.mark.parametrize(
    "tz",
    (pytest.param("UTC", id="utc"), pytest.param("America/New_York", id="new-york")),
)
def test_tz_aware_timestamp_keeps_its_instant(con: Backend, tz: str) -> None:
    # The rule: SQL Server's datetime2 has no zone, so a tz-aware timestamp is
    # stored as its UTC wall-clock time; the expression's schema puts the zone
    # back on the way out, so the instant survives
    instant = datetime(2024, 1, 1, 12, tzinfo=timezone.utc)
    table = pa.table({"ts": pa.array([instant], pa.timestamp("us", tz=tz))})
    moved = xo.memtable(table).into_backend(con)
    result = moved.to_pyarrow()
    assert result.schema.field("ts").type.tz == tz
    assert result.column("ts").to_pylist()[0] == instant


@pytest.mark.xfail(
    strict=True,
    reason="compilers/mssql.py projects a boolean column as IIF(c <> 0, 1, 0), "
    "which reads NULL as false; the ingest stores the NULL",
)
def test_nullable_boolean_round_trips(con: Backend) -> None:
    moved = xo.memtable(pa.table({"b": pa.array([True, None])})).into_backend(con)
    assert moved.to_pyarrow().column("b").to_pylist() == [True, None]
