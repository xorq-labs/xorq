"""Live SQL Server 2025 tests: connect, catalog reads, DDL, queries, streams."""

from __future__ import annotations

import concurrent.futures
import gc
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest

import xorq.api as xo
from xorq.backends.mssql import Backend
from xorq.common.exceptions import TableNotFound
from xorq.common.utils.mssql_utils import (
    MSSQLFreshnessUnavailable,
    normalize_mssql_backend,
)
from xorq.vendor.ibis import util
from xorq.vendor.ibis.expr import types as ir


def test_connect_reports_sql_server_2025(con: Backend) -> None:
    assert "SQL Server 2025" in con.version
    assert con.current_catalog == "ibis_testing"
    assert con.current_database == "dbo"


def test_connect_env_reads_the_mssql_variables(
    mssql_settings: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in mssql_settings.items():
        monkeypatch.setenv(f"MSSQL_{name.upper()}", str(value))
    con = xo.mssql.connect_env()
    try:
        assert con.address == (
            mssql_settings["host"],
            mssql_settings["port"],
            mssql_settings["database"],
        )
        assert "SQL Server 2025" in con.version
        assert con.table("functional_alltypes").count().execute() > 0
    finally:
        con.disconnect()


def test_list_tables(con: Backend) -> None:
    tables = con.list_tables()
    assert "functional_alltypes" in tables
    assert con.list_tables(like="functional") == ["functional_alltypes"]


def test_get_schema(alltypes: ir.Table) -> None:
    schema = alltypes.schema()
    assert schema["id"].is_int32()
    assert schema["bool_col"].is_boolean()
    assert schema["bigint_col"].is_int64()
    assert schema["float_col"].is_float32()
    assert schema["double_col"].is_float64()
    assert schema["string_col"].is_string()
    assert schema["timestamp_col"].is_timestamp()


def test_get_schema_of_a_missing_table_raises(con: Backend) -> None:
    with pytest.raises(TableNotFound):
        con.table("no_such_table_here")


def test_filter_aggregate(alltypes: ir.Table) -> None:
    expr = (
        alltypes.filter(alltypes.int_col > 2)
        .group_by("string_col")
        .agg(n=alltypes.id.count(), total=alltypes.bigint_col.sum())
        .order_by("string_col")
    )
    result = expr.execute()
    expected = (
        alltypes.execute()
        .query("int_col > 2")
        .groupby("string_col", as_index=False)
        .agg(n=("id", "count"), total=("bigint_col", "sum"))
        .sort_values("string_col")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_join(alltypes: ir.Table) -> None:
    left = alltypes.select("id", "string_col").filter(alltypes.id < 100)
    right = alltypes.select("id", "int_col").filter(alltypes.id < 50)
    result = left.join(right, "id").execute()
    assert len(result) == 50
    assert set(result.columns) == {"id", "string_col", "int_col"}


def test_booleans_round_trip(alltypes: ir.Table) -> None:
    result = alltypes.select("bool_col").limit(10).to_pyarrow()
    assert result.schema.field("bool_col").type == pa.bool_()


def test_to_pyarrow_batches_streams_on_its_own_connection(
    con: Backend, alltypes: ir.Table
) -> None:
    """A stream left open must not block the next statement on the backend's
    connection, which SQL Server without MARS would refuse."""
    reader = con.to_pyarrow_batches(alltypes.select("id"), chunk_size=100)
    first = next(iter(reader))
    assert first.num_rows > 0
    # a second statement on the backend connection while the stream is open
    assert "functional_alltypes" in con.list_tables()
    rest = sum(batch.num_rows for batch in reader)
    assert first.num_rows + rest == alltypes.count().execute()


def test_two_streams_interleave(con: Backend, alltypes: ir.Table) -> None:
    a = iter(con._to_isolated_pyarrow_batches(alltypes.select("id")))
    b = iter(con._to_isolated_pyarrow_batches(alltypes.select("int_col")))
    assert next(a).num_rows and next(b).num_rows


SESSIONS_OF_THIS_PROCESS = (
    f"SELECT COUNT(*) FROM sys.dm_exec_sessions WHERE host_process_id = {os.getpid()}"
)
# a result too large for the driver to have buffered by the first batch
LARGE_RESULT = (
    "SELECT TOP 500000 a.id FROM functional_alltypes AS a "
    "CROSS JOIN functional_alltypes AS b"
)


def count_sessions(con: Backend) -> int:
    cur = con.raw_sql(SESSIONS_OF_THIS_PROCESS)
    try:
        [(n,)] = cur.fetchall()
    finally:
        cur.close()
    return n


def wait_for_sessions(con: Backend, expected: int, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while (n := count_sessions(con)) != expected and time.monotonic() < deadline:
        time.sleep(0.1)
    return n


@pytest.mark.parametrize(
    "read_first",
    (pytest.param(True, id="started"), pytest.param(False, id="unstarted")),
)
def test_closing_a_reader_closes_its_connection(con: Backend, read_first: bool) -> None:
    """``reader.close()`` releases the stream's own session (kata asj3), not
    only exhaustion or garbage collection."""
    baseline = count_sessions(con)
    reader = con.to_pyarrow_batches(con.sql(LARGE_RESULT))
    if read_first:
        assert reader.read_next_batch().num_rows
    assert count_sessions(con) == baseline + 1
    reader.close()
    assert wait_for_sessions(con, baseline) == baseline


def test_an_open_raw_sql_cursor_does_not_block_the_backend(con: Backend) -> None:
    """An unread ``raw_sql`` result must not hold the backend's connection
    (kata wdkh): ``list_tables`` used to hang silently until it was closed."""
    cur = con.raw_sql(LARGE_RESULT)
    # not ``with``: on a hang, its exit would wait for the blocked thread,
    # which only closing the cursor below releases
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        assert cur.fetchone() is not None
        tables = pool.submit(con.list_tables).result(timeout=10)
        assert "functional_alltypes" in tables
    finally:
        cur.close()
        pool.shutdown(wait=True)


RAW_SQL_QUERY = "SELECT TOP 3 id FROM functional_alltypes ORDER BY id"


@pytest.mark.parametrize(
    ("method", "check"),
    (
        pytest.param("fetchall", lambda r: r == [(0,), (1,), (2,)], id="fetchall"),
        pytest.param("fetchone", lambda r: r == (0,), id="fetchone"),
        pytest.param("fetchmany", lambda r: len(r) >= 1, id="fetchmany"),
        pytest.param(
            "fetch_arrow_table", lambda r: r.num_rows == 3, id="fetch_arrow_table"
        ),
        pytest.param("fetch_df", lambda r: len(r) == 3, id="fetch_df"),
    ),
)
def test_a_chained_raw_sql_fetch_reads_its_result(
    con: Backend, method: str, check: Callable[[Any], bool]
) -> None:
    """``con.raw_sql(q).fetchall()`` holds no reference to the returned
    cursor while ``fetchall`` runs; it must not be closed under the call.
    Called outside ``assert``: pytest's assertion rewriting keeps the
    intermediate cursor alive and would hide the bug."""
    result = getattr(con.raw_sql(RAW_SQL_QUERY), method)()
    assert check(result)


def test_a_chained_raw_sql_cursor_keeps_its_metadata_and_rows(con: Backend) -> None:
    # outside ``assert``, as above
    description = con.raw_sql(RAW_SQL_QUERY).description
    rows = list(con.raw_sql(RAW_SQL_QUERY))
    assert description[0][0] == "id"
    assert rows == [(0,), (1,), (2,)]


@pytest.mark.parametrize("method", ("fetch_record_batch", "fetch_arrow"))
def test_a_raw_sql_stream_outlives_its_cursor(con: Backend, method: str) -> None:
    """A streaming fetch keeps the connection open for as long as its reader."""
    reader = getattr(con.raw_sql(RAW_SQL_QUERY), method)()
    gc.collect()
    assert pa.RecordBatchReader.from_stream(reader).read_all().num_rows == 3


def test_raw_sql_writes_are_visible_to_the_backend(
    con: Backend, temp_table: str
) -> None:
    con.raw_sql(f"CREATE TABLE [{temp_table}] (a INT)")
    con.raw_sql(f"INSERT INTO [{temp_table}] VALUES (1), (2)")
    assert con.table(temp_table).count().execute() == 2


def test_a_raw_sql_cursor_closes_its_connection(con: Backend) -> None:
    baseline = count_sessions(con)
    with con.raw_sql("SELECT 1") as cur:
        assert cur.fetchall() == [(1,)]
        assert count_sessions(con) == baseline + 1
    assert wait_for_sessions(con, baseline) == baseline


def test_create_table_from_schema_and_drop(con: Backend, temp_table: str) -> None:
    t = con.create_table(temp_table, schema=xo.schema({"a": "int64", "b": "string"}))
    assert temp_table in con.list_tables()
    assert t.schema().names == ("a", "b")
    assert t.count().execute() == 0
    con.drop_table(temp_table)
    assert temp_table not in con.list_tables()


def test_create_table_from_arrow(con: Backend, temp_table: str) -> None:
    data = pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    t = con.create_table(temp_table, data)
    assert t.order_by("a").to_pyarrow().column("b").to_pylist() == ["x", "y", "z"]
    t = con.create_table(temp_table, pa.table({"a": [9]}), overwrite=True)
    assert t.execute()["a"].tolist() == [9]


def test_create_table_from_expression_is_server_side(
    con: Backend, alltypes: ir.Table, temp_table: str
) -> None:
    expr = alltypes.filter(alltypes.id < 10).select("id", "string_col")
    t = con.create_table(temp_table, expr)
    assert t.count().execute() == 10
    t = con.create_table(temp_table, expr.filter(expr.id < 5), overwrite=True)
    assert t.count().execute() == 5


def test_create_table_from_an_ordered_expression(
    con: Backend, alltypes: ir.Table, temp_table: str
) -> None:
    """SQL Server refuses ORDER BY in a derived table without TOP (Msg 1033);
    a table keeps no order, so the ordering is dropped (kata mk72)."""
    expr = alltypes.filter(alltypes.id < 10).order_by("id").select("id")
    t = con.create_table(temp_table, expr)
    assert sorted(t.id.execute().tolist()) == list(range(10))
    t = con.create_table(temp_table, expr.mutate(j=expr.id + 1), overwrite=True)
    assert t.count().execute() == 10


def test_an_ordered_limit_keeps_the_rows_it_selects(
    con: Backend, alltypes: ir.Table, temp_table: str
) -> None:
    expr = alltypes.order_by(alltypes.id.desc()).limit(3).select("id")
    t = con.create_table(temp_table, expr)
    expected = alltypes.order_by(alltypes.id.desc()).limit(3).id.execute().tolist()
    assert sorted(t.id.execute().tolist()) == sorted(expected)


def test_an_ordered_expression_caches_in_sql_server(
    con: Backend, alltypes: ir.Table
) -> None:
    expr = alltypes.filter(alltypes.id < 10).order_by("id").select("id", "bool_col")
    before = set(con.list_tables(like="xorq_cache"))
    try:
        cached = expr.cache(xo.SourceSnapshotCache.from_kwargs(source=con))
        assert cached.execute()["id"].tolist() == list(range(10))
    finally:
        for name in set(con.list_tables(like="xorq_cache")) - before:
            con.drop_table(name, force=True)


def test_a_failed_overwrite_keeps_the_old_table(
    con: Backend,
    alltypes: ir.Table,
    temp_table: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The drop and the rename run in one transaction: a rename that fails
    after the drop leaves the old table, and no build table (kata mk72)."""
    con.create_table(temp_table, pa.table({"a": [1, 2, 3]}))
    real_rename = Backend._rename

    def failing_rename(self: Backend, *args: Any) -> None:
        real_rename(self, *args)
        raise RuntimeError("injected rename failure")

    monkeypatch.setattr(Backend, "_rename", failing_rename)
    before = set(con.list_tables(like="mssql_table"))
    with pytest.raises(RuntimeError, match="injected rename failure"):
        con.create_table(temp_table, alltypes.select("id"), overwrite=True)
    assert con.table(temp_table).a.execute().tolist() == [1, 2, 3]
    assert set(con.list_tables(like="mssql_table")) == before


def test_overwrite_in_a_named_catalog(
    con: Backend, alltypes: ir.Table, temp_table: str
) -> None:
    database = (con.current_catalog, con.current_database)
    expr = alltypes.filter(alltypes.id < 5).select("id")
    con.create_table(temp_table, expr, database=database)
    t = con.create_table(
        temp_table, expr.filter(expr.id < 2), database=database, overwrite=True
    )
    assert sorted(t.id.execute().tolist()) == [0, 1]


def test_an_ipv6_host_connects(mssql_settings: dict) -> None:
    if mssql_settings["host"] not in ("localhost", "127.0.0.1"):
        pytest.skip("the server is not on this machine")
    con = xo.mssql.connect(**(mssql_settings | {"host": "::1"}))
    try:
        assert "SQL Server 2025" in con.version
    finally:
        con.disconnect()


def test_temp_tables_are_refused(con: Backend) -> None:
    with pytest.raises(Exception, match="temporary tables are not supported"):
        con.create_table("t", schema=xo.schema({"a": "int64"}), temp=True)


def test_memtable_is_a_durable_table_dropped_with_its_expression(
    con: Backend,
) -> None:
    t = xo.memtable({"a": [1, 2, 3]})
    name = t.op().name
    assert con.execute(t.a.sum()) == 6
    # durable: another session sees it (a #temp table it would not)
    other = con.clone()
    try:
        assert name in other.list_tables()
    finally:
        other.disconnect()
    del t
    gc.collect()
    assert name not in con.list_tables()


def collect_in_a_thread(holder: list, timeout: float = 30) -> None:
    """Drop ``holder``'s references and collect on a daemon thread, failing
    if that does not finish within ``timeout`` (a finalizer that waits on a
    lock would hang it for good)."""

    def collect() -> None:
        holder.clear()
        gc.collect()

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), "the memtable's cleanup is waiting"


# large enough that the server is still sending when the first batch arrives,
# so the stream holds its lock on the table
LARGE_MEMTABLE_ROWS = 1_000_000


def test_collecting_a_memtable_mid_stream_does_not_wait_on_the_stream(
    con: Backend,
) -> None:
    """kata 5s24: the drop is deferred until the stream closes."""
    n = LARGE_MEMTABLE_ROWS
    t = xo.memtable(pa.table({"a": pa.array(range(n)), "s": ["x" * 100] * n}))
    name = t.op().name
    reader = con.to_pyarrow_batches(t.filter(t.a >= 0))
    rows = reader.read_next_batch().num_rows
    holder = [t]
    del t
    collect_in_a_thread(holder)
    assert name in con.list_tables()  # still read by the stream
    rows += sum(batch.num_rows for batch in reader)
    assert rows == n
    assert name not in con.list_tables()  # dropped when the stream closed


def test_collecting_a_memtable_under_an_open_cursor_does_not_wait(
    con: Backend,
) -> None:
    """The drop runs on a connection of its own, not the backend's, which
    may carry an unread result (kata 5s24)."""
    other = con.clone()
    try:
        t = xo.memtable({"a": [1, 2, 3]})
        name = t.op().name
        assert other.execute(t.a.sum()) == 6
        holder = [t]
        del t
        with other.begin() as cur:
            cur.execute(LARGE_RESULT)
            reader = cur.fetch_record_batch()
            reader.read_next_batch()  # the rest is still on the connection
            collect_in_a_thread(holder)
            assert name not in con.list_tables()
            reader.read_all()
    finally:
        other.disconnect()


def test_disconnect_drops_the_memtable_tables(con: Backend) -> None:
    other = con.clone()
    t = xo.memtable({"a": [1, 2, 3]})
    name = t.op().name
    assert other.execute(t.a.sum()) == 6
    assert name in con.list_tables()
    other.disconnect()
    assert name not in con.list_tables()


def test_read_record_batches(con: Backend, temp_table: str) -> None:
    reader = pa.RecordBatchReader.from_batches(
        pa.schema({"a": pa.int64()}), [pa.record_batch({"a": [1, 2]})]
    )
    t = con.read_record_batches(reader, table_name=temp_table)
    assert t.count().execute() == 2


def test_create_and_drop_view(con: Backend, alltypes: ir.Table) -> None:
    name = util.gen_name("mssql_view")
    try:
        view = con.create_view(name, alltypes.filter(alltypes.id < 3))
        assert view.count().execute() == 3
    finally:
        con.drop_view(name, force=True)
    assert name not in con.list_tables()


def test_sql(con: Backend) -> None:
    t = con.sql("SELECT id, string_col FROM functional_alltypes WHERE id < 4")
    assert t.schema().names == ("id", "string_col")
    assert t.count().execute() == 4


def test_clone_connects_to_the_same_database(con: Backend) -> None:
    clone = con.clone()
    assert normalize_mssql_backend(clone) == normalize_mssql_backend(con)
    clone.disconnect()


def test_a_clone_keeps_the_extra_connect_parameters(mssql_settings: dict) -> None:
    """An extra driver parameter reaches the clone's connection (kata 60gy)."""
    app = util.gen_name("xorq_app")
    con = xo.mssql.connect(**mssql_settings, encrypt="true", **{"app name": app})
    clone = con.clone()
    try:
        assert clone.fetch_rows("SELECT APP_NAME()") == [(app,)]
        assert clone.fetch_rows(
            "SELECT encrypt_option FROM sys.dm_exec_connections"
            " WHERE session_id = @@SPID"
        ) == [("TRUE",)]
    finally:
        clone.disconnect()
        con.disconnect()


def test_snapshot_cache_works_and_freshness_cache_refuses(
    alltypes: ir.Table, tmp_path: Path
) -> None:
    expr = alltypes.filter(alltypes.id < 10).select("id")
    snapshot = xo.ParquetSnapshotCache.from_kwargs(relative_path=tmp_path / "snap")
    assert len(expr.cache(cache=snapshot).execute()) == 10
    assert len(expr.cache(cache=snapshot).execute()) == 10
    with pytest.raises(MSSQLFreshnessUnavailable):
        expr.cache(
            xo.ParquetCache.from_kwargs(relative_path=tmp_path / "fresh")
        ).execute()


def test_build_tokenizes_an_mssql_expression(
    alltypes: ir.Table, tmp_path: Path
) -> None:
    expr = alltypes.filter(alltypes.id < 10).select("id")
    build_dir = xo.build_expr(expr, builds_dir=tmp_path)
    assert build_dir.exists()
    assert build_dir == xo.build_expr(expr, builds_dir=tmp_path)
