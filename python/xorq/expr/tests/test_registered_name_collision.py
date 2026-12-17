"""Two registered leaves (deferred reads, memtables) of one expression that share
a table name but not content must raise, never return one leaf's rows for the
other's. The same leaf used twice, equal-content leaves and distinct names run.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

import xorq.api as xo
from xorq.caching import ParquetSnapshotCache
from xorq.common.exceptions import RegisteredNameCollisionError
from xorq.common.utils.defer_utils import deferred_read_parquet


def _connect_duckdb():
    # resolved inside the test: collection must not import duckdb, an optional
    # dependency, and its cases skip where it is not installed
    pytest.importorskip("duckdb")
    return xo.duckdb.connect()


ENGINES = (
    pytest.param(xo.connect, id="xorq-datafusion"),
    pytest.param(_connect_duckdb, id="duckdb"),
)

EXECUTE_METHODS = (
    pytest.param(lambda expr: expr.execute(), id="execute"),
    pytest.param(lambda expr: expr.to_pyarrow(), id="to_pyarrow"),
    pytest.param(lambda expr: expr.to_pyarrow_batches().read_all(), id="batches"),
)

# a joined to b on id: right rows are 1,100,-1; a collision reads one twice
EXPECTED = [(1, 100, -1)]


def _rows(expr) -> list[tuple]:
    return sorted(expr.execute().itertuples(index=False, name=None))


def _join(left, right):
    return left.join(right.rename(w="v"), "id")


@pytest.fixture
def parquet_dir(tmp_path: Path) -> Path:
    for name, value in (("a", 100), ("b", -1)):
        pd.DataFrame({"id": [1], "v": [value]}).to_parquet(tmp_path / f"{name}.parquet")
    return tmp_path


def _frame(value: int) -> pd.DataFrame:
    return pd.DataFrame({"id": [1], "v": [value]})


# --- collisions raise ---


@pytest.mark.parametrize("execute", EXECUTE_METHODS)
@pytest.mark.parametrize("connect", ENGINES)
def test_same_named_reads_on_one_con_raise(parquet_dir, connect, execute):
    con = connect()
    a = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="t")
    b = deferred_read_parquet(str(parquet_dir / "b.parquet"), con, table_name="t")

    with pytest.raises(RegisteredNameCollisionError) as excinfo:
        execute(_join(a, b))

    message = str(excinfo.value)
    assert "'t'" in message
    assert str(parquet_dir / "a.parquet") in message
    assert str(parquet_dir / "b.parquet") in message
    assert "distinct table_name=" in message


@pytest.mark.parametrize("execute", EXECUTE_METHODS)
def test_same_named_memtables_raise(execute):
    a = xo.memtable(_frame(100), name="t")
    b = xo.memtable(_frame(-1), name="t")

    with pytest.raises(
        RegisteredNameCollisionError,
        match=re.escape("2 different tables are registered under the name 't'"),
    ):
        execute(_join(a, b))


def test_same_named_memtables_on_duckdb_raise(parquet_dir):
    # the duckdb read pins the whole expression, memtables included, to duckdb
    con = _connect_duckdb()
    base = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="base")
    a = xo.memtable(_frame(100), name="t")
    b = xo.memtable(_frame(-1), name="t")
    expr = base.select("id").join(_join(a, b), "id")

    with pytest.raises(RegisteredNameCollisionError, match="memtable"):
        expr.execute()


@pytest.mark.parametrize("connect", ENGINES)
def test_read_and_memtable_sharing_a_name_raise(parquet_dir, connect):
    con = connect()
    a = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="t")
    b = xo.memtable(_frame(-1), name="t")

    with pytest.raises(RegisteredNameCollisionError, match="read_parquet.*memtable"):
        _join(a, b).execute()


def test_collision_inside_an_into_backend_payload_raises(parquet_dir):
    # the payload executes at its own boundary, which runs the same check
    con = xo.connect()
    a = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="t")
    b = deferred_read_parquet(str(parquet_dir / "b.parquet"), con, table_name="t")
    expr = _join(a, b).into_backend(_connect_duckdb())

    with pytest.raises(RegisteredNameCollisionError):
        expr.execute()


# --- non-collisions run ---


@pytest.mark.parametrize("connect", ENGINES)
def test_same_read_used_twice_runs(parquet_dir, connect):
    a = deferred_read_parquet(str(parquet_dir / "a.parquet"), connect(), table_name="t")

    assert _rows(_join(a, a)) == [(1, 100, 100)]


@pytest.mark.parametrize("connect", ENGINES)
def test_equal_reads_built_twice_under_one_name_run(parquet_dir, connect):
    con = connect()
    path = str(parquet_dir / "a.parquet")
    a = deferred_read_parquet(path, con, table_name="t")
    a_again = deferred_read_parquet(path, con, table_name="t")

    assert _rows(_join(a, a_again)) == [(1, 100, 100)]


def test_equal_content_memtables_under_one_name_run():
    # two frame objects, equal content: registering either serves both
    a = xo.memtable(_frame(100), name="t")
    a_again = xo.memtable(_frame(100), name="t")

    assert _rows(_join(a, a_again)) == [(1, 100, 100)]


@pytest.mark.parametrize("connect", ENGINES)
def test_distinct_read_names_run(parquet_dir, connect):
    con = connect()
    a = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="ta")
    b = deferred_read_parquet(str(parquet_dir / "b.parquet"), con, table_name="tb")

    assert _rows(_join(a, b)) == EXPECTED


def test_distinct_memtable_names_run():
    a = xo.memtable(_frame(100), name="ta")
    b = xo.memtable(_frame(-1), name="tb")

    assert _rows(_join(a, b)) == EXPECTED


def test_same_named_memtables_in_separate_into_backend_payloads_run():
    # each payload is its own boundary and registers on its own; no collision
    con = _connect_duckdb()
    a = xo.memtable(_frame(100), name="t").into_backend(con)
    b = xo.memtable(_frame(-1), name="t").into_backend(con)

    assert _rows(_join(a, b)) == EXPECTED


# --- the check moves no key ---


@pytest.mark.parametrize(
    "make_expr",
    (
        pytest.param(
            lambda: _join(
                xo.memtable(_frame(100), name="t"), xo.memtable(_frame(100), name="t")
            ),
            id="same-name-same-content",
        ),
        pytest.param(
            lambda: _join(
                xo.memtable(_frame(100), name="ta"), xo.memtable(_frame(-1), name="tb")
            ),
            id="distinct-names",
        ),
    ),
)
def test_snapshot_key_matches_golden_from_main(snapshot, make_expr):
    # golden files were written by this test on main before the check existed
    key = ParquetSnapshotCache.from_kwargs().calc_key(make_expr())

    snapshot.assert_match(key, "snapshot_key.txt")
