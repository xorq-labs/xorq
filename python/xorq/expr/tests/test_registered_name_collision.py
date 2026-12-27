"""Two registered leaves (deferred reads, memtables) of one expression that share
a table name but not content must raise, never return one leaf's rows for the
other's. The same leaf used twice, equal-content leaves and distinct names run.
"""

from __future__ import annotations

import functools
import hashlib
import http.server
import re
import threading
from pathlib import Path

import pandas as pd
import pytest

import xorq.api as xo
import xorq.common.utils.dasher as dasher
import xorq.expr.api as expr_api
import xorq.expr.datatypes as dt
from xorq.caching import ParquetCache, ParquetSnapshotCache
from xorq.common.exceptions import RegisteredNameCollisionError
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.common.utils.redact_utils import redact_location
from xorq.writes import ParquetWriteThrough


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


# --- the check runs on the expression as written ---


@pytest.mark.parametrize(
    "pinned", (pytest.param(False, id="live"), pytest.param(True, id="pinned"))
)
@pytest.mark.parametrize("cache_type", (ParquetCache, ParquetSnapshotCache))
def test_one_expr_cached_in_two_locations_runs(parquet_dir, cache_type, pinned):
    # a cache's own read is named for its key, so both locations read under one
    # name, live or pinned; they are not user leaves and must not be taken for
    # a collision
    con = xo.connect()
    base = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="base")
    a, b = (
        base.cache(
            cache_type.from_kwargs(source=con, relative_path=str(parquet_dir / sub))
        )
        for sub in ("k1", "k2")
    )
    if pinned:
        a.execute()
        b.execute()
        a, b = a.ls.pin(), b.ls.pin()

    assert _rows(_join(a, b)) == [(1, 100, 100)]


def test_collision_beside_an_inner_cache_raises_and_writes_nothing(parquet_dir):
    con = xo.connect()
    a = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="t")
    b = deferred_read_parquet(str(parquet_dir / "b.parquet"), con, table_name="t")
    cache_dir = parquet_dir / "inner"
    side = xo.memtable(pd.DataFrame({"id": [1], "z": [7]}), name="side").cache(
        ParquetCache.from_kwargs(source=con, relative_path=str(cache_dir))
    )

    with pytest.raises(RegisteredNameCollisionError):
        _join(a, b).join(side, "id").execute()

    assert not tuple(cache_dir.rglob("*.parquet"))


def test_collision_in_a_cached_payload_raises_on_a_cache_hit(parquet_dir, monkeypatch):
    # payloads are checked up front, not when they execute: a cache written
    # before this check existed holds wrong rows, and a hit must not serve them
    con = xo.connect()
    a = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="t")
    b = deferred_read_parquet(str(parquet_dir / "b.parquet"), con, table_name="t")
    cached = _join(a, b).cache(
        ParquetCache.from_kwargs(source=con, relative_path=str(parquet_dir / "c"))
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            expr_api, "_raise_on_registered_name_collision", lambda units: None
        )
        cached.execute()

    with pytest.raises(RegisteredNameCollisionError):
        cached.execute()


def test_collision_in_a_tee_parent_raises_and_writes_nothing(parquet_dir):
    # a tee parent is checked before any pass runs, so a sibling inner cache is
    # not written for a run that refuses
    con = xo.connect()
    a = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="t")
    b = deferred_read_parquet(str(parquet_dir / "b.parquet"), con, table_name="t")
    teed = _join(a, b).tee(ParquetWriteThrough(path=parquet_dir / "teed.parquet"))
    cache_dir = parquet_dir / "inner"
    side = xo.memtable(pd.DataFrame({"id": [1], "z": [7]}), name="side").cache(
        ParquetCache.from_kwargs(source=con, relative_path=str(cache_dir))
    )

    with pytest.raises(RegisteredNameCollisionError):
        teed.join(side, "id").execute()

    assert not tuple(cache_dir.rglob("*.parquet"))


def test_collision_under_plain_tags_raises(parquet_dir):
    # a pin (CacheTag) stops the leaf search, a plain tag does not: its leaves execute
    con = xo.connect()
    a = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="t")
    b = deferred_read_parquet(str(parquet_dir / "b.parquet"), con, table_name="t")

    with pytest.raises(RegisteredNameCollisionError):
        _join(a.tag("x"), b.tag("y")).execute()


def _fit_sum(frame: pd.DataFrame) -> float:
    return float(frame["v"].sum())


def _add_sum(value: float, frame: pd.DataFrame, **kwargs) -> pd.Series:
    return (frame["v"] + value).astype(float)


def _predict_with_trained_sum(train, test):
    # an expr UDF: the backend executes its computed_kwargs_expr (fit on
    # ``train``) nested, while it compiles the outer query over ``test``
    fitted = (
        xo.udf.agg.pandas_df(
            fn=_fit_sum, schema=train.schema(), return_type=dt.float64, name="fit_sum"
        )
        .on_expr(train)
        .name("fit_sum")
        .as_table()
    )
    predict = xo.udf.make_pandas_expr_udf(
        computed_kwargs_expr=fitted,
        fn=_add_sum,
        schema=test.schema(),
        name="add_sum",
        return_type=dt.float64,
        post_process_fn=lambda value: value,
    )
    return test.mutate(out=predict.on_expr(test))


@pytest.fixture
def train_test_dir(tmp_path: Path) -> Path:
    for name, values in (("train", [10.0, 20.0]), ("test", [1.0, 2.0])):
        pd.DataFrame({"v": values}).to_parquet(tmp_path / f"{name}.parquet")
    return tmp_path


# the test rows plus the training sum, 30
TRAINED = [[1.0, 31.0], [2.0, 32.0]]


def test_udf_training_read_sharing_the_test_read_name_raises(train_test_dir):
    # the nested training read used to replace the test read: the training
    # rows came back as the test rows
    con = xo.connect()
    train = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), con, table_name="t"
    )
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="t"
    )

    with pytest.raises(RegisteredNameCollisionError, match="'t'"):
        _predict_with_trained_sum(train, test).execute()


def test_nested_udf_training_read_sharing_the_test_read_name_raises(train_test_dir):
    # the training expression is itself a prediction whose own training read
    # is named like the outer test read; its executions nest two deep
    con = xo.connect()
    train = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), con, table_name="t"
    )
    middle = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), con, table_name="m"
    )
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="t"
    )
    inner = _predict_with_trained_sum(train, middle)

    with pytest.raises(RegisteredNameCollisionError, match="'t'"):
        _predict_with_trained_sum(inner, test).execute()


def test_udf_training_memtable_sharing_the_test_memtable_name_raises():
    train = xo.memtable(pd.DataFrame({"v": [10.0, 20.0]}), name="t")
    test = xo.memtable(pd.DataFrame({"v": [1.0, 2.0]}), name="t")

    with pytest.raises(RegisteredNameCollisionError, match="memtable"):
        _predict_with_trained_sum(train, test).execute()


def test_udf_training_read_on_another_backend_runs(train_test_dir):
    # each connection holds its own "t": the training read is registered in
    # a session the test read is not in
    train = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), xo.connect(), table_name="t"
    )
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), xo.connect(), table_name="t"
    )

    result = _predict_with_trained_sum(train, test).execute()

    assert result.values.tolist() == TRAINED


def test_udf_trained_on_the_test_read_itself_runs(train_test_dir):
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), xo.connect(), table_name="t"
    )

    result = _predict_with_trained_sum(test, test).execute()

    assert result.values.tolist() == [[1.0, 4.0], [2.0, 5.0]]


def test_udf_training_memtable_beside_a_default_backend_read_raises(train_test_dir):
    # a con=None read is bound to the default backend, where a memtable-only
    # training expression also executes
    train = xo.memtable(pd.DataFrame({"v": [10.0, 20.0]}), name="t")
    test = deferred_read_parquet(str(train_test_dir / "test.parquet"), table_name="t")

    with pytest.raises(RegisteredNameCollisionError, match="'t'"):
        _predict_with_trained_sum(train, test).execute()


def test_udf_training_read_behind_a_cache_raises(train_test_dir):
    # the cached training expression's parent executes nested at compile
    # time, after the test read registered, and used to replace it
    con = xo.connect()
    train = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), con, table_name="t"
    ).cache(
        ParquetCache.from_kwargs(source=con, relative_path=str(train_test_dir / "c"))
    )
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="t"
    )

    with pytest.raises(RegisteredNameCollisionError, match="'t'"):
        _predict_with_trained_sum(train, test).execute()


def test_udf_training_read_behind_into_backend_raises(train_test_dir):
    con = xo.connect()
    train = (
        deferred_read_parquet(
            str(train_test_dir / "train.parquet"), con, table_name="t"
        )
        .into_backend(xo.connect())
        .into_backend(con)
    )
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="t"
    )

    with pytest.raises(RegisteredNameCollisionError, match="'t'"):
        _predict_with_trained_sum(train, test).execute()


def test_udf_training_memtable_beside_a_cached_unit_on_another_backend_runs(
    train_test_dir,
):
    # the outer unit's only bound table is a cache on its own connection, so
    # its memtable registers there; the memtable-only training expression runs
    # on the default backend
    con = xo.connect()
    base = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="base"
    ).cache(
        ParquetCache.from_kwargs(source=con, relative_path=str(train_test_dir / "c"))
    )
    test = base.join(
        xo.memtable(pd.DataFrame({"v": [1.0, 2.0], "w": [0, 0]}), name="t"), "v"
    ).select("v")
    train = xo.memtable(pd.DataFrame({"v": [10.0, 20.0]}), name="t")

    result = _predict_with_trained_sum(train, test).execute()

    assert sorted(result.values.tolist()) == TRAINED


def test_udfs_trained_on_equal_separately_built_scalars_run(train_test_dir):
    # equal scalars hash alike, and comparing them as expressions raised "The
    # truth value of an Ibis expression is not defined" before the query ran
    con = xo.connect()
    train = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), con, table_name="train"
    )
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="test"
    )
    # one fit for both: each pandas_df call makes a new class, so trainings from
    # two calls are unequal and would not reach the comparison
    fit = xo.udf.agg.pandas_df(
        fn=_fit_sum, schema=train.schema(), return_type=dt.float64, name="fit_sum"
    )

    def predict(name):
        return xo.udf.make_pandas_expr_udf(
            computed_kwargs_expr=fit.on_expr(train),
            fn=_add_sum,
            schema=test.schema(),
            name=name,
            return_type=dt.float64,
            post_process_fn=lambda value: value,
        ).on_expr(test)

    result = test.mutate(first=predict("first"), second=predict("second")).execute()

    assert sorted(result.values.tolist()) == [[1.0, 31.0, 31.0], [2.0, 32.0, 32.0]]


def test_equal_training_scalars_are_deduplicated_by_operation():
    # Distinct wrappers for the same scalar compare with a deferred predicate.
    train = xo.table({"v": "float64"}, name="train")
    test = xo.table({"v": "float64"}, name="test")
    fitted = train.v.sum()

    def predict(training, name):
        return xo.udf.make_pandas_expr_udf(
            computed_kwargs_expr=training,
            fn=_add_sum,
            schema=test.schema(),
            name=name,
            return_type=dt.float64,
        ).on_expr(test)

    expr = test.mutate(
        first=predict(fitted, "first_sum"),
        second=predict(fitted.op().to_expr(), "second_sum"),
    )
    (nested,) = expr_api._nested_units(expr, {})
    assert nested.equals(fitted)


def test_equal_scalar_execution_units_do_not_compare_expressions():
    scalar = xo.table({"v": "float64"}, name="train").v.sum()
    expr_api._raise_on_registered_name_collision((scalar, scalar.op().to_expr()))


def test_shared_training_expressions_are_searched_once(train_test_dir, monkeypatch):
    # each level trains and predicts on the level below: without the memo each
    # training expression is walked once per UDF holding it, doubling per level
    con = xo.connect()
    expr = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="t"
    )
    for _ in range(10):
        expr = _predict_with_trained_sum(expr, expr).select("v")
    calls = []
    nested_units = expr_api._nested_units
    monkeypatch.setattr(
        expr_api,
        "_nested_units",
        lambda unit, memo: calls.append(unit) or nested_units(unit, memo),
    )

    expr_api._raise_on_registered_name_collision(expr_api._execution_units(expr))

    # 56 calls with the memo (hits included), 1024 without it
    assert len(calls) <= 100


def test_udf_training_read_reached_through_another_backend_raises(train_test_dir):
    # the middle training expression runs on another connection, but its own
    # training read runs nested on the outer connection, during the outer
    # query's compile
    con, other = xo.connect(), xo.connect()
    train = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), con, table_name="t"
    )
    middle = _predict_with_trained_sum(
        train,
        deferred_read_parquet(
            str(train_test_dir / "train.parquet"), other, table_name="m"
        ),
    )
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="t"
    )

    with pytest.raises(RegisteredNameCollisionError, match="'t'"):
        _predict_with_trained_sum(middle, test).execute()


def test_training_expression_whose_own_payload_shares_its_name_runs(train_test_dir):
    # the cached payload runs to completion in the training expression's own
    # cache pass before the training read named like it registers, and the
    # outer read is named otherwise: nothing is read in place of anything
    con = xo.connect()
    pd.DataFrame({"v": [100.0, 200.0]}).to_parquet(train_test_dir / "other.parquet")
    train = (
        deferred_read_parquet(
            str(train_test_dir / "train.parquet"), con, table_name="t"
        )
        .cache(
            ParquetCache.from_kwargs(
                source=con, relative_path=str(train_test_dir / "c")
            )
        )
        .union(
            deferred_read_parquet(
                str(train_test_dir / "other.parquet"), con, table_name="t"
            )
        )
    )
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="u"
    )

    result = _predict_with_trained_sum(train, test).execute()

    assert result.values.tolist() == [[1.0, 331.0], [2.0, 332.0]]


def test_udf_training_read_moved_onto_the_outer_backend_runs(train_test_dir):
    # the training read registers on its own connection; only the moved copy
    # lands on the outer one, under a generated name
    con = xo.connect()
    train = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), xo.connect(), table_name="t"
    ).into_backend(con)
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="t"
    )

    result = _predict_with_trained_sum(train, test).execute()

    assert result.values.tolist() == TRAINED


def test_udf_training_read_moved_off_the_outer_backend_raises(train_test_dir):
    # the training read registers on the outer connection before it is moved
    con = xo.connect()
    train = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), con, table_name="t"
    ).into_backend(xo.connect())
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="t"
    )

    with pytest.raises(RegisteredNameCollisionError, match="'t'"):
        _predict_with_trained_sum(train, test).execute()


def test_udf_training_read_behind_a_tee_raises(train_test_dir):
    # the training expression's tee opens its parent's stream while the outer
    # query compiles, after the test read registered
    con = xo.connect()
    train = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), con, table_name="t"
    ).tee(ParquetWriteThrough(path=train_test_dir / "teed.parquet"))
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="t"
    )

    with pytest.raises(RegisteredNameCollisionError, match="'t'"):
        _predict_with_trained_sum(train, test).execute()


def test_training_collision_on_another_backend_raises_and_writes_nothing(
    train_test_dir,
):
    # the training expression's own collision is refused up front, before the
    # outer run's inner cache is written, not when the training executes
    con, other = xo.connect(), xo.connect()
    pd.DataFrame({"v": [100.0, 200.0]}).to_parquet(train_test_dir / "other.parquet")
    train = deferred_read_parquet(
        str(train_test_dir / "train.parquet"), other, table_name="t"
    ).union(
        deferred_read_parquet(
            str(train_test_dir / "other.parquet"), other, table_name="t"
        )
    )
    cache_dir = train_test_dir / "inner"
    test = deferred_read_parquet(
        str(train_test_dir / "test.parquet"), con, table_name="u"
    ).cache(ParquetCache.from_kwargs(source=con, relative_path=str(cache_dir)))

    with pytest.raises(RegisteredNameCollisionError, match="'t'"):
        _predict_with_trained_sum(train, test).execute()

    assert not tuple(cache_dir.rglob("*.parquet"))


def test_each_leaf_is_tokenized_once_per_check(monkeypatch):
    # the outer memtable sits in one group with each training memtable: equal
    # content, so nothing refuses, and each of the three is hashed once
    outer, first, second = (
        xo.memtable(pd.DataFrame({"v": [1.0, 2.0]}), name="t") for _ in range(3)
    )
    expr = _predict_with_trained_sum(first, outer).union(
        _predict_with_trained_sum(second, outer)
    )
    tokenized = []
    tokenize = dasher.tokenize
    monkeypatch.setattr(
        dasher, "tokenize", lambda expr: tokenized.append(expr) or tokenize(expr)
    )

    expr_api._raise_on_registered_name_collision(expr_api._execution_units(expr))

    assert len(tokenized) == 3


def test_same_name_under_a_tee_and_outside_runs(parquet_dir):
    # a tee's parent streams from a boundary of its own, so its leaves do not
    # meet the outer ones (xorq-datafusion only: duckdb cannot tee re-entrantly)
    con = xo.connect()
    a = deferred_read_parquet(str(parquet_dir / "a.parquet"), con, table_name="t")
    b = deferred_read_parquet(str(parquet_dir / "b.parquet"), con, table_name="t")
    teed = a.tee(ParquetWriteThrough(path=parquet_dir / "teed.parquet"))

    assert _rows(_join(teed, b)) == EXPECTED


# --- the message ---


def _marker(value):
    return f"<redacted:{hashlib.sha256(value.encode()).hexdigest()[:8]}>"


@pytest.mark.parametrize(
    ("location", "shown"),
    (
        pytest.param(
            "https://bucket.s3.amazonaws.com/a.parquet?X-Amz-Signature=SECRET",
            "https://bucket.s3.amazonaws.com/a.parquet"
            f"?{_marker('X-Amz-Signature=SECRET')}",
            id="presigned-query",
        ),
        pytest.param(
            "https://user:SECRET@host:8443/a.parquet#SECRET",
            f"https://{_marker('user:SECRET')}@host:8443/a.parquet#{_marker('SECRET')}",
            id="userinfo-and-fragment",
        ),
        pytest.param("s3://bucket/key.parquet", "s3://bucket/key.parquet", id="s3"),
        # outside http(s), ? and # are object-key characters: kept, so two keys
        # never print alike
        pytest.param(
            "s3://bucket/a#1.parquet", "s3://bucket/a#1.parquet", id="s3-hash"
        ),
        pytest.param(
            "gs://bucket/a?b.parquet", "gs://bucket/a?b.parquet", id="gs-query"
        ),
        pytest.param(
            "s3://KEY:SECRET@bucket/a.parquet",
            f"s3://{_marker('KEY:SECRET')}@bucket/a.parquet",
            id="s3-userinfo",
        ),
        pytest.param("/data/a.parquet", "/data/a.parquet", id="local"),
        pytest.param(r"C:\data\a.parquet", r"C:\data\a.parquet", id="windows"),
    ),
)
def test_redact_location(location, shown):
    assert redact_location(location) == shown


def test_collision_message_redacts_a_credential_query_outside_http(parquet_dir):
    # local file names may hold ? and =; #2803's rule printed them verbatim
    con = xo.connect()
    paths = tuple(
        parquet_dir / f"{name}.parquet?sv=1&sig=SECRET" for name in ("a", "b")
    )
    for name, path in zip(("a", "b"), paths):
        path.write_bytes((parquet_dir / f"{name}.parquet").read_bytes())
    schema = xo.schema({"id": "int64", "v": "int64"})
    a, b = (
        deferred_read_parquet(str(path), con, table_name="t", schema=schema)
        for path in paths
    )

    with pytest.raises(RegisteredNameCollisionError) as excinfo:
        _join(a, b).execute()

    message = str(excinfo.value)
    assert f"a.parquet?sv={_marker('1')}&sig={_marker('SECRET')}" in message
    assert f"b.parquet?sv={_marker('1')}&sig={_marker('SECRET')}" in message
    assert "SECRET" not in message


def test_tokenizing_a_missing_source_redacts_its_location():
    con = xo.connect()
    schema = xo.schema({"id": "int64", "v": "int64"})
    a, b = (
        deferred_read_parquet(
            f"az://container/{name}.parquet?sv=1&sig=SECRET",
            con,
            table_name="t",
            schema=schema,
        )
        for name in ("a", "b")
    )

    with pytest.raises(FileNotFoundError) as excinfo:
        _join(a, b).execute()

    assert f"sig={_marker('SECRET')}" in str(excinfo.value)
    assert "SECRET" not in str(excinfo.value)


@pytest.fixture
def http_root(parquet_dir):
    handler = functools.partial(_QuietHandler, directory=str(parquet_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"127.0.0.1:{server.server_address[1]}"
    server.shutdown()


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def test_collision_message_drops_url_query_and_fragment(http_root):
    con = xo.connect()
    schema = xo.schema({"id": "int64", "v": "int64"})
    a, b = (
        deferred_read_parquet(
            # userinfo is covered by test_redact_location: urllib's HEAD, which
            # tokenizing an http read issues, cannot send it
            f"http://{http_root}/{name}.parquet?X-Amz-Signature=SIGNATURE#FRAGMENT",
            con,
            table_name="t",
            schema=schema,
        )
        for name in ("a", "b")
    )

    with pytest.raises(RegisteredNameCollisionError) as excinfo:
        _join(a, b).execute()

    message = str(excinfo.value)
    assert f"http://{http_root}/a.parquet" in message
    assert f"http://{http_root}/b.parquet" in message
    assert not {"SIGNATURE", "FRAGMENT"} & set(re.findall(r"\w+", message))


def test_collision_message_names_differing_read_kwargs(parquet_dir):
    con = _connect_duckdb()
    path = str(parquet_dir / "a.parquet")
    a = deferred_read_parquet(path, con, table_name="t")
    b = deferred_read_parquet(path, con, table_name="t", hive_partitioning=True)

    with pytest.raises(RegisteredNameCollisionError) as excinfo:
        _join(a, b).execute()

    message = str(excinfo.value)
    assert "hive_partitioning=<unset>" in message
    assert "hive_partitioning=True" in message


def test_collision_message_shows_differing_schemas(parquet_dir):
    con = xo.connect()
    path = str(parquet_dir / "a.parquet")
    a, b = (
        deferred_read_parquet(
            path, con, table_name="t", schema=xo.schema({"id": "int64", "v": v})
        )
        for v in ("int64", "float64")
    )

    with pytest.raises(RegisteredNameCollisionError) as excinfo:
        _join(a, b).execute()

    message = str(excinfo.value)
    assert "schema={id: int64, v: int64}" in message
    assert "schema={id: int64, v: float64}" in message
