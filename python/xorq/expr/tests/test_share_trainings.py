"""Expression UDFs that share a training expression run it once per execution,
and train again on the next one."""

from __future__ import annotations

import threading

import pandas as pd
import pytest

import xorq.api as xo
import xorq.expr.datatypes as dt
from xorq.expr import udf as expr_udf


def _identity(value):
    return value


def _add(value: float, frame: pd.DataFrame, **kwargs) -> pd.Series:
    return (frame["v"] + value).astype(float)


def _training(table, calls):
    """The sum of ``table.v``; each run appends its result to ``calls``."""

    def fit(frame):
        calls.append(float(frame["v"].sum()))
        return calls[-1]

    return (
        xo.udf.agg.pandas_df(
            fn=fit, schema=table.schema(), return_type=dt.float64, name="fit"
        )
        .on_expr(table)
        .name("fit")
        .as_table()
    )


def _predict(training, table, name="predict", post_process_fn=_identity):
    predict = xo.udf.make_pandas_expr_udf(
        computed_kwargs_expr=training,
        fn=_add,
        schema=table.select("v").schema(),
        name=name,
        return_type=dt.float64,
        post_process_fn=post_process_fn,
    )
    return table.select(v=predict.on_expr(table))


def _values(expr):
    return sorted(expr.execute()["v"].tolist())


@pytest.fixture
def con():
    return xo.connect()


@pytest.fixture
def train(con):
    return con.create_table("train", pd.DataFrame({"v": [10.0, 20.0]}))


@pytest.fixture
def test(con):
    return con.create_table("test", pd.DataFrame({"v": [1.0, 2.0]}))


def _same_unit(baseline, stressed):
    return baseline.union(stressed)


def _remote_units(baseline, stressed):
    other = xo.connect()
    return baseline.into_backend(other).union(stressed.into_backend(other))


def _cached_units(baseline, stressed):
    return baseline.cache().union(stressed.cache())


@pytest.mark.parametrize("combine", (_same_unit, _remote_units, _cached_units))
def test_two_predictions_train_once(train, test, combine):
    calls = []
    training = _training(train, calls)
    stressed = test.mutate(v=test.v + 100)

    expr = combine(_predict(training, test), _predict(training, stressed, "stressed"))

    assert _values(expr) == [31.0, 32.0, 131.0, 132.0]
    assert calls == [30.0]


def test_training_nested_in_another_training_is_shared(train, test):
    # like a scaler: the model trains on scaled rows and predicts on scaled rows
    scaler_calls, model_calls = [], []
    scaler = _training(train, scaler_calls)
    model = _training(_predict(scaler, train, "scale_train"), model_calls)

    expr = _predict(model, _predict(scaler, test, "scale_test"))

    # scaled train: 40 + 50 = 90; scaled test: 31, 32
    assert _values(expr) == [121.0, 122.0]
    assert scaler_calls == [30.0]
    assert model_calls == [90.0]


def test_each_execution_trains_again(con, train, test):
    calls = []
    expr = _predict(_training(train, calls), test)

    assert _values(expr) == [31.0, 32.0]
    con.create_table("train", pd.DataFrame({"v": [1.0, 1.0]}), overwrite=True)
    assert _values(expr) == [3.0, 4.0]
    assert calls == [30.0, 2.0]


def test_different_trainings_run_separately(train, test):
    calls = []
    small = _training(train.filter(train.v < 15), calls)
    full = _training(train, calls)

    expr = _predict(small, test, "small").union(_predict(full, test, "full"))

    assert _values(expr) == [11.0, 12.0, 31.0, 32.0]
    assert sorted(calls) == [10.0, 30.0]


def _union(small, full):
    return small.union(full)


def _join(small, full):
    return small.mutate(i=xo.row_number()).join(
        full.mutate(i=xo.row_number()).rename(w="v"), "i"
    )


@pytest.mark.parametrize(
    "combine", (pytest.param(_union, id="union"), pytest.param(_join, id="join"))
)
def test_one_named_udf_over_two_trainings_scores_each_with_its_own(
    train, test, combine
):
    # one model step composed onto two sources: one UDF name, two trainings
    small = _predict(_training(train.filter(train.v < 15), []), test)
    full = _predict(_training(train, []), test)

    expr = combine(small, full)

    assert sorted(expr.execute().drop(columns="i", errors="ignore").stack()) == [
        11.0,
        12.0,
        31.0,
        32.0,
    ]


def test_two_stacked_named_udfs_over_two_trainings(train, test):
    # two model steps composed onto two sources: each level clashes
    def stacked(training):
        return _predict(training, _predict(training, test, "first"), "second")

    small = stacked(_training(train.filter(train.v < 15), []))
    full = stacked(_training(train, []))

    assert _values(small.union(full)) == [21.0, 22.0, 61.0, 62.0]


def test_one_named_udf_over_two_trainings_registered_on_another_connection(train, test):
    # registering a DataFusion expression compiles it on its own connection
    small = _predict(_training(train.filter(train.v < 15), []), test)
    full = _predict(_training(train, []), test)

    registered = xo.connect().register(small.union(full), table_name="both")

    assert _values(registered) == [11.0, 12.0, 31.0, 32.0]


def test_one_named_udf_over_three_trainings(train, test):
    def predict(table):
        return _predict(_training(table, []), test)

    expr = (
        predict(train.filter(train.v < 15))
        .union(predict(train.filter(train.v > 15)))
        .union(predict(train))
    )

    assert _values(expr) == [11.0, 12.0, 21.0, 22.0, 31.0, 32.0]


def test_each_of_two_trainings_used_twice(train, test):
    stressed = test.mutate(v=test.v + 100)
    small = _training(train.filter(train.v < 15), [])
    full = _training(train, [])

    expr = (
        _predict(small, test)
        .union(_predict(small, stressed))
        .union(_predict(full, test))
        .union(_predict(full, stressed))
    )

    assert _values(expr) == [11.0, 12.0, 31.0, 32.0, 111.0, 112.0, 131.0, 132.0]


def test_a_renamed_udf_keeps_clear_of_a_udf_already_named_like_it(train, test):
    small = _predict(_training(train.filter(train.v < 15), []), test)
    full = _predict(_training(train, []), test)
    named_like_a_rename = _predict(
        _training(train.filter(train.v > 15), []), test, "predict_0"
    )

    expr = small.union(full).union(named_like_a_rename)

    assert _values(expr) == [11.0, 12.0, 21.0, 22.0, 31.0, 32.0]


def test_a_training_run_while_registering_keeps_the_outer_names(con, train, test):
    # the model's training holds the same clash as the query, and runs while
    # the query's UDFs are registered
    zero = con.create_table("zero", pd.DataFrame({"v": [0.0]}))
    small = _training(train.filter(train.v < 15), [])
    full = _training(train, [])

    def scale(training, table):
        return _predict(training, table, "scale")

    model = _training(scale(small, train).union(scale(full, train)), [])

    expr = (
        _predict(model, zero, "model")
        .union(scale(small, test))
        .union(scale(full, test))
    )

    # scaled train: 20 + 30 + 40 + 50 = 140
    assert _values(expr) == [11.0, 12.0, 31.0, 32.0, 140.0]


def test_create_table_from_one_named_udf_over_two_trainings(con, train, test):
    small = _predict(_training(train.filter(train.v < 15), []), test)
    full = _predict(_training(train, []), test)

    table = con.create_table("scored", small.union(full))

    assert _values(table) == [11.0, 12.0, 31.0, 32.0]


def test_a_renamed_udf_leaves_the_result_name(train, test):
    def predict(training):
        return xo.udf.make_pandas_expr_udf(
            computed_kwargs_expr=training,
            fn=_add,
            schema=test.select("v").schema(),
            name="predict",
            return_type=dt.float64,
            post_process_fn=_identity,
        ).on_expr(test)

    expr = predict(_training(train.filter(train.v < 15), [])) + predict(
        _training(train, [])
    )

    assert expr.execute().name == expr.get_name()
    assert expr_udf.distinct_training_names(expr).get_name() == expr.get_name()


def _rows_by_source(reader):
    frame = reader.read_all().to_pandas()
    return {
        source: sorted(group["v"].tolist()) for source, group in frame.groupby("src")
    }


def test_readers_planned_apart_keep_their_own_trainings(train, test):
    # names are numbered per query, so the second query below registers
    # predict_0 for the training the first query planned under predict_1
    def labelled(training, source):
        return _predict(training, test).mutate(src=xo.literal(source))

    small = labelled(_training(train.filter(train.v < 15), []), "small")
    full = labelled(_training(train, []), "full")

    first = small.union(full).to_pyarrow_batches()
    second = full.union(small).to_pyarrow_batches()

    expected = {"full": [31.0, 32.0], "small": [11.0, 12.0]}
    assert _rows_by_source(first) == expected
    assert _rows_by_source(second) == expected


def _plus_thousand(frame: pd.DataFrame) -> pd.Series:
    return (frame["v"] + 1000).astype(float)


def _total(frame: pd.DataFrame) -> float:
    return float(frame["v"].sum())


def test_a_renamed_udf_keeps_clear_of_a_plain_udf_named_like_it(train, test):
    small = _predict(_training(train.filter(train.v < 15), []), test)
    full = _predict(_training(train, []), test)
    plain = xo.udf.make_pandas_udf(
        _plus_thousand,
        schema=test.select("v").schema(),
        return_type=dt.float64,
        name="predict_0",
    )

    expr = small.union(full).union(test.select(v=plain.on_expr(test)))

    assert _values(expr) == [11.0, 12.0, 31.0, 32.0, 1001.0, 1002.0]


def test_a_renamed_udf_keeps_clear_of_an_aggregate_named_like_it(train, test):
    small = _predict(_training(train.filter(train.v < 15), []), test)
    full = _predict(_training(train, []), test)
    total = xo.udf.agg.pandas_df(
        fn=_total, schema=test.schema(), return_type=dt.float64, name="predict_0"
    )

    expr = small.union(full).union(test.aggregate(v=total.on_expr(test)))

    assert _values(expr) == [3.0, 11.0, 12.0, 31.0, 32.0]


def test_insert_from_one_named_udf_over_two_trainings(con, train, test):
    # "predict" is a SQL keyword on the insert path
    small = _predict(_training(train.filter(train.v < 15), []), test, "scorer")
    full = _predict(_training(train, []), test, "scorer")
    con.create_table("scored", schema=small.schema())

    con.insert("scored", small.union(full))

    assert _values(con.table("scored")) == [11.0, 12.0, 31.0, 32.0]


def test_registering_a_clashing_expression_unrenamed_is_refused(con, train, test):
    calls = []
    small = _predict(_training(train.filter(train.v < 15), calls), test)
    full = _predict(_training(train, calls), test)

    with pytest.raises(ValueError, match="predict"):
        con._register_udfs(small.union(full))  # xorq-style: disable=protected-access
    # refused before compiling: no training ran
    assert calls == []


def test_udf_names_without_a_clash_are_left_alone(train, test):
    training = _training(train, [])
    expr = _predict(training, test).union(_predict(training, test))

    assert expr_udf.distinct_training_names(expr) is expr


def test_each_udf_post_processes_the_shared_value(train, test):
    calls = []
    training = _training(train, calls)

    expr = _predict(training, test, "plain").union(
        _predict(training, test, "negated", post_process_fn=lambda value: -value)
    )

    assert _values(expr) == [-29.0, -28.0, 31.0, 32.0]
    assert calls == [30.0]


def test_equal_trainings_built_separately_train_once(train, test):
    # equal but distinct operations: the memo compares structure, not identity
    calls = []

    def fit(frame):
        calls.append(float(frame["v"].sum()))
        return calls[-1]

    udaf = xo.udf.agg.pandas_df(
        fn=fit, schema=train.schema(), return_type=dt.float64, name="fit"
    )
    first, second = (udaf.on_expr(train).name("fit").as_table() for _ in range(2))
    assert first.op() is not second.op()

    expr = _predict(first, test, "first").union(_predict(second, test, "second"))

    assert _values(expr) == [31.0, 31.0, 32.0, 32.0]
    assert calls == [30.0]


def test_equal_scalar_trainings_in_one_mutate_train_once(train, test):
    # equal scalar trainings built separately, side by side in one query: the
    # memo keys them by operation, so the two share one fit
    calls = []

    def fit(frame):
        calls.append(float(frame["v"].sum()))
        return calls[-1]

    udaf = xo.udf.agg.pandas_df(
        fn=fit, schema=train.schema(), return_type=dt.float64, name="fit"
    )

    def predict(name):
        return xo.udf.make_pandas_expr_udf(
            computed_kwargs_expr=udaf.on_expr(train),
            fn=_add,
            schema=test.schema(),
            name=name,
            return_type=dt.float64,
            post_process_fn=_identity,
        ).on_expr(test)

    first, second = predict("first"), predict("second")
    assert first.op().computed_kwargs_expr is not second.op().computed_kwargs_expr

    result = test.mutate(first=first, second=second).execute()

    assert sorted(result.values.tolist()) == [[1.0, 31.0, 31.0], [2.0, 32.0, 32.0]]
    assert calls == [30.0]


def test_direct_backend_execution_trains_once(con, train, test):
    # con.execute does not pass through expr.api.to_pyarrow_batches
    calls = []
    training = _training(train, calls)
    expr = _predict(training, test, "first").union(_predict(training, test, "second"))

    result = con.execute(expr)

    assert sorted(result["v"].tolist()) == [31.0, 31.0, 32.0, 32.0]
    assert calls == [30.0]


def test_post_process_changing_the_value_in_place_affects_one_udf(train, test):
    training = (
        xo.udf.agg.pandas_df(
            fn=lambda frame: sorted(frame["v"], reverse=True),
            schema=train.schema(),
            return_type=dt.Array(dt.float64),
            name="collect",
        )
        .on_expr(train)
        .name("collect")
        .as_table()
    )

    def add_first(value, frame, **kwargs):
        return (frame["v"] + value[0]).astype(float)

    def sort_in_place(value):
        value.sort()
        return value

    def predict(name, post_process_fn):
        return test.select(
            v=xo.udf.make_pandas_expr_udf(
                computed_kwargs_expr=training,
                fn=add_first,
                schema=test.schema(),
                name=name,
                return_type=dt.float64,
                post_process_fn=post_process_fn,
            ).on_expr(test)
        )

    expr = predict("descending", _identity).union(predict("ascending", sort_in_place))

    assert _values(expr) == [11.0, 12.0, 21.0, 22.0]


def test_post_process_changing_a_nested_value_in_place_affects_one_udf(train, test):
    # the copy is deep: an inner list a post_process_fn sorts stays the others'
    training = (
        xo.udf.agg.pandas_df(
            fn=lambda frame: [sorted(frame["v"], reverse=True)],
            schema=train.schema(),
            return_type=dt.Array(dt.Array(dt.float64)),
            name="collect_nested",
        )
        .on_expr(train)
        .name("collect_nested")
        .as_table()
    )

    def add_first(value, frame, **kwargs):
        return (frame["v"] + value[0][0]).astype(float)

    def sort_inner_in_place(value):
        value[0].sort()
        return value

    def predict(name, post_process_fn):
        return test.select(
            v=xo.udf.make_pandas_expr_udf(
                computed_kwargs_expr=training,
                fn=add_first,
                schema=test.schema(),
                name=name,
                return_type=dt.float64,
                post_process_fn=post_process_fn,
            ).on_expr(test)
        )

    expr = predict("descending", _identity).union(
        predict("ascending", sort_inner_in_place)
    )

    assert _values(expr) == [11.0, 12.0, 21.0, 22.0]


def test_another_thread_executes_separately(train, test):
    # the memo is per context: a thread does not join a scope another holds
    calls, results = [], []
    expr = _predict(_training(train, calls), test)

    with expr_udf.share_trainings():
        assert _values(expr) == [31.0, 32.0]
        thread = threading.Thread(target=lambda: results.append(_values(expr)))
        thread.start()
        thread.join()

    assert results == [[31.0, 32.0]]
    assert calls == [30.0, 30.0]


@pytest.mark.parametrize("column", ("compute_arg", "_execute_training"))
def test_feature_column_named_like_a_helper(con, train, column):
    table = con.create_table("features", pd.DataFrame({column: [1.0, 2.0]}))
    predict = xo.udf.make_pandas_expr_udf(
        computed_kwargs_expr=_training(train, []),
        fn=lambda value, frame, **kwargs: frame[column] + value,
        schema=table.schema(),
        name="predict",
        return_type=dt.float64,
        post_process_fn=_identity,
    )

    assert _values(table.select(v=predict.on_expr(table))) == [31.0, 32.0]


def test_streaming_reader_leaves_no_training_behind(train, test):
    # the reader outlives the call that trained; an execution started while it
    # is open is a separate one
    calls = []
    expr = _predict(_training(train, calls), test)

    reader = expr.to_pyarrow_batches()
    assert expr_udf._training_memo.get() is None
    assert _values(expr) == [31.0, 32.0]
    reader.read_all()
    assert calls == [30.0, 30.0]


def test_failed_execution_leaves_no_training_behind(train, test):
    two_columns = train.agg(a=train.v.sum(), b=train.v.max())

    with pytest.raises(ValueError, match="Expected scalar"):
        _predict(two_columns, test).execute()
    assert expr_udf._training_memo.get() is None
