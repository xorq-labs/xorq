from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pytest import param

import xorq.api as xo
import xorq.common.exceptions as com
import xorq.expr.datatypes as dt
import xorq.vendor.ibis.expr.operations as ops
import xorq.vendor.ibis.expr.types as ir
from xorq.backends.xorq_datafusion import Backend
from xorq.tests.util import assert_frame_equal, reduction_tolerance
from xorq.vendor.ibis import _
from xorq.vendor.ibis import literal as L


@xo.udf.agg.builtin
def mean_udf(s: dt.double) -> dt.double:
    return s.mean()


aggregate_test_params = [
    param(lambda t: t.double_col.mean(), lambda t: t.double_col.mean(), id="mean"),
    param(lambda t: t.double_col.min(), lambda t: t.double_col.min(), id="min"),
    param(lambda t: t.double_col.max(), lambda t: t.double_col.max(), id="max"),
    param(
        lambda t: (t.double_col + 5).sum(),
        lambda t: (t.double_col + 5).sum(),
        id="complex_sum",
    ),
    param(
        lambda t: t.timestamp_col.max(),
        lambda t: t.timestamp_col.max(),
        id="timestamp_max",
    ),
]


@pytest.mark.parametrize(
    ("result_fn", "expected_fn"),
    aggregate_test_params,
)
def test_aggregate(alltypes, alltypes_df, result_fn, expected_fn):
    expr = alltypes.aggregate(tmp=result_fn)
    result = expr.execute()

    # Create a single-row single-column dataframe with the Pandas `agg` result
    # (to match the output format of Ibis `aggregate`)
    expected = pd.DataFrame({"tmp": [expected_fn(alltypes_df)]})

    assert_frame_equal(result, expected, check_dtype=False)


@pytest.mark.parametrize(
    ("result_fn", "expected_fn"),
    aggregate_test_params,
)
def test_aggregate_grouped(alltypes, alltypes_df, result_fn, expected_fn):
    grouping_key_col = "bigint_col"

    # Two (equivalent) variations:
    #  1) `group_by` then `aggregate`
    #  2) `aggregate` with `by`
    expr1 = alltypes.group_by(grouping_key_col).aggregate(tmp=result_fn)
    expr2 = alltypes.aggregate(tmp=result_fn, by=grouping_key_col)
    result1 = expr1.execute()
    result2 = expr2.execute()

    # Note: Using `reset_index` to get the grouping key as a column
    expected = (
        alltypes_df.groupby(grouping_key_col)
        .apply(expected_fn)
        .rename("tmp")
        .reset_index()
    )

    # Row ordering may differ depending on backend, so sort on the
    # grouping key
    result1 = result1.sort_values(by=grouping_key_col).reset_index(drop=True)
    result2 = result2.sort_values(by=grouping_key_col).reset_index(drop=True)
    expected = expected.sort_values(by=grouping_key_col).reset_index(drop=True)

    assert_frame_equal(result1, expected, check_dtype=False)
    assert_frame_equal(result2, expected, check_dtype=False)


@pytest.mark.parametrize(
    ("result_fn", "expected_fn"),
    [
        param(
            lambda t, where: t.bool_col.count(where=where),
            lambda t, where: len(t.bool_col[where].dropna()),
            id="count",
        ),
        param(
            lambda t, where: t.bool_col.nunique(where=where),
            lambda t, where: t.bool_col[where].dropna().nunique(),
            id="nunique",
        ),
        param(
            lambda t, where: t.bool_col.any(where=where),
            lambda t, where: t.bool_col[where].any(),
            id="any",
        ),
        param(
            lambda t, where: t.bool_col.notany(where=where),
            lambda t, where: ~t.bool_col[where].any(),
            id="notany",
        ),
        param(
            lambda t, where: -t.bool_col.any(where=where),
            lambda t, where: ~t.bool_col[where].any(),
            id="any_negate",
        ),
        param(
            lambda t, where: t.bool_col.all(where=where),
            lambda t, where: t.bool_col[where].all(),
            id="all",
        ),
        param(
            lambda t, where: t.bool_col.notall(where=where),
            lambda t, where: ~t.bool_col[where].all(),
            id="notall",
        ),
        param(
            lambda t, where: -t.bool_col.all(where=where),
            lambda t, where: ~t.bool_col[where].all(),
            id="all_negate",
        ),
        param(
            lambda t, where: t.double_col.sum(where=where),
            lambda t, where: t.double_col[where].sum(),
            id="sum",
        ),
        param(
            lambda t, where: (t.int_col > 0).sum(where=where),
            lambda t, where: (t.int_col > 0)[where].sum(),
            id="bool_sum",
        ),
        param(
            lambda t, where: t.double_col.mean(where=where),
            lambda t, where: t.double_col[where].mean(),
            id="mean",
        ),
        param(
            lambda t, where: t.double_col.min(where=where),
            lambda t, where: t.double_col[where].min(),
            id="min",
        ),
        param(
            lambda t, where: t.double_col.max(where=where),
            lambda t, where: t.double_col[where].max(),
            id="max",
        ),
        param(
            lambda t, where: t.double_col.std(how="sample", where=where),
            lambda t, where: t.double_col[where].std(ddof=1),
            id="std",
        ),
        param(
            lambda t, where: t.double_col.var(how="sample", where=where),
            lambda t, where: t.double_col[where].var(ddof=1),
            id="var",
        ),
        param(
            lambda t, where: t.double_col.std(how="pop", where=where),
            lambda t, where: t.double_col[where].std(ddof=0),
            id="std_pop",
        ),
        param(
            lambda t, where: t.double_col.var(how="pop", where=where),
            lambda t, where: t.double_col[where].var(ddof=0),
            id="var_pop",
        ),
        param(
            lambda t, where: t.string_col.nunique(where=where),
            lambda t, where: t.string_col[where].nunique(),
            id="string_nunique",
        ),
        param(
            lambda t, where: t.double_col.first(where=where),
            lambda t, where: t.double_col[where].iloc[0],
            id="first",
        ),
        param(
            lambda t, where: t.double_col.last(where=where),
            lambda t, where: t.double_col[where].iloc[-1],
            id="last",
        ),
        param(
            lambda t, where: t.bigint_col.bit_and(where=where),
            lambda t, where: np.bitwise_and.reduce(t.bigint_col[where].values),
            id="bit_and",
        ),
        param(
            lambda t, where: t.bigint_col.bit_or(where=where),
            lambda t, where: np.bitwise_or.reduce(t.bigint_col[where].values),
            id="bit_or",
        ),
        param(
            lambda t, where: t.bigint_col.bit_xor(where=where),
            lambda t, where: np.bitwise_xor.reduce(t.bigint_col[where].values),
            id="bit_xor",
        ),
        param(
            lambda t, where: t.count(where=where),
            lambda t, where: len(t[where]),
            id="count_star",
        ),
    ],
)
@pytest.mark.parametrize(
    ("ibis_cond", "pandas_cond"),
    [
        param(lambda _: None, lambda _: slice(None), id="no_cond"),
        param(
            lambda t: t.string_col.isin(["1", "7"]),
            lambda t: t.string_col.isin(["1", "7"]),
            id="is_in",
        ),
        param(
            lambda _: xo._.string_col.isin(["1", "7"]),
            lambda t: t.string_col.isin(["1", "7"]),
            id="is_in_deferred",
        ),
    ],
)
def test_reduction_ops(
    alltypes,
    alltypes_df,
    result_fn,
    expected_fn,
    ibis_cond,
    pandas_cond,
):
    expr = alltypes.agg(tmp=result_fn(alltypes, ibis_cond(alltypes))).tmp
    result = expr.execute().squeeze()
    expected = expected_fn(alltypes_df, pandas_cond(alltypes_df))

    try:
        np.testing.assert_allclose(result, expected, rtol=reduction_tolerance)
    except TypeError:  # assert_allclose only handles numerics
        # if we're not testing numerics, then the arrays should be exactly equal
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("result_fn", "expected_fn"),
    [
        param(
            lambda t, where: t.G.cov(t.RBI, where=where, how="pop"),
            lambda t, where: t.G[where].cov(t.RBI[where], ddof=0),
            id="covar_pop",
        ),
        param(
            lambda t, where: t.G.cov(t.RBI, where=where, how="sample"),
            lambda t, where: t.G[where].cov(t.RBI[where], ddof=1),
            id="covar_samp",
        ),
        param(
            lambda t, where: t.G.corr(t.RBI, where=where, how="pop"),
            lambda t, where: t.G[where].corr(t.RBI[where]),
            id="corr_pop",
        ),
        param(
            lambda t, where: t.G.corr(t.RBI, where=where, how="sample"),
            lambda t, where: t.G[where].corr(t.RBI[where]),
            id="corr_samp",
        ),
        param(
            lambda t, where: (t.G > 34.0).cov(
                t.G <= 34.0,
                where=where,
                how="pop",
            ),
            lambda t, where: (t.G[where] > 34.0).cov(t.G[where] <= 34.0, ddof=0),
            id="covar_pop_bool",
        ),
        param(
            lambda t, where: (t.G > 34.0).corr(
                t.G <= 34.0,
                where=where,
                how="pop",
            ),
            lambda t, where: (t.G[where] > 34.0).corr(t.G[where] <= 34.0),
            id="corr_pop_bool",
        ),
    ],
)
@pytest.mark.parametrize(
    ("ibis_cond", "pandas_cond"),
    [
        param(lambda _: None, lambda _: slice(None), id="no_cond"),
        param(
            lambda t: t.yearID.isin([2009, 2015]),
            lambda t: t.yearID.isin([2009, 2015]),
            id="cond",
        ),
    ],
)
def test_corr_cov(
    batting,
    batting_df,
    result_fn,
    expected_fn,
    ibis_cond,
    pandas_cond,
):
    expr = result_fn(batting, ibis_cond(batting)).name("tmp")
    result = expr.execute()

    expected = expected_fn(batting_df, pandas_cond(batting_df))

    assert pytest.approx(result) == expected


def test_approx_median(alltypes):
    expr = alltypes.double_col.approx_median()
    result = expr.execute()
    assert isinstance(result, float)


def test_median(alltypes, alltypes_df):
    expr = alltypes.double_col.median()
    result = expr.execute()
    expected = alltypes_df.double_col.median()
    assert result == expected


def test_topk_op(alltypes, alltypes_df):
    # TopK expression will order rows by "count" but each backend
    # can have different result for that.
    # Note: Maybe would be good if TopK could order by "count"
    # and the field used by TopK
    t = alltypes.order_by(alltypes.string_col)
    df = alltypes_df.sort_values("string_col")
    expr = t.string_col.topk(3)
    result = expr.execute()
    expected = df.groupby("string_col")["string_col"].count().head(3)
    assert all(result.iloc[:, 1].values == expected.values)


@pytest.mark.parametrize(
    ("result_fn", "expected_fn"),
    [
        param(
            lambda t: t.semi_join(t.string_col.topk(3), "string_col"),
            lambda t: t[
                t.string_col.isin(
                    t.groupby("string_col")["string_col"].count().head(3).index
                )
            ],
            id="string_col_filter_top3",
        )
    ],
)
def test_topk_filter_op(alltypes, alltypes_df, result_fn, expected_fn):
    # TopK expression will order rows by "count" but each backend
    # can have different result for that.
    # Note: Maybe would be good if TopK could order by "count"
    # and the field used by TopK
    t = alltypes.order_by(alltypes.string_col)
    df = alltypes_df.sort_values("string_col")
    expr = result_fn(t)
    result = expr.execute()
    expected = expected_fn(df)
    assert result.shape[0] == expected.shape[0]


def test_binds_are_cast(alltypes):
    expr = alltypes.aggregate(
        high_line_count=(
            alltypes.string_col.case().when("1-URGENT", 1).else_(0).end().sum()
        )
    )

    expr.execute()


def test_agg_sort(alltypes):
    query = alltypes.aggregate(count=alltypes.count())
    with pytest.raises(com.IntegrityError):
        query.order_by(alltypes.year)


def test_filter(alltypes, alltypes_df):
    expr = (
        alltypes[_.string_col == "1"]
        .mutate(x=L(1, "int64"))
        .group_by(_.x)
        .aggregate(sum=_.double_col.sum())
    )

    result = expr.execute().astype({"x": "int64"})
    expected = (
        alltypes_df.loc[alltypes_df.string_col == "1", :]
        .assign(x=1)
        .groupby("x")
        .double_col.sum()
        .rename("sum")
        .reset_index()
    )
    assert_frame_equal(result, expected, check_like=True)


def test_agg_name_in_output_column(alltypes):
    query = alltypes.aggregate([alltypes.int_col.min(), alltypes.int_col.max()])
    df = query.execute()
    assert "min" in df.columns[0].lower()
    assert "max" in df.columns[1].lower()


def test_grouped_case(con):
    table = xo.memtable({"key": [1, 1, 2, 2], "value": [10, 30, 20, 40]})

    case_expr = xo.cases((table.value < 25, table.value), else_=xo.null())

    expr = table.group_by("key").aggregate(mx=case_expr.max()).order_by("key")
    result = con.execute(expr)
    expected = pd.DataFrame({"key": [1, 2], "mx": [10, 20]})
    assert_frame_equal(result, expected)


def test_value_counts_on_expr(alltypes, alltypes_df):
    expr = alltypes.bigint_col.add(1).value_counts()
    columns = expr.columns
    expr = expr.order_by(columns)
    result = expr.execute().sort_values(columns).reset_index(drop=True)
    expected = alltypes_df.bigint_col.add(1).value_counts().reset_index()
    expected.columns = columns
    expected = expected.sort_values(by=columns).reset_index(drop=True)
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("result_fn", "expected_fn"),
    [
        param(
            lambda t, where: t.double_col.quantile(0.5, where=where),
            lambda t, where: t.double_col[where].quantile(0.5),
            id="quantile",
        ),
    ],
)
@pytest.mark.parametrize(
    ("ibis_cond", "pandas_cond"),
    [
        param(lambda _: None, lambda _: slice(None), id="no_cond"),
        param(
            lambda t: t.string_col.isin(["1", "7"]),
            lambda t: t.string_col.isin(["1", "7"]),
            id="is_in",
        ),
    ],
)
def test_quantile(
    alltypes,
    alltypes_df,
    result_fn,
    expected_fn,
    ibis_cond,
    pandas_cond,
):
    expr = alltypes.agg(tmp=result_fn(alltypes, ibis_cond(alltypes))).tmp
    result = expr.execute().squeeze()
    expected = expected_fn(alltypes_df, pandas_cond(alltypes_df))
    assert pytest.approx(result) == expected


QUANTILES = [0.1, 0.25, 0.5, 0.9]

# group "c" is all NULL and group "d" is emptied by every `where` below: SQL
# returns an array of NULLs there, which executes to NaN like pandas
MULTI_QUANTILE_DF = pd.DataFrame(
    {
        "g": ["a", "a", "a", "a", "b", "b", "b", "c", "c", "d"],
        "x": [1.0, 7.0, None, 2.5, 3.0, 5.0, -4.0, None, None, 9.0],
        "y": [1, 7, 4, 2, 3, 5, -4, 6, 8, 9],
    }
)

MULTI_QUANTILE_WHERES = [
    param(None, slice(None), id="no_where"),
    param(_.y < 6, MULTI_QUANTILE_DF.y < 6, id="where"),
    param(
        (_.y < 3) | _.x.isnull(),
        (MULTI_QUANTILE_DF.y < 3) | MULTI_QUANTILE_DF.x.isna(),
        id="or_where",
    ),
]


def _assert_grouped_quantiles(
    result: pd.DataFrame, expected: dict, abs: float | None = None
) -> None:
    actual = {key: list(value) for key, value in result.itertuples(index=False)}
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, abs=abs, nan_ok=True), key


@pytest.mark.parametrize("column", [param("x", id="float"), param("y", id="int")])
@pytest.mark.parametrize(("where", "mask"), MULTI_QUANTILE_WHERES)
def test_multi_quantile_grouped_matches_pandas(
    con: Backend, column: str, where: object, mask: object
) -> None:
    t = xo.memtable(MULTI_QUANTILE_DF)
    expr = t.group_by("g").agg(q=t[column].quantile(QUANTILES, where=where))
    assert expr.q.type() == dt.Array(dt.float64)
    filtered = MULTI_QUANTILE_DF[mask]
    expected = {
        key: list(filtered.loc[filtered.g == key, column].quantile(QUANTILES))
        for key in MULTI_QUANTILE_DF.g.unique()
    }
    _assert_grouped_quantiles(con.execute(expr), expected)


@pytest.mark.parametrize(("where", "mask"), MULTI_QUANTILE_WHERES)
def test_multi_quantile_matches_pandas(
    con: Backend, where: object, mask: object
) -> None:
    t = xo.memtable(MULTI_QUANTILE_DF)
    result = con.execute(t.x.quantile(QUANTILES, where=where))
    expected = list(MULTI_QUANTILE_DF[mask].x.quantile(QUANTILES))
    assert list(result) == pytest.approx(expected, nan_ok=True)


def test_multi_quantile_of_all_null_column_is_nulls(con: Backend) -> None:
    t = xo.memtable({"x": [None, None]}, schema={"x": "float64"})
    assert np.isnan(con.execute(t.x.quantile(QUANTILES))).all()


# t-digest error on 1000 evenly spaced values stays well inside 1% of the range
APPROX_ABS_TOLERANCE = 10.0


@pytest.mark.parametrize("column", [param("x", id="float"), param("y", id="int")])
@pytest.mark.parametrize(
    ("where", "mask"),
    [
        param(None, lambda df: slice(None), id="no_where"),
        param(_.y > 300, lambda df: df.y > 300, id="where"),
        param(
            (_.y % 2 == 0) | (_.y > 500),
            lambda df: (df.y % 2 == 0) | (df.y > 500),
            id="or_where",
        ),
    ],
)
def test_approx_multi_quantile_grouped_within_tolerance(
    con: Backend, column: str, where: object, mask: object
) -> None:
    n = 3000
    df = pd.DataFrame(
        {
            "g": np.arange(n) % 3,
            "x": [None if i % 50 == 0 else float(i // 3) for i in range(n)],
            "y": np.arange(n) // 3,
        }
    )
    t = xo.memtable(df)
    expr = t.group_by("g").agg(q=t[column].approx_quantile(QUANTILES, where=where))
    assert expr.q.type() == dt.Array(dt.float64)
    filtered = df[mask(df)]
    expected = {
        key: list(filtered.loc[filtered.g == key, column].quantile(QUANTILES))
        for key in range(3)
    }
    _assert_grouped_quantiles(con.execute(expr), expected, abs=APPROX_ABS_TOLERANCE)


def test_approx_multi_quantile_of_all_null_column_is_nulls(con: Backend) -> None:
    t = xo.memtable({"x": [None, None]}, schema={"x": "float64"})
    assert np.isnan(con.execute(t.x.approx_quantile(QUANTILES))).all()


@pytest.mark.parametrize(
    "op",
    [
        param(ops.MultiQuantile, id="exact"),
        param(ops.ApproxMultiQuantile, id="approx"),
    ],
)
@pytest.mark.parametrize(
    "quantiles",
    [
        param(lambda: xo.array([L(0.25) + 0, L(0.75)]), id="non_literal"),
        param(lambda: L([], type=dt.Array(dt.float64)), id="empty"),
    ],
)
def test_multi_quantile_unsupported_quantiles_raise(
    con: Backend, op: type[ops.MultiQuantile], quantiles: object
) -> None:
    # the public API only builds these ops from a non-empty list of literals;
    # other quantile arrays reach the compiler through the op itself
    t = xo.memtable(MULTI_QUANTILE_DF)
    expr = t.agg(q=op(t.x, quantiles(), where=None).to_expr())
    with pytest.raises(com.UnsupportedOperationError):
        con.execute(expr)


@pytest.mark.parametrize(
    "method", [param("quantile", id="exact"), param("approx_quantile", id="approx")]
)
def test_multi_quantile_window_raises(con: Backend, method: str) -> None:
    t = xo.memtable(MULTI_QUANTILE_DF)
    expr = t.mutate(q=getattr(t.x, method)(QUANTILES).over(group_by="g"))
    with pytest.raises(com.UnsupportedOperationError):
        con.execute(expr)


@pytest.mark.parametrize(
    "method,expected",
    [
        pytest.param(lambda col: col.first(order_by="ob"), 4, id="first_asc"),
        pytest.param(lambda col: col.last(order_by="ob"), 5, id="last_asc"),
        pytest.param(
            lambda col: col.first(order_by=xo._.ob.desc()), 5, id="first_desc"
        ),
        pytest.param(lambda col: col.last(order_by=xo._.ob.desc()), 4, id="last_desc"),
    ],
)
def test_first_last_ordered_in_mutate(alltypes, con, method, expected):
    t = alltypes.select(
        a=xo._.tinyint_col, val=xo._.int_col, ob=xo._.bigint_col
    ).filter(((xo._.val == 4) & (xo._.ob == 40)) | ((xo._.val == 5) & (xo._.ob == 50)))
    expr = t.mutate(new=method(t.val)).limit(10)
    actual = con.to_pyarrow(expr.new).to_pylist()
    assert actual == [expected] * 10


def test_count_distinct_star(con):
    t = xo.memtable({"a": [1, 1, 2, 2], "b": ["x", "x", "x", "y"]})
    assert con.execute(t.nunique()) == 3
    assert con.execute(t.nunique(where=t.a > 1)) == 2


def test_count_distinct_star_counts_a_null_row(con):
    t = xo.memtable({"a": [1, None, None]}, schema={"a": "int64"})
    assert con.execute(t.nunique()) == con.execute(t.distinct().count()) == 2


def test_group_key_shadowing_a_column_aggregates_the_column(con):
    t = xo.memtable({"a": [1, 3, 2], "b": ["x", "x", "y"]})
    expr = (
        t.group_by(a=t.a % 2)
        .agg(s=t.a.sum(), n=t.a.nunique(), m=t.nunique())
        .order_by("a")
    )
    result = con.execute(expr).to_dict("records")
    assert result == [
        {"a": 0, "s": 2, "n": 1, "m": 1},
        {"a": 1, "s": 4, "n": 2, "m": 2},
    ]


def _none_if_na(value: object) -> object:
    return None if pd.isna(value) else value


def _argextreme_candidates(df: pd.DataFrame, idx: str) -> set:
    key = df.y.dropna()
    if key.empty:
        # pandas idxmax/idxmin raise on an all-NULL key; SQL returns NULL
        return {None}
    best = key.loc[getattr(key, idx)()]
    # ties: pandas picks the first occurrence, SQL has no stable tie order,
    # so any arg in the tied set is correct
    return {_none_if_na(v) for v in df.x[df.y == best]}


argextreme_params = [
    pytest.param("argmax", "idxmax", id="argmax"),
    pytest.param("argmin", "idxmin", id="argmin"),
]


@pytest.fixture
def argextreme_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "g": ["a", "a", "a", "b", "b", "b", "c", "c"],
            # NULL keys are skipped; the argmin row of "a" has a NULL arg,
            # which is returned as is; "b" ties on its max key
            "y": [3, None, 1, 5, 5, 2, None, None],
            "x": [10, 20, None, 40, 50, 60, 70, 80],
            "keep": [True, True, False, True, False, True, True, True],
        }
    )


@pytest.fixture
def argextreme_table(argextreme_df: pd.DataFrame) -> ir.Table:
    return xo.memtable(
        argextreme_df,
        schema={"g": "string", "y": "int64", "x": "int64", "keep": "boolean"},
    )


@pytest.mark.parametrize(("method", "idx"), argextreme_params)
def test_argextreme(
    con: Backend,
    argextreme_table: ir.Table,
    argextreme_df: pd.DataFrame,
    method: str,
    idx: str,
) -> None:
    t = argextreme_table
    expr = t.aggregate(r=getattr(t.x, method)(t.y))
    result = _none_if_na(con.execute(expr).r.iat[0])
    assert result in _argextreme_candidates(argextreme_df, idx)


@pytest.mark.parametrize(("method", "idx"), argextreme_params)
def test_argextreme_where(
    con: Backend,
    argextreme_table: ir.Table,
    argextreme_df: pd.DataFrame,
    method: str,
    idx: str,
) -> None:
    t = argextreme_table
    expr = t.aggregate(r=getattr(t.x, method)(t.y, where=t.keep))
    result = _none_if_na(con.execute(expr).r.iat[0])
    expected = _argextreme_candidates(argextreme_df[argextreme_df.keep], idx)
    assert result in expected


@pytest.mark.parametrize(("method", "idx"), argextreme_params)
def test_argextreme_where_or_keeps_null_keys_out(
    con: Backend, method: str, idx: str
) -> None:
    df = pd.DataFrame({"x": [7], "y": [None], "p": [False], "q": [True]})
    t = xo.memtable(
        df, schema={"x": "int64", "y": "int64", "p": "boolean", "q": "boolean"}
    )
    expr = t.aggregate(r=getattr(t.x, method)(t.y, where=t.p | t.q))
    result = _none_if_na(con.execute(expr).r.iat[0])
    assert result in _argextreme_candidates(df[df.p | df.q], idx)


@pytest.mark.parametrize(("method", "idx"), argextreme_params)
def test_argextreme_grouped(
    con: Backend,
    argextreme_table: ir.Table,
    argextreme_df: pd.DataFrame,
    method: str,
    idx: str,
) -> None:
    t = argextreme_table
    expr = t.group_by("g").aggregate(r=getattr(t.x, method)(t.y))
    result = {g: _none_if_na(r) for g, r in con.execute(expr).itertuples(index=False)}
    expected = {
        g: _argextreme_candidates(group, idx) for g, group in argextreme_df.groupby("g")
    }
    assert result.keys() == expected.keys()
    assert all(result[g] in expected[g] for g in expected)


@pytest.mark.parametrize(
    "method",
    [pytest.param("argmax", id="argmax"), pytest.param("argmin", id="argmin")],
)
def test_argextreme_window_raises(
    con: Backend, argextreme_table: ir.Table, method: str
) -> None:
    t = argextreme_table
    expr = t.mutate(r=getattr(t.x, method)(t.y).over(group_by="g"))
    with pytest.raises(com.UnsupportedOperationError):
        con.execute(expr)


@pytest.mark.parametrize(
    ("order_by", "expected"),
    [
        param(lambda t: t.k, {1: "a,c", 2: "b,d"}, id="asc"),
        param(lambda t: t.k.desc(), {1: "c,a", 2: "d,b"}, id="desc"),
        param(lambda t: t.n, {1: "c,a", 2: "d,b"}, id="other_column"),
    ],
)
def test_group_concat_order_by(con, order_by, expected) -> None:
    t = xo.memtable({"g": [1, 1, 2, 2], "k": ["a", "c", "d", "b"], "n": [2, 1, 1, 2]})
    expr = t.group_by("g").aggregate(c=t.k.group_concat(",", order_by=order_by(t)))
    result = con.execute(expr)
    assert dict(zip(result.g, result.c)) == expected


def test_group_concat_order_by_with_where(con) -> None:
    t = xo.memtable({"k": ["a", "c", "b", "z"]})
    expr = t.k.group_concat(",", where=t.k != "z", order_by=t.k.desc())
    assert con.execute(expr) == "c,b,a"


def test_group_concat_order_by_window_raises(con) -> None:
    # DataFusion rejects an aggregate ORDER BY inside OVER (...)
    t = xo.memtable({"g": [1, 1], "k": ["a", "c"], "n": [2, 1]})
    expr = t.mutate(c=t.k.group_concat(",", order_by=t.n).over(group_by="g"))
    with pytest.raises(com.UnsupportedOperationError):
        con.execute(expr)


def test_group_concat_window_without_order_by(con) -> None:
    t = xo.memtable({"g": [1, 1, 2], "k": ["a", "c", "b"]})
    expr = t.mutate(c=t.k.group_concat(",").over(group_by="g"))
    result = con.execute(expr)
    assert sorted(result[result.g == 1].c.iloc[0].split(",")) == ["a", "c"]
    assert result[result.g == 2].c.iloc[0] == "b"


def test_group_concats_with_different_orderings_fail_at_planning(con) -> None:
    # a DataFusion limit for string_agg, not guarded at compile time: two
    # ordered group_concats in one aggregate must share their ordering
    t = xo.memtable({"k": ["a", "b"], "i": [1, 2], "j": [2, 1]})
    expr = t.aggregate(
        a=t.k.group_concat(",", order_by=t.i), b=t.k.group_concat("|", order_by=t.j)
    )
    with pytest.raises(Exception, match="Conflicting ordering requirements"):
        con.execute(expr)
