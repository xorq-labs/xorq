from __future__ import annotations

from collections import Counter
from functools import partial

import numpy as np
import pandas as pd
import pytest
from pytest import param

import xorq.api as xo
import xorq.vendor.ibis.expr.types as ir
from xorq.tests.util import assert_frame_equal, assert_series_equal


@pytest.fixture(scope="module")
def flatten_data():
    return {
        "empty": {"data": [[], [], []], "type": "array<!array<!int64>>"},
        "happy": {
            "data": [[["abc"]], [["bcd"]], [["def"]]],
            "type": "array<!array<!string>>",
        },
        "nulls_only": {"data": [None, None, None], "type": "array<array<string>>"},
        "mixed_nulls": {"data": [[[]], None, [[None]]], "type": "array<array<string>>"},
    }


def test_array_column(alltypes, alltypes_df):
    expr = xo.array([alltypes["double_col"], alltypes["double_col"]])
    assert isinstance(expr, ir.ArrayColumn)

    result = expr.execute()
    expected = alltypes_df.apply(
        lambda row: [row["double_col"], row["double_col"]],
        axis=1,
    )
    assert_series_equal(result, expected, check_names=False)


def test_array_scalar(con):
    expr = xo.array([1.0, 2.0, 3.0])
    assert isinstance(expr, ir.ArrayScalar)

    result = con.execute(expr.name("tmp"))
    expected = np.array([1.0, 2.0, 3.0])

    assert np.array_equal(result, expected)


def test_array_repeat(con):
    expr = xo.array([1.0, 2.0]) * 2

    result = con.execute(expr.name("tmp"))
    expected = np.array([1.0, 2.0, 1.0, 2.0])

    assert np.array_equal(result, expected)


def test_array_concat(con):
    left = xo.literal([1, 2, 3])
    right = xo.literal([2, 1])
    expr = left + right
    result = con.execute(expr.name("tmp"))
    expected = np.array([1, 2, 3, 2, 1])
    assert np.array_equal(result, expected)


def test_array_concat_variadic(con):
    left = xo.literal([1, 2, 3])
    right = xo.literal([2, 1])
    expr = left.concat(right, right, right)
    result = con.execute(expr.name("tmp"))
    expected = np.array([1, 2, 3, 2, 1, 2, 1, 2, 1])
    assert np.array_equal(result, expected)


def test_array_radd_concat(con):
    left = [1]
    right = xo.literal([2])
    expr = left + right
    result = con.execute(expr.name("tmp"))
    expected = np.array([1, 2])

    assert np.array_equal(result, expected)


def test_array_length(con):
    expr = xo.literal([1, 2, 3]).length()
    assert con.execute(expr.name("tmp")) == 3


def test_list_literal(con):
    arr = [1, 2, 3]
    expr = xo.literal(arr)
    result = con.execute(expr.name("tmp"))

    assert np.array_equal(result, arr)


def test_np_array_literal(con):
    arr = np.array([1, 2, 3])
    expr = xo.literal(arr)
    result = con.execute(expr.name("tmp"))

    assert np.array_equal(result, arr)


def test_array_contains(con, array_types):
    t = array_types
    expr = t.x.contains(1)
    result = con.execute(expr)
    expected = t.x.execute().map(lambda lst: 1 in lst)
    assert_series_equal(result, expected, check_names=False)


@pytest.mark.skip(reason="failing in datafusion 34+ version")
def test_array_position(con):
    t = xo.memtable({"a": [[1], [], [42, 42], []]})
    expr = t.a.index(42)
    result = con.execute(expr)
    expected = pd.Series([-1, -1, 0, -1], dtype="object")
    assert_series_equal(result, expected, check_names=False, check_dtype=False)


def test_array_remove(con):
    t = xo.memtable({"a": [[3, 2], [], [42, 2], [2, 2], []]})
    expr = t.a.remove(2)
    result = con.execute(expr)
    expected = pd.Series([[3], [], [42], [], []], dtype="object")
    assert_series_equal(result, expected, check_names=False)


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        param("empty", pd.Series([[], [], []], dtype="object"), id="empty"),
        param(
            "happy", pd.Series([["abc"], ["bcd"], ["def"]], dtype="object"), id="happy"
        ),
    ],
)
def test_array_flatten(con, flatten_data, column, expected):
    data = flatten_data[column]
    t = xo.memtable({column: data["data"]}, schema={column: data["type"]})
    expr = t[column].flatten()
    result = con.execute(expr)
    assert_series_equal(
        result.reset_index(drop=True),
        expected.reset_index(drop=True),
    )


@pytest.mark.parametrize("step", [-2, -1, 1, 2])
@pytest.mark.parametrize(
    ("start", "stop"),
    [
        param(-7, -7),
        param(-7, 0),
        param(-7, 7),
        param(0, -7),
        param(0, 0),
        param(0, 7),
        param(7, -7),
        param(7, 0),
        param(7, 7),
    ],
)
def test_range_start_stop_step(con, start, stop, step):
    expr = xo.range(start, stop, step)
    result = con.execute(expr)
    assert list(result) == list(range(start, stop, step))


@pytest.mark.parametrize(
    ("start", "stop"),
    [param(1, 5, id="up"), param(5, 1, id="down"), param(3, 3, id="equal")],
)
def test_range_zero_step(con: xo.Backend, start: int, stop: int) -> None:
    # Python's range rejects a zero step; ibis.range documents an empty array
    assert list(con.execute(xo.range(start, stop, 0))) == []


@pytest.mark.parametrize(
    "bounds",
    [param((None, 5), id="null-start"), param((1, None), id="null-stop")],
)
@pytest.mark.parametrize(
    "step", [param(1, id="nonzero-step"), param(0, id="zero-step")]
)
def test_range_null_bound(
    con: xo.Backend, bounds: tuple[int | None, int | None], step: int
) -> None:
    start, stop = (xo.literal(b, type="int64") for b in bounds)
    assert con.execute(xo.range(start, stop, step)) is None


def test_range_zero_step_columns(con: xo.Backend) -> None:
    # column inputs reach DataFusion unfolded, so the guard must hold per row
    t = xo.memtable(
        {"start": [1, 5, None, 1], "stop": [5, 1, 3, 5], "step": [0, 0, 0, None]},
        schema={"start": "int64", "stop": "int64", "step": "int64"},
    )
    result = con.execute(xo.range(t.start, t.stop, t.step).name("r"))
    assert [None if r is None else list(r) for r in result] == [[], [], None, None]


@pytest.mark.parametrize("n", [-2, 0, 2])
def test_range_single_argument(con, n):
    expr = xo.range(n)
    result = con.execute(expr)
    assert list(result) == list(range(n))


@pytest.mark.parametrize(
    ("start", "stop", "step"),
    [
        param("2024-01-01", "2024-01-02", pd.Timedelta(hours=6), id="positive"),
        param("2024-01-01", "2024-01-02 00:00:01", pd.Timedelta(hours=6), id="ragged"),
        param("2024-01-02", "2024-01-01", pd.Timedelta(hours=-6), id="negative"),
        param("2024-01-01", "2024-01-02", pd.Timedelta(hours=-6), id="away"),
        param("2024-01-01", "2024-01-01", pd.Timedelta(hours=6), id="empty"),
        param(
            pd.Timestamp("2024-03-10", tz="America/New_York"),
            pd.Timestamp("2024-03-13", tz="America/New_York"),
            pd.Timedelta(days=1),
            id="tz-dst-day",
        ),
        param(
            pd.Timestamp("2024-03-10", tz="America/New_York"),
            pd.Timestamp("2024-03-10 12:00", tz="America/New_York"),
            pd.Timedelta(hours=3),
            id="tz-dst-hours",
        ),
    ],
)
def test_timestamp_range(
    con: xo.Backend,
    start: str | pd.Timestamp,
    stop: str | pd.Timestamp,
    step: pd.Timedelta,
) -> None:
    start, stop = pd.Timestamp(start), pd.Timestamp(stop)
    expr = xo.range(xo.literal(start), xo.literal(stop), step)
    # pandas keeps start when start == stop even with inclusive="left";
    # ibis follows Python's range, which is empty there
    expected = pd.date_range(start, stop, freq=step, inclusive="left").drop(
        stop, errors="ignore"
    )
    assert list(con.execute(expr)) == list(expected)


@pytest.mark.parametrize(
    "bounds",
    [
        param((None, "2024-01-02"), id="null-start"),
        param(("2024-01-01", None), id="null-stop"),
    ],
)
@pytest.mark.parametrize(
    "step",
    [
        param(xo.interval(hours=6), id="nonzero-step"),
        param(xo.interval(seconds=0), id="zero-step"),
    ],
)
def test_timestamp_range_null_bound(
    con: xo.Backend, bounds: tuple[str | None, str | None], step: ir.IntervalValue
) -> None:
    # pandas cannot build a range from NaT; SQL propagates the NULL bound
    start, stop = (xo.literal(b, type="timestamp") for b in bounds)
    assert con.execute(xo.range(start, stop, step)) is None


@pytest.mark.parametrize(
    "step",
    [
        param(xo.interval(seconds=0), id="literal"),
        param(xo.literal(0).as_interval("h"), id="from-integer"),
    ],
)
def test_timestamp_range_zero_step(con: xo.Backend, step: ir.IntervalValue) -> None:
    # pandas rejects a zero freq; ibis.range documents an empty array
    start, stop = (
        xo.literal(pd.Timestamp("2024-01-01")),
        xo.literal(pd.Timestamp("2024-01-02")),
    )
    assert list(con.execute(xo.range(start, stop, step))) == []


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        param(
            {"a": [[1, 3, 3], [], [42, 42], []]},
            [[1, 3], [], [42], []],
            id="not_null",
        ),
    ],
)
def test_array_unique(con, data, expected):
    t = xo.memtable(data)
    expr = t.a.unique()
    result = con.execute(expr)
    assert_series_equal(result, pd.Series(expected, dtype="object"))


def test_unnest_simple(array_types):
    expected = (
        array_types.execute()
        .x.explode()
        .reset_index(drop=True)
        .astype("Float64")
        .rename("tmp")
    )
    expr = array_types.x.cast("!array<float64>").unnest()
    result = expr.execute().astype("Float64").rename("tmp")

    assert_series_equal(result, expected)


def test_unnest_complex(array_types):
    df = array_types.execute()
    expr = (
        array_types.select(["grouper", "x"])
        .mutate(x=lambda t: t.x.unnest())
        .group_by("grouper")
        .aggregate(count_flat=lambda t: t.x.count())
        .order_by("grouper")
    )
    expected = (
        df[["grouper", "x"]]
        .explode("x")
        .groupby("grouper")
        .x.count()
        .rename("count_flat")
        .reset_index()
        .sort_values("grouper")
        .reset_index(drop=True)
    )
    result = expr.execute()
    assert_frame_equal(result, expected)

    # test that unnest works with to_pyarrow
    assert len(expr.to_pyarrow()) == len(result)


def test_unnest_idempotent(array_types):
    df = array_types.execute()
    expr = (
        array_types.select(
            ["scalar_column", array_types.x.cast("!array<int64>").unnest().name("x")]
        )
        .group_by("scalar_column")
        .aggregate(x=lambda t: t.x.collect())
        .order_by("scalar_column")
    )
    result = expr.execute()
    expected = (
        df[["scalar_column", "x"]]
        .assign(x=df.x.map(lambda arr: sorted(i for i in arr if not pd.isna(i))))
        .sort_values("scalar_column")
        .reset_index(drop=True)
    )
    assert_frame_equal(result, expected)


def test_unnest_no_nulls(array_types):
    df = array_types.execute()
    expr = (
        array_types.select(
            ["scalar_column", array_types.x.cast("!array<int64>").unnest().name("y")]
        )
        .filter(lambda t: t.y.notnull())
        .group_by("scalar_column")
        .aggregate(x=lambda t: t.y.collect())
        .order_by("scalar_column")
    )
    result = expr.execute()
    expected = (
        df[["scalar_column", "x"]]
        .explode("x")
        .dropna(subset=["x"])
        .groupby("scalar_column")
        .x.apply(lambda xs: [x for x in xs if x is not None])
        .reset_index()
    )
    assert_frame_equal(result, expected)


def test_unnest_default_name(array_types):
    df = array_types.execute()
    expr = (
        array_types.x.cast("!array<int64>") + xo.array([1]).cast("!array<int64>")
    ).unnest()
    assert expr.get_name().startswith("ArrayConcat(")

    result = expr.name("x").execute()
    expected = df.x.map(lambda x: x + [1]).explode("x")

    assert_series_equal(result.astype(object).fillna(pd.NA), expected.fillna(pd.NA))


@pytest.mark.parametrize(
    ("start", "stop"),
    [
        (1, 3),
        (1, 1),
        (2, 3),
        (2, 5),
        (None, 3),
        (None, None),
        (3, None),
        (-3, None),
        (-3, -1),
        (None, -3),
    ],
)
def test_array_slice(array_types, start, stop):
    expr = array_types.select(sliced=array_types.y[start:stop])
    expected = array_types.y.execute().map(lambda x: x[start:stop])
    result = expr.sliced.execute()
    assert_series_equal(result, expected)


def _agg_with_nulls(agg, x):
    if x is None:
        return None
    x = [y for y in x if not pd.isna(y)]
    if not x:
        return None
    return agg(x)


@pytest.mark.parametrize(
    ("agg", "baseline_func"),
    [
        (ir.ArrayValue.anys, partial(_agg_with_nulls, any)),
        (ir.ArrayValue.alls, partial(_agg_with_nulls, all)),
    ],
    ids=["anys", "alls"],
)
@pytest.mark.parametrize(
    "data",
    [
        param(
            [[True, None], [False, None], [None]],
            id="nulls",
        ),
        param([[True, False], [True], [False], [], None], id="no-nulls"),
    ],
)
def test_array_agg_bool(con, data, agg, baseline_func):
    t = xo.memtable({"x": data, "id": range(len(data))})
    t = t.mutate(y=agg(t.x))
    assert t.y.type().is_boolean()
    # sort so debugging is easier
    df = con.to_pandas(t.order_by("id"))
    result = df.y.tolist()
    result = [x if pd.notna(x) else None for x in result]
    expected = [baseline_func(x) for x in df.x]
    assert result == expected


@pytest.mark.parametrize(
    "colspec",
    ["y", lambda t: t.y, xo._.y],
    ids=["string", "lambda", "deferred"],
)
def test_table_unnest(array_types, colspec):
    t = array_types
    expr = t.unnest(colspec)
    result = expr.execute()
    assert set(result["y"].values) == set(t[["y"]].execute().explode("y")["y"].values)


def test_table_unnest_with_offset(array_types):
    t = array_types
    col = "y"
    df = (
        t[[col]]
        .execute()
        .assign(idx=lambda df: df[col].map(lambda v: list(range(len(v)))))[[col, "idx"]]
        .explode("idx")
        .assign(idx=lambda df: df["idx"].astype("int64"))
    )
    idx = iter(df.idx.values)
    expected = (
        df.assign(**{col: df[col].map(lambda v: v[next(idx)])})
        .sort_values(["idx", col])
        .reset_index(drop=True)[["idx", col]]
    )

    expr = t.unnest(col, offset="idx")[["idx", col]].order_by("idx", col)
    result = expr.execute()
    assert_frame_equal(result, expected)


def test_table_unnest_with_keep_empty(con):
    t = xo.memtable(pd.DataFrame({"y": [[], None, ["a"]]}))
    expr = t.unnest("y", keep_empty=True)["y"]
    result = con.execute(expr)
    assert Counter(result.values) == Counter(["a", None, None])


def test_table_unnest_array_of_struct_of_array(con):
    t = xo.memtable(
        {
            "a": [
                [{"x": [1, 2, 3]}, {"x": [1, 2]}],
                [],
                None,
                [{"x": [3, 1, 2, 3]}],
            ]
        },
        schema={"a": "array<struct<x: array<int64>>>"},
    )
    # two different unnests
    expr = t.unnest("a").a.x.unnest().name("x").as_table().order_by("x")
    result = con.execute(expr)
    expected = pd.DataFrame({"x": [1, 1, 1, 2, 2, 2, 3, 3, 3]})
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("op", [lambda x, y: x + y, lambda x, y: y + x])
def test_array_concat_scalar(con, op):
    raw_left = [1, 2, 3]
    raw_right = [3, 4]
    left = xo.literal(raw_left)
    right = xo.literal(raw_right)
    expr = op(left, right)
    result = con.execute(expr)
    assert result == op(raw_left, raw_right)


@pytest.mark.parametrize(
    "op", [lambda x, y: x + y, lambda x, y: y + x], ids=["left", "right"]
)
def test_array_concat_with_null(con, op):
    non_null_value = xo.array([2**31 - 1])
    null_value = xo.null(non_null_value.type())
    expr = op(non_null_value, null_value)
    result = con.execute(expr)
    isna = pd.isna(result)
    assert isna is True or isna is np.True_


def test_array_concat_with_null_non_constant(con):
    t = xo.memtable({"a": [None]}, schema={"a": "array<int32>"})
    expr = t.a + t.a
    result = con.execute(expr)
    assert all(pd.isna(result))


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        pytest.param("sums", [6, 4, None, None], id="sum"),
        pytest.param("means", [2.0, 4.0, None, None], id="mean"),
        pytest.param("mins", [1, 4, None, None], id="min"),
        pytest.param("maxs", [3, 4, None, None], id="max"),
    ],
)
def test_array_reduction(con, method, expected):
    t = xo.memtable(
        {"a": [[1, 2, 3], [4, None], [], None]}, schema={"a": "array<int64>"}
    )
    result = con.execute(getattr(t.a, method)())
    assert [None if pd.isna(v) else v for v in result] == expected


ZIP_DATA = {
    "a": [[1, 2], [1, 2, 3], [1, None], None, [1], [], []],
    "b": [["x", "y"], ["x"], ["x", None], ["x"], None, ["x"], []],
    "c": [[True, False], [True], [None], [True], [False], [], [True]],
}


def _zip_rows(*arrays: list | None) -> list[dict] | None:
    # ibis pads the shorter arrays with NULL and returns NULL for a NULL array
    if any(array is None for array in arrays):
        return None
    return [
        {
            f"f{i}": array[j] if j < len(array) else None
            for i, array in enumerate(arrays, start=1)
        }
        for j in range(max(map(len, arrays)))
    ]


@pytest.mark.parametrize(
    "columns",
    [
        pytest.param(("a", "b"), id="two"),
        pytest.param(("a", "b", "c"), id="three"),
    ],
)
def test_array_zip(con: xo.Backend, columns: tuple[str, ...]) -> None:
    t = xo.memtable(
        ZIP_DATA,
        schema={"a": "array<int64>", "b": "array<string>", "c": "array<boolean>"},
    )
    first, *rest = (t[column] for column in columns)
    result = con.execute(first.zip(*rest))
    expected = [
        _zip_rows(*row) for row in zip(*(ZIP_DATA[column] for column in columns))
    ]
    assert [None if value is None else list(value) for value in result] == expected


def test_array_zip_field_access(con: xo.Backend) -> None:
    expr = xo.array([1, 2]).zip(xo.array(["x"]))[0].f2
    assert con.execute(expr) == "x"
