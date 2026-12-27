from __future__ import annotations

import datetime
import importlib.util
import operator
import warnings
from itertools import chain, product
from operator import methodcaller

import numpy as np
import pandas as pd
import pytest
from pytest import param

import xorq.api as xo
import xorq.expr.datatypes as dt
from xorq.tests.util import (
    assert_frame_equal,
    assert_series_equal,
    default_series_rename,
)


pa = pytest.importorskip("pyarrow")


@pytest.mark.parametrize("attr", ["year", "month", "day"])
@pytest.mark.parametrize(
    "expr_fn",
    [
        param(lambda c: c.date(), id="date"),
        param(
            lambda c: c.cast("date"),
            id="cast",
        ),
    ],
)
def test_date_extract(alltypes, alltypes_df, attr, expr_fn):
    expr = getattr(expr_fn(alltypes.timestamp_col), attr)()
    expected = getattr(alltypes_df.timestamp_col.dt, attr).astype("int32")

    result = expr.name(attr).execute()

    assert_series_equal(result, expected.rename(attr))


@pytest.mark.parametrize(
    "attr",
    [
        "year",
        "month",
        "day",
        "day_of_year",
        "quarter",
        "hour",
        "minute",
        "second",
    ],
)
def test_timestamp_extract(alltypes, alltypes_df, attr):
    method = getattr(alltypes.timestamp_col, attr)
    expr = method().name(attr)
    result = xo.execute(expr)
    expected = (
        getattr(alltypes_df.timestamp_col.dt, attr.replace("_", ""))
        .astype("int32")
        .rename(attr)
    )
    assert_series_equal(result, expected)


@pytest.mark.parametrize(
    ("func", "expected"),
    [
        param(
            methodcaller("year"),
            2015,
            id="year",
        ),
        param(
            methodcaller("month"),
            9,
            id="month",
        ),
        param(
            methodcaller("day"),
            1,
            id="day",
        ),
        param(
            methodcaller("hour"),
            14,
            id="hour",
        ),
        param(
            methodcaller("minute"),
            48,
            id="minute",
        ),
        param(
            methodcaller("second"),
            5,
            id="second",
        ),
        param(
            methodcaller("millisecond"),
            359,
            id="millisecond",
        ),
        param(
            lambda x: x.day_of_week.index(),
            1,
            id="day_of_week_index",
        ),
        param(
            lambda x: x.day_of_week.full_name(),
            "Tuesday",
            id="day_of_week_full_name",
        ),
    ],
)
def test_timestamp_extract_literal(con, func, expected):
    value = xo.timestamp("2015-09-01 14:48:05.359")
    assert con.execute(func(value).name("tmp")) == expected


def test_timestamp_extract_microseconds(alltypes, alltypes_df):
    expr = alltypes.timestamp_col.microsecond().name("microsecond")
    result = expr.execute()
    expected = alltypes_df.timestamp_col.dt.microsecond.astype("int32").rename(
        "microsecond"
    )
    assert_series_equal(result, expected)


def test_timestamp_extract_milliseconds(alltypes, alltypes_df):
    expr = alltypes.timestamp_col.millisecond().name("millisecond")
    result = expr.execute()
    expected = (
        (alltypes_df.timestamp_col.dt.microsecond // 1_000)
        .astype("int32")
        .rename("millisecond")
    )
    assert_series_equal(result, expected)


def test_timestamp_extract_epoch_seconds(alltypes, alltypes_df):
    expr = alltypes.timestamp_col.epoch_seconds().name("tmp")
    result = expr.execute()

    expected = (
        alltypes_df.timestamp_col.astype("datetime64[s]")
        .astype("int64")
        .astype("int32")
    )
    assert_series_equal(result, expected)


def test_timestamp_extract_week_of_year(alltypes, alltypes_df):
    expr = alltypes.timestamp_col.week_of_year().name("tmp")
    result = expr.execute()
    expected = alltypes_df.timestamp_col.dt.isocalendar().week.astype("int32")
    assert_series_equal(result, expected)


@pytest.mark.parametrize(
    ("expr_fn", "pandas_pattern"),
    [
        param(
            lambda t: t.timestamp_col.strftime("%Y%m%d").name("formatted"),
            "%Y%m%d",
            id="literal_format_str",
        ),
    ],
)
def test_strftime(alltypes, alltypes_df, expr_fn, pandas_pattern):
    expr = expr_fn(alltypes)
    expected = alltypes_df.timestamp_col.dt.strftime(pandas_pattern).rename("formatted")

    result = expr.execute()
    assert_series_equal(result, expected)


PANDAS_UNITS = {
    "m": "Min",
    "ms": "L",
}

TIMESTAMP_PANDAS_UNITS = {
    "m": "Min",
    "ms": "L",
    "M": "ME",
    "Y": "YE",
}


@pytest.mark.parametrize(
    "unit",
    [
        param(
            "Y",
        ),
        param(
            "M",
        ),
        param(
            "D",
        ),
        param(
            "W",
        ),
        param(
            "h",
        ),
        param(
            "m",
        ),
        param(
            "s",
        ),
    ],
)
def test_timestamp_truncate(alltypes, alltypes_df, unit):
    expr = alltypes.timestamp_col.truncate(unit).name("tmp")

    unit = PANDAS_UNITS.get(unit, unit)

    try:
        ts_unit = TIMESTAMP_PANDAS_UNITS.get(unit, unit)
        expected = alltypes_df.timestamp_col.dt.floor(ts_unit)
    except ValueError:
        unit = PANDAS_UNITS.get(unit, unit)
        expected = alltypes_df.timestamp_col.dt.to_period(unit).dt.to_timestamp()

    result = expr.execute()
    assert_series_equal(result, expected)


date_value = pd.Timestamp("2017-12-31")
timestamp_value = pd.Timestamp("2018-01-01 18:18:18")


@pytest.mark.parametrize(
    "func_name",
    [
        "gt",
        "ge",
        "lt",
        "le",
        "eq",
        "ne",
    ],
)
def test_timestamp_comparison_filter(con, alltypes, alltypes_df, func_name):
    ts = pd.Timestamp("20100302", tz="UTC").to_pydatetime()

    comparison_fn = getattr(operator, func_name)
    expr = alltypes.filter(
        comparison_fn(alltypes.timestamp_col.cast("timestamp('UTC')"), ts)
    )

    col = alltypes_df.timestamp_col.dt.tz_localize("UTC")
    expected = alltypes_df[comparison_fn(col, ts)]
    result = con.execute(expr)

    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "func_name",
    [
        "gt",
        "ge",
        "lt",
        "le",
        "eq",
        "ne",
    ],
)
def test_timestamp_comparison_filter_numpy(con, alltypes, alltypes_df, func_name):
    ts = np.datetime64("2010-03-02 00:00:00.000123")

    comparison_fn = getattr(operator, func_name)
    expr = alltypes.filter(
        comparison_fn(alltypes.timestamp_col.cast("timestamp('UTC')"), ts)
    )

    ts = pd.Timestamp(ts.item(), tz="UTC")

    col = alltypes_df.timestamp_col.dt.tz_localize("UTC")
    expected = alltypes_df[comparison_fn(col, ts)]
    result = con.execute(expr)

    assert_frame_equal(result, expected)


def test_interval_add_cast_scalar(alltypes):
    timestamp_date = alltypes.timestamp_col.date()
    delta = xo.literal(10).cast("interval('D')")
    expr = (timestamp_date + delta).name("result")
    result = expr.execute()
    expected = timestamp_date.name("result").execute() + pd.Timedelta(10, unit="D")
    assert_series_equal(result, expected.astype(result.dtype))


def test_interval_add_cast_column(alltypes, alltypes_df):
    timestamp_date = alltypes.timestamp_col.date()
    delta = alltypes.bigint_col.cast("interval('D')")
    expr = alltypes["id", (timestamp_date + delta).name("tmp")]
    result = expr.execute().sort_values("id").reset_index().tmp
    df = alltypes_df.sort_values("id").reset_index(drop=True)
    expected = (
        df["timestamp_col"]
        .dt.normalize()
        .add(df.bigint_col.astype("timedelta64[D]"))
        .rename("tmp")
        .dt.date
    )
    assert_series_equal(result, expected.astype(result.dtype))


unit_factors = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}


@pytest.mark.parametrize(
    ("date", "expected_index", "expected_day"),
    [
        param("2017-01-01", 6, "Sunday", id="sunday"),
        param("2017-01-02", 0, "Monday", id="monday"),
        param("2017-01-03", 1, "Tuesday", id="tuesday"),
        param("2017-01-04", 2, "Wednesday", id="wednesday"),
        param("2017-01-05", 3, "Thursday", id="thursday"),
        param("2017-01-06", 4, "Friday", id="friday"),
        param("2017-01-07", 5, "Saturday", id="saturday"),
    ],
)
def test_day_of_week_scalar(con, date, expected_index, expected_day):
    expr = xo.literal(date).cast(dt.date)
    result_index = con.execute(expr.day_of_week.index().name("tmp"))
    assert result_index == expected_index

    result_day = con.execute(expr.day_of_week.full_name().name("tmp"))
    assert result_day.lower() == expected_day.lower()


def test_day_of_week_column(alltypes, alltypes_df):
    expr = alltypes.timestamp_col.day_of_week

    result_index = expr.index().name("tmp").execute()
    expected_index = alltypes_df.timestamp_col.dt.dayofweek.astype("int16")

    assert_series_equal(result_index, expected_index, check_names=False)

    result_day = expr.full_name().name("tmp").execute()
    expected_day = alltypes_df.timestamp_col.dt.day_name()

    assert_series_equal(result_day, expected_day, check_names=False)


@pytest.mark.parametrize(
    ("day_of_week_expr", "day_of_week_pandas"),
    [
        param(
            lambda t: t.timestamp_col.day_of_week.index().count(),
            lambda s: s.dt.dayofweek.count(),
            id="day_of_week_index",
        ),
        param(
            lambda t: t.timestamp_col.day_of_week.full_name().length().sum(),
            lambda s: s.dt.day_name().str.len().sum(),
            id="day_of_week_full_name",
        ),
    ],
)
def test_day_of_week_column_group_by(
    alltypes, alltypes_df, day_of_week_expr, day_of_week_pandas
):
    expr = alltypes.group_by("string_col").aggregate(
        day_of_week_result=day_of_week_expr
    )
    schema = expr.schema()
    assert schema["day_of_week_result"] == dt.int64

    result = expr.execute().sort_values("string_col")
    expected = (
        alltypes_df.groupby("string_col")
        .timestamp_col.apply(day_of_week_pandas)
        .reset_index()
        .rename(columns={"timestamp_col": "day_of_week_result"})
    )

    assert_frame_equal(result, expected, check_dtype=False)


def test_date_delta_outside_timestamp_ns_range():
    t = xo.connect().create_table(
        "t",
        {"d": [datetime.date(1500, 1, 1)], "d2": [datetime.date(1500, 1, 11)]},
    )
    assert t.d2.delta(t.d, "day").execute().tolist() == [10]


def test_date_literal_outside_timestamp_ns_range():
    con = xo.connect()
    d, d2 = xo.date("1500-01-01"), xo.date("1500-01-11")
    assert con.execute(d2) == datetime.date(1500, 1, 11)
    assert con.execute(d2.delta(d, "day")) == 10


def test_date_delta_non_date32_operands() -> None:
    t = xo.memtable(
        pa.table(
            {
                "ts": [datetime.datetime(2020, 1, 5, 3)],
                "d64": pa.array([datetime.date(2020, 1, 3)], type=pa.date64()),
            }
        )
    )
    d = xo.date("2020-01-01")
    expr = t.select(
        a=t.ts.date().delta(d, "day"),
        b=t.d64.delta(d, "day"),
    )
    assert xo.connect().execute(expr).to_dict("records") == [{"a": 4, "b": 2}]


def test_date_scalar_from_iso(con):
    expr = xo.literal("2022-02-24")
    expr2 = xo.date(expr)

    result = con.execute(expr2)
    assert result.strftime("%Y-%m-%d") == "2022-02-24"


def test_date_column_from_iso(con, alltypes, alltypes_df):
    expr = (
        alltypes.year.cast("string")
        + "-"
        + alltypes.month.cast("string").lpad(2, "0")
        + "-13"
    )
    expr = xo.date(expr)

    result = con.execute(expr.name("tmp"))
    golden = (
        alltypes_df.year.astype(str)
        + "-"
        + alltypes_df.month.astype(str).str.rjust(2, "0")
        + "-13"
    )
    actual = result.map(datetime.date.isoformat)
    assert_series_equal(golden.rename("tmp"), actual.rename("tmp"))


def test_timestamp_extract_milliseconds_with_big_value(con):
    timestamp = xo.timestamp("2021-01-01 01:30:59.333456")
    millis = timestamp.millisecond()
    result = con.execute(millis.name("tmp"))
    assert result == 333


def test_big_timestamp(con):
    value = xo.timestamp("2419-10-11 10:10:25")
    result = con.execute(value.name("tmp"))
    expected = datetime.datetime(2419, 10, 11, 10, 10, 25)
    assert result == expected


DATE = datetime.date(2010, 11, 1)


def build_date_col(t):
    return (
        t.year.cast("string")
        + "-"
        + t.month.cast("string").lpad(2, "0")
        + "-"
        + (t.int_col + 1).cast("string").lpad(2, "0")
    ).cast("date")


@pytest.mark.parametrize(
    ("left_fn", "right_fn"),
    [
        param(build_date_col, lambda _: DATE, id="column_date"),
        param(lambda _: DATE, build_date_col, id="date_column"),
    ],
)
def test_timestamp_date_comparison(alltypes, alltypes_df, left_fn, right_fn):
    left = left_fn(alltypes)
    right = right_fn(alltypes)
    expr = left == right
    result = expr.name("result").execute()
    expected = (
        pd.to_datetime(
            (
                alltypes_df.year.astype(str)
                .add("-")
                .add(alltypes_df.month.astype(str).str.rjust(2, "0"))
                .add("-")
                .add(alltypes_df.int_col.add(1).astype(str).str.rjust(2, "0"))
            ),
            format="%Y-%m-%d",
            exact=True,
        )
        .eq(pd.Timestamp(DATE))
        .rename("result")
    )
    assert_series_equal(result, expected)


def test_large_timestamp(con):
    huge_timestamp = datetime.datetime(year=4567, month=1, day=1)
    expr = xo.timestamp("4567-01-01 00:00:00")
    result = con.execute(expr)
    assert result.replace(tzinfo=None) == huge_timestamp


@pytest.mark.parametrize(
    ("ts", "scale", "unit"),
    [
        param(
            "2023-01-07 13:20:05.561",
            3,
            "ms",
            id="ms",
        ),
        param(
            "2023-01-07 13:20:05.561021",
            6,
            "us",
            id="us",
        ),
        param(
            "2023-01-07 13:20:05.561000231",
            9,
            "ns",
            id="ns",
        ),
    ],
)
def test_timestamp_precision_output(con, ts, scale, unit):
    dtype = dt.Timestamp(scale=scale)
    expr = xo.literal(ts).cast(dtype)
    result = con.execute(expr)
    expected = pd.Timestamp(ts).floor(unit)
    assert result == expected


@pytest.mark.parametrize(
    ("func", "expected"),
    [
        param(
            methodcaller("hour"),
            14,
            id="hour",
        ),
        param(
            methodcaller("minute"),
            48,
            id="minute",
        ),
        param(
            methodcaller("second"),
            5,
            id="second",
        ),
        param(
            methodcaller("millisecond"),
            359,
            id="millisecond",
        ),
    ],
)
def test_time_extract_literal(con, func, expected):
    value = xo.time("14:48:05.359")
    assert con.execute(func(value).name("tmp")) == expected


def test_now(con):
    expr = xo.now()
    result = con.execute(expr.name("tmp"))
    assert isinstance(result, datetime.datetime)


def test_now_from_projection(alltypes):
    n = 2
    expr = alltypes.select(now=xo.now()).limit(n)
    result = expr.execute()
    ts = result.now
    assert len(result) == n
    assert ts.nunique() == 1
    assert not pd.isna(ts.iat[0])


@pytest.mark.parametrize(
    "unit",
    [
        "Y",
        "M",
        "W",
        "D",
    ],
)
def test_integer_to_interval_date(con, alltypes, alltypes_df, unit):
    interval = alltypes.int_col.as_interval(unit=unit)
    array = alltypes.date_string_col.split("/")
    month, day, year = array[0], array[1], array[2]
    date_col = xo.literal("-").join(["20" + year, month, day]).cast("date")
    expr = (date_col + interval).name("tmp")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
        result = con.execute(expr)

    def convert_to_offset(x):
        resolution = f"{interval.type().resolution}s"
        return pd.offsets.DateOffset(**{resolution: x})

    offset = alltypes_df.int_col.apply(convert_to_offset)
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore", category=(UserWarning, pd.errors.PerformanceWarning)
        )
        expected = (
            pd.to_datetime(alltypes_df.date_string_col)
            .add(offset)
            .map(lambda ts: ts.normalize().date(), na_action="ignore")
        )

    expected = default_series_rename(expected)
    assert_series_equal(result, expected)


@pytest.mark.parametrize(
    ("unit", "displacement_type"),
    [
        param(
            "Y",
            pd.offsets.DateOffset,
        ),
        param(
            "M",
            pd.offsets.DateOffset,
        ),
        param(
            "W",
            pd.offsets.DateOffset,
        ),
        param("D", pd.offsets.DateOffset),
        param("h", pd.Timedelta),
        param("m", pd.Timedelta),
        param("s", pd.Timedelta),
        param(
            "ms",
            pd.Timedelta,
        ),
        param(
            "us",
            pd.Timedelta,
        ),
    ],
)
def test_integer_to_interval_timestamp(
    con, alltypes, alltypes_df, unit, displacement_type
):
    interval = alltypes.int_col.as_interval(unit=unit)
    expr = (alltypes.timestamp_col + interval).name("tmp")

    def convert_to_offset(offset, displacement_type=displacement_type):
        resolution = f"{interval.op().dtype.resolution}s"
        return displacement_type(**{resolution: offset})

    with warnings.catch_warnings():
        # both the implementation and test code raises pandas
        # PerformanceWarning, because We use DateOffset addition
        warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
        result = con.execute(expr)
        offset = alltypes_df.int_col.apply(convert_to_offset)
        expected = alltypes_df.timestamp_col + offset

    expected = default_series_rename(expected)
    assert_series_equal(result, expected.astype(result.dtype))


def test_string_to_timestamp(alltypes):
    fmt = "%m/%d/%y"
    result = alltypes.mutate(date=alltypes.date_string_col.as_timestamp(fmt)).execute()

    for i, val in enumerate(result["date"]):
        assert val.strftime(fmt) == result["date_string_col"][i]


def test_string_to_date(alltypes):
    fmt = "%m/%d/%y"
    result = alltypes.mutate(date=alltypes.date_string_col.as_date(fmt)).execute()

    for i, val in enumerate(result["date"]):
        assert val.strftime(fmt) == result["date_string_col"][i]


@pytest.mark.parametrize(
    "kws, pd_freq",
    [
        param(
            {"seconds": 2},
            "2s",
            id="seconds",
        ),
        param(
            {"minutes": 5},
            "300s",
            id="minutes",
        ),
        param(
            {"hours": 2},
            "2h",
            id="hours",
        ),
        param(
            {"days": 2},
            "2D",
            id="days",
        ),
    ],
)
def test_timestamp_bucket(alltypes, kws: dict, pd_freq):
    ts = alltypes.timestamp_col.execute().rename("ts")
    res = alltypes.timestamp_col.bucket(**kws).execute().rename("ts")
    sol = ts.dt.floor(pd_freq)
    assert_series_equal(res, sol)


@pytest.mark.parametrize("offset_in_minutes", [2, -2], ids=["pos", "neg"])
def test_timestamp_bucket_offset(alltypes, offset_in_minutes):
    ts = alltypes.timestamp_col
    expr = ts.bucket(minutes=5, offset=xo.interval(minutes=offset_in_minutes))
    res = expr.execute().astype("datetime64[ns]").rename("ts")
    td = pd.Timedelta(minutes=offset_in_minutes)
    sol = ((ts.execute().rename("ts") - td).dt.floor("300s") + td).astype(
        "datetime64[ns]"
    )
    assert_series_equal(res, sol)


@pytest.mark.parametrize(
    ("stride_in_minutes", "offset_in_minutes"),
    [
        param(5, 1, id="five-minute-stride"),
        param(10, 3, id="ten-minute-stride"),
        param(60, 30, id="hour-stride"),
    ],
)
def test_timestamp_bucket_offset_not_half_stride(
    alltypes, stride_in_minutes, offset_in_minutes
):
    # pairs where -(offset + 1) and offset differ modulo the stride, so an
    # origin of epoch - (offset + 1 unit) places the bins wrong
    ts = alltypes.timestamp_col
    expr = ts.bucket(
        minutes=stride_in_minutes, offset=xo.interval(minutes=offset_in_minutes)
    )
    res = expr.execute().astype("datetime64[ns]").rename("ts")
    td = pd.Timedelta(minutes=offset_in_minutes)
    sol = (
        (ts.execute().rename("ts") - td).dt.floor(f"{stride_in_minutes}min") + td
    ).astype("datetime64[ns]")
    assert_series_equal(res, sol)


@pytest.mark.parametrize("offset_in_hours", [2, -2], ids=["pos", "neg"])
def test_timestamp_bucket_offset_in_hours(alltypes, offset_in_hours):
    ts = alltypes.timestamp_col
    expr = ts.bucket(minutes=5, offset=xo.interval(hours=offset_in_hours))
    res = expr.execute().astype("datetime64[ns]").rename("ts")
    td = pd.Timedelta(hours=offset_in_hours)
    sol = ((ts.execute().rename("ts") - td).dt.floor("300s") + td).astype(
        "datetime64[ns]"
    )
    assert_series_equal(res, sol)


def test_timestamp_bucket_shared_offset(alltypes):
    # one interval op used by two bucket calls and projected on its own:
    # translation must not edit the memoized sqlglot node in place (#2383)
    ts = alltypes.timestamp_col
    offset = xo.interval(minutes=30)
    expr = alltypes.select(
        b1=ts.bucket(hours=1, offset=offset),
        b2=ts.bucket(hours=2, offset=offset),
        off=offset,
    )

    sql = xo.to_sql(expr)
    assert "INTERVAL '30 MINUTES' AS \"off\"" in sql
    assert sql.count("INTERVAL '30 MINUTES'") == 3

    df = expr.execute()
    epoch = pd.Timestamp("1970-01-01")
    assert (
        df["off"].map(lambda o: epoch + o) == epoch + pd.Timedelta(minutes=30)
    ).all()
    for name, hours in (("b1", 1), ("b2", 2)):
        sol = ts.bucket(hours=hours, offset=xo.interval(minutes=30)).execute()
        assert_series_equal(df[name], sol, check_names=False)


@pytest.mark.parametrize(
    ("start", "end", "unit", "expected"),
    [
        param(
            xo.time("01:58:00"),
            xo.time("23:59:59"),
            "hour",
            22,
            id="time",
        ),
        param(xo.date("1992-09-30"), xo.date("1992-10-01"), "day", 1, id="date"),
        param(
            xo.timestamp("1992-09-30 23:59:59"),
            xo.timestamp("1992-10-01 01:58:00"),
            "hour",
            2,
            id="timestamp",
        ),
        param(xo.date("1992-09-30"), xo.date("1992-10-01"), "month", 1, id="date"),
        param(
            xo.timestamp("1992-5-30 23:59:59"),
            xo.timestamp("1992-12-01 01:58:00"),
            "month",
            7,
            id="timestamp",
        ),
    ],
)
def test_delta(con, start, end, unit, expected):
    expr = end.delta(start, unit)
    assert con.execute(expr) == expected


delta_parameters = tuple(
    (start, end, unit)
    for (start, end), unit in chain(
        product(
            (
                (
                    xo.time("01:58:00"),
                    xo.time("23:59:59"),
                ),
            ),
            ("hour", "minute", "second", "millisecond", "microsecond"),
        ),
        product(
            (
                (xo.date("1992-09-30"), xo.date("1992-10-01")),
                (
                    xo.timestamp("1992-09-30 23:59:59"),
                    xo.timestamp("1992-10-01 01:58:00"),
                ),
                (
                    xo.timestamp("1992-5-30 23:59:59"),
                    xo.timestamp("1992-12-01 01:58:00"),
                ),
            ),
            (
                "year",
                "quarter",
                "month",
                "week",
                "day",
                "hour",
                "minute",
                "second",
                "millisecond",
                "microsecond",
            ),
        ),
    )
)


@pytest.mark.skipif(
    importlib.util.find_spec("duckdb") is None, reason="requires duckdb"
)
@pytest.mark.parametrize("start,end,unit", delta_parameters)
def test_delta_using_ddb_standard(con, start, end, unit):
    ddb_con = xo.duckdb.connect()
    expr = end.delta(start, unit)
    assert ddb_con.execute(expr) == con.execute(expr)


@pytest.mark.skipif(
    importlib.util.find_spec("duckdb") is None, reason="requires duckdb"
)
@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2020-01-31", "2021-03-01"),
        ("2024-01-06", "2024-01-08"),
        ("2024-02-26", "2024-03-04"),
        ("2024-01-01 23:00", "2024-01-08 01:00"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_week_delta_matches_duckdb(con, start, end, reverse):
    make = xo.timestamp if " " in start else xo.date
    start, end = (make(end), make(start)) if reverse else (make(start), make(end))
    expr = end.delta(start, "week")
    assert con.execute(expr) == xo.duckdb.connect().execute(expr)


@pytest.mark.parametrize(
    "pattern",
    [
        "%Y-%m-%d",
        "%Y:%m:%d",
        "%Y%m%d",
        "%d-%m-%Y",
        "%Y-%b-%d",
        "%Y-%B-%d",
        "%Y-%B-%d-%a",
        "%F",
        "%Y:%m:%d:%H:%M:%S",
    ],
)
def test_strftime_multiple_patterns(con, pattern):
    df = pd.DataFrame({"time_col": pa.array([18506, 18507, 18508, 18509], pa.date32())})

    t = xo.memtable(df)

    name = "formatted"
    expr = t.time_col.strftime(pattern).name(name)
    expected = df.time_col.dt.strftime(pattern).rename(name)

    result = con.execute(expr)
    assert_series_equal(result, expected)


def _interval_days(values):
    return [None if value in (None, pd.NaT) else value.days for value in values]


@pytest.mark.skipif(
    importlib.util.find_spec("duckdb") is None, reason="requires duckdb"
)
def test_date_diff(con):
    df = pd.DataFrame(
        {
            "start": [
                datetime.date(2024, 1, 1),
                datetime.date(2024, 3, 15),
                datetime.date(2020, 2, 29),
                None,
            ],
            "end": [
                datetime.date(2024, 1, 10),
                datetime.date(2024, 3, 1),
                datetime.date(2024, 2, 29),
                datetime.date(2024, 1, 1),
            ],
        }
    )
    t = xo.memtable(df)
    expr = t.select(delta=t.end - t.start)
    expected = [
        None if start is None else (end - start).days
        for start, end in zip(df.start, df.end, strict=True)
    ]
    assert expr.delta.type() == dt.Interval("D")

    arrow = con.to_pyarrow(expr).column("delta")
    assert arrow.type == pa.month_day_nano_interval()
    assert arrow.to_pylist() == [
        None if days is None else (0, days, 0) for days in expected
    ]
    assert _interval_days(con.execute(expr).delta) == expected
    assert _interval_days(xo.duckdb.connect().execute(expr).delta) == expected

    shifted = t.select(delta=t.end - (t.start + xo.interval(days=1)))
    assert _interval_days(con.execute(shifted).delta) == [
        None if days is None else days - 1 for days in expected
    ]
    truncated = t.select(delta=t.end.cast("timestamp").date() - t.start)
    assert _interval_days(con.execute(truncated).delta) == expected
    assert con.execute(xo.date("2024-01-10") - xo.date("2024-01-01")).days == 9


def test_iso_year(con):
    t = xo.memtable({"d": [datetime.date(2021, 1, 1), datetime.date(2024, 6, 1), None]})
    result = con.execute(t.d.iso_year()).tolist()
    assert result[:2] == [2020, 2024] and pd.isna(result[2])


def test_time_from_hms(con):
    t = xo.memtable({"h": [1, 23], "m": [2, 59], "s": [3, 0]})
    result = con.execute(xo.time(t.h, t.m, t.s))
    assert result.tolist() == [datetime.time(1, 2, 3), datetime.time(23, 59)]


def test_month_delta_keeps_null_operand(con):
    t = xo.memtable(
        {
            "d": [datetime.date(2024, 1, 15), None, datetime.date(2024, 1, 1)],
            "d2": [datetime.date(2024, 4, 15), datetime.date(2024, 1, 1), None],
        }
    )
    result = con.execute(t.d2.delta(t.d, "month"))
    assert result.isna().tolist() == [False, True, True]
    assert result.iloc[0] == 3


def test_date_epoch_seconds_matches_duckdb(con):
    data = {"d": [datetime.date(2020, 1, 2), datetime.date(1969, 12, 31), None]}
    t = con.create_table("epoch_dates", data)
    expected = xo.duckdb.connect().create_table("t", data).d.epoch_seconds().execute()
    assert_series_equal(t.d.epoch_seconds().execute(), expected)
    assert con.execute(xo.date("2020-01-01").epoch_seconds()) == 1577836800


@pytest.mark.parametrize(
    "to_interval",
    [
        pytest.param(lambda i: i.as_interval("D"), id="as_interval"),
        pytest.param(lambda i: i.cast("interval('D')"), id="cast"),
    ],
)
def test_interval_null_from_integer(to_interval):
    i = pa.array([3, None], pa.int64())
    t = xo.memtable(pa.table({"d": [datetime.date(2024, 1, 1)] * 2, "i": i}))
    result = xo.connect().execute(t.d + to_interval(t.i))
    assert result.isna().tolist() == [False, True]
    assert result[0] == datetime.date(2024, 1, 4)


def test_day_of_week_index_in_arithmetic() -> None:
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=7).date, "n": [2] * 7})
    t = xo.memtable(df)
    result = xo.connect().execute(t.n * t.d.day_of_week.index())
    expected = df.n * pd.to_datetime(df.d).dt.dayofweek
    assert result.tolist() == expected.tolist()
