import datetime

import pandas.testing as tm
import pyarrow as pa
import pytest

import xorq.api as xo


@pytest.fixture
def t():
    con = xo.datafusion.connect()
    return con.create_table(
        "t",
        {
            "d": [datetime.date(2024, 1, 1)],
            "d2": [datetime.date(2024, 3, 15)],
            "ts": [datetime.datetime(2024, 1, 1, 10, 40)],
            "ts2": [datetime.datetime(2024, 1, 2, 13, 0)],
            "tm": [datetime.time(10, 0)],
            "tm2": [datetime.time(11, 30)],
            "s": ["2024-03-05"],
            "i": [3],
        },
    )


@pytest.mark.parametrize(
    ("make_expr", "expected"),
    [
        pytest.param(lambda t: t.ts.strftime("%Y-%m"), "2024-01", id="strftime"),
        pytest.param(
            lambda t: t.s.as_date("%Y-%m-%d"),
            datetime.date(2024, 3, 5),
            id="string_to_date",
        ),
        pytest.param(
            lambda t: t.s.as_timestamp("%Y-%m-%d"),
            datetime.datetime(2024, 3, 5, tzinfo=datetime.timezone.utc),
            id="string_to_timestamp",
        ),
        pytest.param(
            lambda t: t.d + t.i.as_interval("D"),
            datetime.date(2024, 1, 4),
            id="interval_from_integer",
        ),
        pytest.param(
            lambda t: t.ts.bucket(hours=1),
            datetime.datetime(2024, 1, 1, 10),
            id="bucket",
        ),
        pytest.param(
            lambda t: t.ts.bucket(hours=1, offset=xo.interval(minutes=15)),
            datetime.datetime(2024, 1, 1, 10, 15),
            id="bucket_offset",
        ),
        pytest.param(lambda t: t.d2.delta(t.d, "day"), 74, id="date_delta"),
        pytest.param(lambda t: t.ts2.delta(t.ts, "hour"), 27, id="timestamp_delta"),
        pytest.param(lambda t: t.tm2.delta(t.tm, "minute"), 90, id="time_delta"),
    ],
)
def test_temporal_op_executes(t, make_expr, expected):
    assert make_expr(t).execute().tolist() == [expected]


def test_month_delta_keeps_null_operand():
    con = xo.datafusion.connect()
    t = con.create_table(
        "t_null",
        {
            "d": [datetime.date(2024, 1, 15), None, datetime.date(2024, 1, 1)],
            "d2": [datetime.date(2024, 4, 15), datetime.date(2024, 1, 1), None],
        },
    )
    result = t.d2.delta(t.d, "month").execute()
    assert result.isna().tolist() == [False, True, True]
    assert result.iloc[0] == 3


def test_date_delta_outside_timestamp_ns_range():
    t = xo.datafusion.connect().create_table(
        "t",
        {"d": [datetime.date(1500, 1, 1)], "d2": [datetime.date(1500, 1, 11)]},
    )
    assert t.d2.delta(t.d, "day").execute().tolist() == [10]


def test_date_literal_outside_timestamp_ns_range():
    con = xo.datafusion.connect()
    d, d2 = xo.date("1500-01-01"), xo.date("1500-01-11")
    assert con.execute(d2) == datetime.date(1500, 1, 11)
    assert con.execute(d2.delta(d, "day")) == 10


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
def test_week_delta_matches_duckdb(start, end, reverse):
    pytest.importorskip("duckdb")
    make = xo.timestamp if " " in start else xo.date
    start, end = (make(end), make(start)) if reverse else (make(start), make(end))
    expr = end.delta(start, "week")
    assert xo.datafusion.connect().execute(expr) == xo.duckdb.connect().execute(expr)


def test_date_epoch_seconds_matches_duckdb():
    data = {"d": [datetime.date(2020, 1, 2), datetime.date(1969, 12, 31), None]}
    con = xo.datafusion.connect()
    expected = xo.duckdb.connect().create_table("t", data).d.epoch_seconds().execute()
    tm.assert_series_equal(
        con.create_table("t", data).d.epoch_seconds().execute(), expected
    )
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
    result = xo.datafusion.connect().execute(t.d + to_interval(t.i))
    assert result.isna().tolist() == [False, True]
    assert result[0] == datetime.date(2024, 1, 4)
