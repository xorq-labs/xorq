"""Differential execution: the same expressions on SQL Server and on DuckDB,
over the same ibis testing rows, compared by value.

Compile-only snapshots prove SQL is generated, not that SQL Server answers it
the way every other backend does. Each case below builds one table expression
from a namespace of tables; it is built once over the mssql tables (the shared
engine's ``ibis_testing`` database) and once over DuckDB tables read from
``ci/ibis-testing-data/parquet``, both are executed, and the frames must agree.

Comparison: both frames are normalised (numbers to float64, decimals to float,
timestamps to naive microseconds), then sorted on every column unless the case
is ordered, and compared with a float tolerance.

Collation: the test database uses ``Latin1_General_100_BIN2_UTF8``, which is
case-sensitive and orders by code point, as DuckDB does. Unordered results are
sorted in Python, so server-side string ordering never decides a result; the
cases that do depend on collation (``*_case_*``, ``order_by_string``) state
it, and ``test_collation_is_binary`` fails first if the database is ever
loaded with a case-insensitive collation, instead of every string case
failing for an unexplained reason.

A case SQL Server answers wrongly is marked ``xfail(strict=True)`` with its
cause, so it fails loudly the day it starts to agree.
"""

from __future__ import annotations

import calendar
import datetime
import decimal
import math
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import attrs
import pandas as pd
import pytest

import xorq.api as xo
import xorq.vendor.ibis as ibis
from xorq.backends.mssql import Backend
from xorq.vendor.ibis.expr import types as ir
from xorq.vendor.ibis.expr.builders import LegacyWindowBuilder


pytestmark = pytest.mark.mssql

TABLES = (
    "functional_alltypes",
    "batting",
    "awards_players",
    "diamonds",
    "astronauts",
)


Tables = types.SimpleNamespace
Build = Callable[[Tables], ir.Table]


@pytest.fixture(scope="module")
def mssql_tables(con: Backend) -> Tables:
    return Tables(**{name: con.table(name) for name in TABLES})


@pytest.fixture(scope="module")
def duckdb_tables(parquet_dir: Path) -> Iterator[Tables]:
    ddb = xo.duckdb.connect()
    tables = {
        name: ddb.read_parquet(parquet_dir / f"{name}.parquet", table_name=name)
        for name in TABLES
    }
    yield Tables(**tables)
    ddb.disconnect()


# --- the corpus -------------------------------------------------------------


def _null_int(a: ir.Table) -> ir.IntegerColumn:
    """functional_alltypes.int_col with every third row NULL."""
    return ibis.ifelse(a.id % 3 == 0, ibis.null("int32"), a.int_col)


def _null_str(a: ir.Table) -> ir.StringColumn:
    """functional_alltypes.string_col with every third row NULL."""
    return ibis.ifelse(a.id % 3 == 0, ibis.null("string"), a.string_col)


def _null_bool(a: ir.Table) -> ir.BooleanColumn:
    """functional_alltypes.bool_col with every third row NULL."""
    return ibis.ifelse(a.id % 3 == 0, ibis.null("boolean"), a.bool_col)


def _mixed_case(a: ir.Table) -> ir.StringColumn:
    """'a' on even ids, 'A' on odd: one group only under a CI collation."""
    return ibis.ifelse(a.id % 2 == 0, "a", "A")


def _at(t: Tables) -> ir.Table:
    return t.functional_alltypes


def _sel(f: Callable[[ir.Table], ir.Value]) -> Build:
    """A per-row projection over functional_alltypes, keyed by id."""
    return lambda t: _at(t).select("id", v=f(_at(t)))


def _filt(f: Callable[[ir.Table], ir.BooleanValue]) -> Build:
    """The ids of functional_alltypes rows a predicate keeps."""
    return lambda t: _at(t).filter(f(_at(t))).select("id")


def _agg(**metrics: Callable[[ir.Table], ir.Scalar]) -> Build:
    return lambda t: _at(t).aggregate(**{k: f(_at(t)) for k, f in metrics.items()})


def _w(t: Tables) -> LegacyWindowBuilder:
    a = _at(t)
    return ibis.window(group_by=a.string_col, order_by=a.id)


@attrs.frozen
class Case:
    build: Build
    ordered: bool = False
    xfail: str | None = None


CASES = {
    # selections and projections
    "select_columns": Case(
        lambda t: _at(t).select("id", "int_col", "string_col", "double_col")
    ),
    "mutate_arithmetic": Case(
        lambda t: _at(t).select(
            "id",
            a=_at(t).int_col + _at(t).bigint_col,
            b=_at(t).double_col * 2 - 1,
            c=-_at(t).smallint_col,
        )
    ),
    "bool_column": Case(_sel(lambda a: a.bool_col)),
    "comparison_projected": Case(_sel(lambda a: a.int_col > 4)),
    "case_when": Case(
        _sel(
            lambda a: ibis.cases(
                (a.int_col < 3, "low"), (a.int_col < 7, "mid"), else_="high"
            )
        )
    ),
    # filters
    "filter_eq": Case(_filt(lambda a: a.int_col == 3)),
    "filter_and_or": Case(
        _filt(lambda a: ((a.int_col > 5) & a.bool_col) | (a.id < 10))
    ),
    "filter_isnull": Case(
        lambda t: t.batting.filter(t.batting.SF.isnull()).select("playerID", "yearID")
    ),
    "filter_notnull_count": Case(
        lambda t: t.batting.filter(t.batting.SF.notnull()).aggregate(
            n=lambda r: r.count()
        )
    ),
    "filter_isin": Case(_filt(lambda a: a.int_col.isin([1, 3, 5]))),
    "filter_notin": Case(_filt(lambda a: ~a.int_col.isin([1, 3, 5]))),
    "filter_notin_null_input": Case(_filt(lambda a: ~_null_int(a).isin([1, 3, 5]))),
    "filter_between": Case(_filt(lambda a: a.double_col.between(20, 50))),
    "filter_not_null_comparison": Case(_filt(lambda a: ~(_null_int(a) > 4))),
    "filter_ne_null_input": Case(_filt(lambda a: _null_int(a) != 4)),
    "filter_string_case_sensitive": Case(
        lambda t: t.diamonds.filter(t.diamonds.cut == "ideal").aggregate(
            n=lambda r: r.count()
        )
    ),
    "fill_null": Case(lambda t: t.batting.aggregate(s=t.batting.SF.fill_null(0).sum())),
    "coalesce": Case(_sel(lambda a: ibis.coalesce(_null_int(a), -1))),
    # strings
    "upper_lower": Case(
        lambda t: t.diamonds.select(u=t.diamonds.cut.upper(), lo=t.diamonds.cut.lower())
    ),
    "length": Case(
        lambda t: t.awards_players.select(v=t.awards_players.awardID.length())
    ),
    "length_trailing_space": Case(
        lambda t: t.diamonds.select(v=(t.diamonds.cut + "  ").length()),
    ),
    "length_null": Case(_sel(lambda a: _null_str(a).length())),
    "substr": Case(
        lambda t: t.awards_players.select(v=t.awards_players.awardID.substr(2, 5))
    ),
    "contains": Case(
        lambda t: t.awards_players.filter(
            t.awards_players.awardID.contains("Star")
        ).select("playerID", "yearID", "awardID"),
    ),
    "startswith_endswith": Case(
        lambda t: t.awards_players.select(
            s=t.awards_players.awardID.startswith("Most"),
            e=t.awards_players.awardID.endswith("Award"),
        )
    ),
    "concat_null": Case(_sel(lambda a: _null_str(a) + "x")),
    "strip": Case(_sel(lambda a: ("  " + a.string_col + "  ").strip())),
    "re_search": Case(
        lambda t: t.awards_players.filter(
            t.awards_players.awardID.re_search(r"^[A-Z]{2,}")
        ).select("playerID", "yearID", "awardID")
    ),
    "not_re_search_null_input": Case(_filt(lambda a: ~_null_str(a).re_search("[0-4]"))),
    "re_extract": Case(
        lambda t: t.awards_players.select(
            v=t.awards_players.awardID.re_extract(r"([A-Za-z]+) ([A-Za-z]+)", 2)
        )
    ),
    "re_replace": Case(
        lambda t: t.awards_players.select(
            v=t.awards_players.awardID.re_replace("[aeiou]", "_")
        )
    ),
    # numerics and casts
    "true_division_int": Case(_sel(lambda a: a.int_col / 2)),
    "floor_division_int": Case(_sel(lambda a: (a.int_col - 5) // 2)),
    "modulo_negative": Case(_sel(lambda a: (a.int_col - 5) % 3)),
    "round_half": Case(_sel(lambda a: (a.int_col + 0.5).round())),
    "round_to_int_past_int_max": Case(
        _sel(lambda a: (a.double_col * 1e8 - 0.5).round())
    ),
    "round_digits": Case(_sel(lambda a: (a.double_col / 7).round(2))),
    "ceil_floor_abs_sign": Case(
        lambda t: _at(t).select(
            "id",
            c=(_at(t).double_col / 3).ceil(),
            f=(_at(t).double_col / -3).floor(),
            ab=(_at(t).int_col - 5).abs(),
            sg=(_at(t).int_col - 5).sign(),
        )
    ),
    "sqrt_power_log_exp": Case(
        lambda t: _at(t).select(
            "id",
            r=_at(t).double_col.sqrt(),
            p=_at(t).int_col.pow(2),
            ln=(_at(t).double_col + 1).ln(),
            e=(_at(t).int_col / 10).exp(),
        )
    ),
    "decimal_literal": Case(
        _sel(lambda a: a.int_col + ibis.literal(decimal.Decimal("12.34")))
    ),
    "cast_decimal": Case(_sel(lambda a: (a.double_col / 3).cast("decimal(10, 2)"))),
    "cast_string": Case(_sel(lambda a: a.int_col.cast("string"))),
    "cast_decimal_to_string": Case(
        _sel(lambda a: (a.double_col / 3).cast("decimal(10, 2)").cast("string"))
    ),
    "cast_string_to_int": Case(_sel(lambda a: a.string_col.cast("int32") * 2)),
    # dates and times
    "extract_date_parts": Case(
        lambda t: _at(t).select(
            "id",
            y=_at(t).timestamp_col.year(),
            m=_at(t).timestamp_col.month(),
            d=_at(t).timestamp_col.day(),
            doy=_at(t).timestamp_col.day_of_year(),
        )
    ),
    "extract_time_parts": Case(
        lambda t: _at(t).select(
            "id",
            h=_at(t).timestamp_col.hour(),
            mi=_at(t).timestamp_col.minute(),
            s=_at(t).timestamp_col.second(),
            ms=_at(t).timestamp_col.millisecond(),
        )
    ),
    "day_of_week": Case(_sel(lambda a: a.timestamp_col.day_of_week.index())),
    "day_of_week_name": Case(_sel(lambda a: a.timestamp_col.day_of_week.full_name())),
    "truncate_month": Case(_sel(lambda a: a.timestamp_col.truncate("M"))),
    "truncate_hour": Case(_sel(lambda a: a.timestamp_col.truncate("h"))),
    "epoch_seconds": Case(_sel(lambda a: a.timestamp_col.epoch_seconds())),
    "lpad_rpad_trailing_space": Case(
        lambda t: t.diamonds.select(
            l=(t.diamonds.cut + "  ").lpad(9, "*"),
            r=(t.diamonds.cut + "  ").rpad(9, "*"),
        )
    ),
    "truncate_week": Case(
        lambda t: _at(t).select(
            "id",
            w=_at(t).timestamp_col.truncate("W"),
            dw=_at(t).timestamp_col.date().truncate("W"),
        )
    ),
    "timestamp_to_date": Case(_sel(lambda a: a.timestamp_col.date())),
    "timestamp_plus_interval": Case(
        _sel(lambda a: a.timestamp_col + ibis.interval(days=3))
    ),
    "timestamp_precision": Case(_sel(lambda a: a.timestamp_col)),
    # aggregates
    "count_and_distinct": Case(
        lambda t: t.batting.aggregate(
            n=t.batting.count(),
            teams=t.batting.teamID.nunique(),
            sf=t.batting.SF.count(),
        )
    ),
    "sum_mean_min_max": Case(
        _agg(
            s=lambda a: a.bigint_col.sum(),
            m=lambda a: a.double_col.mean(),
            lo=lambda a: a.float_col.min(),
            hi=lambda a: a.timestamp_col.max(),
        )
    ),
    "mean_of_int": Case(
        _agg(
            m=lambda a: a.int_col.mean(),
            n=lambda a: a.tinyint_col.mean(),
            b=lambda a: a.bool_col.mean(),
        ),
    ),
    "grouped_mean_nullable_int": Case(
        lambda t: t.batting.group_by("lgID").aggregate(sf=t.batting.SF.mean()),
    ),
    "std_var": Case(
        _agg(s=lambda a: a.double_col.std(), v=lambda a: a.int_col.var(how="pop"))
    ),
    "sum_int32_past_int_max": Case(
        # an int32 column of 2e9s: ibis types the sum int64, SQL Server's
        # SUM(INT) is INT and overflows at 2**31 - 1
        lambda t: (
            _at(t)
            .group_by("string_col")
            .aggregate(
                s=ibis.ifelse(
                    _at(t).id >= 0, ibis.literal(2_000_000_000, "int32"), _at(t).int_col
                ).sum(),
                w=_at(t).int_col.sum(where=_at(t).bool_col),
            )
        )
    ),
    "bool_value_exprs": Case(
        lambda t: _at(t).select(
            "id",
            nb=_null_bool(_at(t)),
            fn=_null_bool(_at(t)).fill_null(False),
            co=ibis.coalesce(_null_bool(_at(t)), _at(t).int_col > 4),
            cs=ibis.cases(
                (_at(t).int_col > 5, _null_bool(_at(t))), else_=_at(t).int_col < 2
            ),
            nl=ibis.literal(None, "boolean"),
            eq=_null_bool(_at(t)) == (_at(t).int_col > 4),
        )
    ),
    "filter_bool_value": Case(_filt(lambda a: _null_bool(a).fill_null(True))),
    "group_by_predicate": Case(
        lambda t: (
            _at(t)
            .group_by(p=_at(t).int_col > 4)
            .aggregate(n=lambda r: r.count(), s=lambda r: r.double_col.sum())
        )
    ),
    "bool_reductions_null_input": Case(
        lambda t: (
            _at(t)
            .group_by("string_col")
            .aggregate(
                mx=_null_bool(_at(t)).max(),
                mn=_null_bool(_at(t)).min(),
                m=_null_bool(_at(t)).mean(),
                s=_null_bool(_at(t)).sum(),
                a=_null_bool(_at(t)).arbitrary().notnull(),
            )
        )
    ),
    "order_by_predicate": Case(
        lambda t: (
            _at(t)
            .filter(_at(t).id < 20)
            .order_by([(_at(t).int_col > 4).desc(), "id"])
            .select("id")
        ),
        ordered=True,
    ),
    "any_all_null_input": Case(
        # each string_col group is one int_col value plus NULLs, so all() of
        # [True, NULL] must be True: NULL inputs are ignored, not read as False
        lambda t: (
            _at(t)
            .group_by("string_col")
            .aggregate(
                a=(_null_int(_at(t)) > 4).any(),
                l=(_null_int(_at(t)) > 4).all(),
                n=(_null_int(_at(t)) > 4).all(where=_at(t).id % 3 == 0),
            )
        )
    ),
    "any_all_window": Case(
        lambda t: _at(t).select(
            "id",
            a=(_null_int(_at(t)) > 4).any().over(group_by=_at(t).string_col),
            l=(_null_int(_at(t)) > 4).all().over(group_by=_at(t).string_col),
        )
    ),
    "grouped_aggregate": Case(
        lambda t: t.batting.group_by("lgID").aggregate(
            n=t.batting.count(),
            hr=t.batting.HR.sum(),
            sf=t.batting.SF.sum(),
            g=t.batting.G.max(),
        )
    ),
    "grouped_having": Case(
        lambda t: (
            t.batting.group_by("teamID")
            .aggregate(n=t.batting.count())
            .filter(lambda r: r.n > 3000)
        )
    ),
    "grouped_string_case": Case(
        lambda t: _at(t).group_by(k=_mixed_case(_at(t))).aggregate(n=_at(t).count())
    ),
    "grouped_upper_string": Case(
        lambda t: t.diamonds.group_by(c=t.diamonds.color.lower()).aggregate(
            p=t.diamonds.price.sum(), x=t.diamonds.x.mean()
        )
    ),
    "sum_where": Case(
        _agg(
            s=lambda a: a.int_col.sum(where=a.bool_col),
            n=lambda a: a.id.count(where=a.int_col > 5),
        )
    ),
    # windows
    "row_number": Case(lambda t: _at(t).select("id", v=ibis.row_number().over(_w(t)))),
    "rank_dense_rank": Case(
        lambda t: _at(t).select(
            "id",
            r=ibis.rank().over(ibis.window(order_by=_at(t).int_col)),
            d=ibis.dense_rank().over(ibis.window(order_by=_at(t).int_col)),
        ),
    ),
    "lag_lead": Case(
        lambda t: _at(t).select(
            "id",
            lg=_at(t).int_col.lag().over(_w(t)),
            ld=_at(t).int_col.lead(2).over(_w(t)),
        )
    ),
    "cumulative_sum": Case(
        lambda t: _at(t).select(
            "id",
            v=_at(t).int_col.cumsum(group_by=_at(t).string_col, order_by=_at(t).id),
        )
    ),
    "partition_mean": Case(
        lambda t: _at(t).select(
            "id", v=_at(t).double_col.mean().over(ibis.window(group_by=_at(t).month))
        )
    ),
    "rank_nulls_order": Case(
        lambda t: t.batting.filter(t.batting.yearID == 2015).select(
            "playerID", "stint", v=ibis.rank().over(ibis.window(order_by=t.batting.SF))
        ),
    ),
    "row_number_nulls_order": Case(
        # ibis puts NULLs last; SQL Server sorts them first unless told
        lambda t: t.batting.filter(t.batting.yearID == 2015).select(
            "playerID",
            "stint",
            v=ibis.row_number().over(
                ibis.window(
                    order_by=[t.batting.SF, t.batting.playerID, t.batting.stint]
                )
            ),
        )
    ),
    # joins
    "inner_join": Case(
        lambda t: (
            t.batting.filter(t.batting.yearID == 2015)
            .join(t.awards_players, ["playerID", "yearID", "lgID"])
            .select("playerID", "yearID", "stint", "awardID", "HR")
        )
    ),
    "left_join": Case(
        lambda t: (
            t.batting.filter(t.batting.yearID == 2015)
            .left_join(
                t.awards_players.filter(t.awards_players.awardID == "Silver Slugger"),
                ["playerID", "yearID"],
            )
            .select("playerID", "stint", "awardID")
        )
    ),
    "anti_join": Case(
        lambda t: t.awards_players.anti_join(
            t.batting.filter(t.batting.yearID > 1950), "playerID"
        ).select("playerID", "awardID", "yearID")
    ),
    "semi_join": Case(
        lambda t: t.awards_players.semi_join(
            t.batting.filter(t.batting.HR > 50), "playerID"
        ).select("playerID", "awardID", "yearID")
    ),
    "join_aggregate": Case(
        lambda t: (
            t.batting.join(t.awards_players, ["playerID", "yearID"])
            .group_by("awardID")
            .aggregate(hr=lambda r: r.HR.sum(), n=lambda r: r.count())
        )
    ),
    # order, limit, offset
    "order_limit": Case(
        lambda t: (
            _at(t)
            .order_by(ibis.desc("double_col"), "id")
            .select("id", "double_col")
            .limit(10)
        ),
        ordered=True,
    ),
    "order_limit_offset": Case(
        lambda t: _at(t).order_by("id").select("id").limit(5, offset=100), ordered=True
    ),
    "order_nullable_asc": Case(
        lambda t: (
            t.batting.filter(t.batting.yearID == 2015)
            .order_by("SF", "playerID", "stint")
            .select("SF", "playerID", "stint")
            .limit(5)
        ),
        ordered=True,
    ),
    "order_by_string": Case(
        # code-point order (BIN2): 'A' sorts before 'a'
        lambda t: (
            _at(t)
            .select(k=_mixed_case(_at(t)) + _at(t).string_col)
            .distinct()
            .order_by("k")
        ),
        ordered=True,
    ),
    # set operations and distinct
    "union_distinct": Case(
        lambda t: ibis.union(
            _at(t).select(v=_at(t).int_col.cast("int64")),
            _at(t).select(v=_at(t).int_col.cast("int64") + 5),
            distinct=True,
        )
    ),
    "union_all": Case(
        lambda t: ibis.union(
            t.diamonds.select("cut")
            .limit(0)
            .union(t.diamonds.filter(t.diamonds.price > 18000).select("cut")),
            t.diamonds.filter(t.diamonds.price < 330).select("cut"),
            distinct=False,
        )
    ),
    "intersect_difference": Case(
        lambda t: ibis.union(
            ibis.intersect(
                t.batting.filter(t.batting.yearID == 2014).select("playerID"),
                t.batting.filter(t.batting.yearID == 2015).select("playerID"),
            )
            .aggregate(n=lambda r: r.count())
            .mutate(k=ibis.literal("i")),
            ibis.difference(
                t.batting.filter(t.batting.yearID == 2014).select("playerID"),
                t.batting.filter(t.batting.yearID == 2015).select("playerID"),
            )
            .aggregate(n=lambda r: r.count())
            .mutate(k=ibis.literal("d")),
        )
    ),
    "distinct": Case(lambda t: t.diamonds.select("cut", "color").distinct()),
    "distinct_case": Case(lambda t: _at(t).select(k=_mixed_case(_at(t))).distinct()),
}


# --- comparison -------------------------------------------------------------


def _normalise_column(s: pd.Series) -> pd.Series:
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        s = s.dt.tz_convert(None)
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        return s.astype("datetime64[us]")
    if pd.api.types.is_bool_dtype(s.dtype) or pd.api.types.is_numeric_dtype(s.dtype):
        return s.astype("float64")
    values = s.dropna()
    if len(values) and all(isinstance(v, decimal.Decimal) for v in values):
        return s.map(lambda v: None if v is None else float(v)).astype("float64")
    if len(values) and all(
        isinstance(v, datetime.date | datetime.datetime) for v in values
    ):
        return pd.to_datetime(s).astype("datetime64[us]")
    if len(values) and all(isinstance(v, bool) for v in values):
        return s.astype("float64")
    return s.astype(object).where(s.notna(), None)


def _normalise(df: pd.DataFrame, ordered: bool) -> pd.DataFrame:
    df = df.reset_index(drop=True).apply(_normalise_column)
    if not ordered and len(df.columns):
        df = df.sort_values(list(df.columns), na_position="last", key=_sort_key)
    return df.reset_index(drop=True)


def _sort_key(s: pd.Series) -> pd.Series:
    # strings sort by code point in Python, the BIN2 order, whatever the server
    return s if s.dtype != object else s.map(lambda v: (v is None, v or ""))


@pytest.fixture(scope="module")
def run_both(
    mssql_tables: Tables, duckdb_tables: Tables
) -> Callable[[Case], tuple[pd.DataFrame, pd.DataFrame]]:
    def run(case: Case) -> tuple[pd.DataFrame, pd.DataFrame]:
        actual = case.build(mssql_tables).execute()
        expected = case.build(duckdb_tables).execute()
        return (
            _normalise(actual, case.ordered),
            _normalise(expected, case.ordered),
        )

    return run


def _params() -> Iterator[pytest.param]:
    for name, case in CASES.items():
        marks = (
            [pytest.mark.xfail(strict=True, reason=case.xfail)] if case.xfail else []
        )
        yield pytest.param(case, id=name, marks=marks)


@pytest.mark.parametrize("case", _params())
def test_differential(
    case: Case, run_both: Callable[[Case], tuple[pd.DataFrame, pd.DataFrame]]
) -> None:
    actual, expected = run_both(case)
    pd.testing.assert_frame_equal(
        actual, expected, check_dtype=False, rtol=1e-5, atol=1e-8
    )


def test_collation_is_binary(con: Backend) -> None:
    """The string cases assume the database's case-sensitive BIN2 collation."""
    [(collation,)] = (
        con.sql(
            "SELECT CAST(DATABASEPROPERTYEX(DB_NAME(), 'Collation') AS NVARCHAR(128)) AS c"
        )
        .execute()
        .itertuples(index=False)
    )
    assert collation.endswith("_BIN2") or "_BIN2_" in collation, collation


def test_round_to_int_out_of_range_is_a_server_error(con: Backend) -> None:
    """round() of a float is int64: it compiles to CAST(ROUND(x, 0) AS
    BIGINT), so a value outside BIGINT fails on the server with an overflow
    error rather than as a float the client cannot convert."""
    t = con.table("functional_alltypes")
    with pytest.raises(Exception, match="data type bigint"):
        t.limit(1).select(v=(t.double_col + 1e300).round()).execute()


def test_epoch_seconds_past_2038(con: Backend) -> None:
    """DATEDIFF returns INT and overflows on 2038-01-19; DATEDIFF_BIG does
    not. ibis types epoch_seconds int32 (on every backend), so a later
    value is only representable once cast to int64."""
    t = con.table("functional_alltypes")
    later = ibis.timestamp("2039-06-02 23:59:59").epoch_seconds().cast("int64")
    [value] = t.limit(1).select(v=later).execute().v.tolist()
    assert value == 2190671999


@pytest.mark.parametrize("datefirst", [7, 1, 3, 6])
def test_week_parts_ignore_datefirst(con: Backend, datefirst: int) -> None:
    """day_of_week and truncate("W") are Monday-based under any SET DATEFIRST
    (a login's language sets it: us_english is 7, most others 1)."""
    t = con.table("functional_alltypes")
    expr = (
        t.filter(t.id < 40)
        .order_by("id")
        .select(
            "timestamp_col",
            dow=t.timestamp_col.day_of_week.index(),
            name=t.timestamp_col.day_of_week.full_name(),
            week=t.timestamp_col.truncate("W"),
        )
    )
    with con.con.cursor() as cur:
        cur.execute(f"SET DATEFIRST {datefirst}; {con.compile(expr)}")
        rows = cur.fetchall()
    assert len(rows) == 40
    for ts, dow, name, week in rows:
        assert dow == ts.weekday(), (ts, dow)
        assert name == calendar.day_name[ts.weekday()], (ts, name)
        assert week.replace(tzinfo=None) == datetime.datetime.combine(
            ts.date() - datetime.timedelta(days=ts.weekday()), datetime.time()
        ), (ts, week)


# --- documented differences ---------------------------------------------------
#
# Where SQL Server's own semantics differ from DuckDB's and xorq passes them
# through rather than emulating DuckDB, the test asserts the SQL Server result
# explicitly, so a change in either direction fails here.


def test_trailing_space_equality_is_padded(
    mssql_tables: Tables, duckdb_tables: Tables
) -> None:
    """Documented difference: string ``=`` ignores trailing blanks.

    SQL Server pads the shorter operand of a string comparison with blanks
    before comparing (the SQL-92 rule), under every collation including BIN2,
    so ``cut == "Ideal "`` matches the rows whose ``cut`` is ``"Ideal"``.
    DuckDB compares exactly and matches none.
    """

    def count(t: Tables, value: str) -> int:
        return int(t.diamonds.filter(t.diamonds.cut == value).count().execute())

    ideal = count(duckdb_tables, "Ideal")
    assert ideal > 0
    assert count(mssql_tables, "Ideal ") == count(mssql_tables, "Ideal") == ideal
    assert count(duckdb_tables, "Ideal ") == 0


def test_cast_float_to_int_truncates(
    mssql_tables: Tables, duckdb_tables: Tables
) -> None:
    """Documented difference: casting a float to an integer truncates.

    SQL Server's ``CAST(float AS BIGINT)`` truncates toward zero (60.6 -> 60,
    -60.6 -> -60); DuckDB rounds (60.6 -> 61). Round explicitly first,
    ``x.round().cast("int64")``, for the same result on both.
    """

    def run(t: Tables) -> pd.DataFrame:
        a = _at(t)
        return (
            a.select(
                "id",
                "double_col",
                pos=a.double_col.cast("int64"),
                neg=(-a.double_col).cast("int64"),
            )
            .execute()
            .sort_values("id")
            .reset_index(drop=True)
        )

    got = run(mssql_tables)
    assert (got.double_col % 1 != 0).any()
    assert got.pos.tolist() == got.double_col.map(math.trunc).tolist()
    assert got.neg.tolist() == (-got.double_col).map(math.trunc).tolist()
    # the reason this is not a differential case: DuckDB does not truncate
    duck = run(duckdb_tables)
    assert (duck.pos != duck.double_col.map(math.trunc)).any()


def test_float_to_string_is_round_trip_text(con: Backend) -> None:
    """Documented difference: a float cast to a string is .NET round-trip
    text, ``FORMAT(x, 'R')``.

    The value survives (``float(text) == x``), but the spelling is not
    DuckDB's: an integral float has no ``.0`` (0.0 -> ``'0'``), the exponent
    is upper case with a sign (``'1E+300'``, ``'1E-07'``), and a value may
    take 17 significant digits where the shortest round trip takes fewer
    (pi -> ``'3.1415926535897931'``). A plain CAST would keep 6 significant
    digits, so xorq does not emit it.
    """
    values = [0.0, 10.1, -2.5, math.pi, 1e300, 1e-7, 123456789.125, 1e10 + 0.5]
    t = con.table("functional_alltypes").limit(1)
    got = (
        t.select(
            **{
                f"v{i}": ibis.literal(v, "float64").cast("string")
                for i, v in enumerate(values)
            }
        )
        .execute()
        .iloc[0]
        .tolist()
    )
    assert [float(text) for text in got] == values
    assert got[0] == "0"
    assert got[1] == "10.1"
    assert got[3] == "3.1415926535897931"
    assert got[4] == "1E+300"
    assert got[5] == "1E-07"
