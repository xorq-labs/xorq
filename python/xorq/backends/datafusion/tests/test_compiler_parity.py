"""Rules the xorq_datafusion compiler has that this backend's compiler shares."""

import decimal
import math
import uuid

import pyarrow as pa
import pytest
from pytest import param

import xorq.api as xo
import xorq.common.exceptions as com
import xorq.vendor.ibis.expr.datatypes as dt


@pytest.fixture
def df_con():
    return xo.datafusion.connect()


def test_random_uuid(df_con):
    t = df_con.create_table("u", {"a": [1, 2, 3]})
    result = t.select(u=xo.uuid()).execute()
    assert len({uuid.UUID(str(v)) for v in result.u}) == 3


@pytest.mark.parametrize(
    ("order_by", "expected"),
    [
        param(lambda t: t.k, {1: "a,c", 2: "b,d"}, id="asc"),
        param(lambda t: t.k.desc(), {1: "c,a", 2: "d,b"}, id="desc"),
        param(lambda t: t.n, {1: "c,a", 2: "d,b"}, id="other_column"),
    ],
)
def test_group_concat_order_by(df_con, order_by, expected):
    t = df_con.create_table(
        "g", {"g": [1, 1, 2, 2], "k": ["a", "c", "d", "b"], "n": [2, 1, 1, 2]}
    )
    expr = t.group_by("g").aggregate(c=t.k.group_concat(",", order_by=order_by(t)))
    result = expr.execute()
    assert dict(zip(result.g, result.c)) == expected


def test_group_concat_order_by_with_where(df_con):
    t = df_con.create_table("w", {"k": ["a", "c", "b", "z"]})
    expr = t.k.group_concat(",", where=t.k != "z", order_by=t.k.desc())
    assert expr.execute() == "c,b,a"


def test_group_concat_order_by_window_raises(df_con):
    # DataFusion rejects an aggregate ORDER BY inside OVER (...)
    t = df_con.create_table("o", {"g": [1, 1], "k": ["a", "c"], "n": [2, 1]})
    expr = t.mutate(c=t.k.group_concat(",", order_by=t.n).over(group_by="g"))
    with pytest.raises(com.UnsupportedOperationError):
        expr.execute()


def test_group_concat_window_without_order_by(df_con):
    t = df_con.create_table("v", {"g": [1, 1, 2], "k": ["a", "c", "b"]})
    result = t.mutate(c=t.k.group_concat(",").over(group_by="g")).execute()
    assert sorted(result[result.g == 1].c.iloc[0].split(",")) == ["a", "c"]
    assert result[result.g == 2].c.iloc[0] == "b"


def test_integer_mod_by_zero_column_is_null(df_con):
    t = df_con.create_table("m", {"x": [5, 7, 9], "z": [0, 2, 0]})
    result = t.select(r=t.x % t.z).execute()
    assert result.r.isna().tolist() == [True, False, True]
    assert result.r.tolist()[1] == 1


def test_mod_by_zero_guard_keeps_a_narrow_divisor_type(df_con):
    # SQL CAST spells int8 as SMALLINT, and NULLIF would widen the divisor to it
    t = df_con.create_table(
        "mod_i8",
        pa.table(
            {
                "x": pa.array([100, 5], type=pa.int8()),
                "z": pa.array([7, 0], type=pa.int8()),
            }
        ),
    )
    expr = t.select(r=t.x % t.z)
    assert "ARROW_CAST(0, 'Int8')" in str(df_con.compile(expr))
    result = expr.to_pyarrow()
    assert result.schema.field("r").type == pa.int8()
    assert result.column("r").to_pylist() == [2, None]


@pytest.mark.parametrize(
    "divisor", [param(dt.int32, id="int32"), param(dt.int64, id="int64")]
)
def test_mod_by_zero_guard_casts_a_sql_spelled_divisor_type(df_con, divisor):
    t = df_con.create_table("mod_i", {"x": [5, 7], "z": [0, 2]})
    expr = t.select(r=t.x % t.z.cast(divisor))
    sql = str(df_con.compile(expr))
    assert "NULLIF" in sql and "ARROW_CAST" not in sql
    assert expr.execute().r.isna().tolist() == [True, False]


def test_mod_guard_spares_floats_and_nonzero_literals(df_con):
    t = df_con.create_table("f", {"f": [5.0, 7.0], "z": [0.0, 2.0], "x": [5, 7]})
    # a float modulus by zero stays NaN; a NULL would read None here
    floats = t.select(r=t.f % t.z).to_pyarrow().column("r").to_pylist()
    assert math.isnan(floats[0]) and floats[1] == 1.0
    # a non-zero literal divisor cannot be zero, so it gets no NULLIF
    sql = str(df_con.compile(t.select(r=t.x % 3)))
    assert "NULLIF" not in sql.upper()


def test_decimal_mod_by_zero_column_is_null(df_con):
    t = df_con.create_table(
        "mod_dec",
        pa.table(
            {
                "d": pa.array(
                    [decimal.Decimal("5.25"), decimal.Decimal("7.50")],
                    type=pa.decimal128(10, 2),
                ),
                "zd": pa.array(
                    [decimal.Decimal(0), decimal.Decimal(2)],
                    type=pa.decimal128(10, 2),
                ),
            }
        ),
    )
    result = t.select(r=t.d % t.zd).execute()
    assert result.r.isna().tolist() == [True, False]
    assert result.r.tolist()[1] == decimal.Decimal("1.50")
