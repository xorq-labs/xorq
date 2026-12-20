"""Live checks of compiler and type-mapper behaviour against SQL Server 2025.

The compile-only side of each is in ``python/xorq/tests/test_mssql_dialect.py``;
these assert what the engine does with that SQL.
"""

from __future__ import annotations

import datetime
import decimal
from collections.abc import Callable

import pyarrow as pa
import pytest

import xorq.api as xo
import xorq.vendor.ibis.expr.datatypes as dt
import xorq.vendor.ibis.expr.types as ir
from xorq.backends.mssql import Backend


@pytest.fixture
def nullable_table(con: Backend, temp_table: str) -> str:
    con.raw_sql(
        f"CREATE TABLE [{temp_table}] (id BIGINT, flag BIT, grp VARCHAR(10), "
        "s VARCHAR(50), x FLOAT)"
    )
    con.raw_sql(
        f"INSERT INTO [{temp_table}] VALUES "
        "(1, 1, 'a', 'abc', 1.5), (2, 0, 'b', 'xyz', -2.0), "
        "(3, NULL, NULL, NULL, NULL)"
    )
    return temp_table


def test_decimal_literal_keeps_its_scale(con: Backend, alltypes: ir.Table) -> None:
    """Bare NUMERIC is NUMERIC(18, 0): 12.34 used to come back as 12."""
    expr = alltypes.select(
        a=xo.literal(decimal.Decimal("12.34")),
        b=xo.literal(decimal.Decimal("0.001")),
        c=xo.literal(decimal.Decimal("12.34")) * 2,
    ).limit(1)
    row = expr.to_pyarrow().to_pylist()[0]
    assert row["a"] == decimal.Decimal("12.34")
    assert row["b"] == decimal.Decimal("0.001")
    assert row["c"] == decimal.Decimal("24.68")


@pytest.mark.parametrize(
    "predicate",
    [
        pytest.param(lambda t: ~t.flag, id="column"),
        pytest.param(lambda t: ~t.grp.isin(["a"]), id="isin"),
        pytest.param(lambda t: ~t.s.re_search("^a"), id="regex"),
        pytest.param(lambda t: ~((t.x > 0) & t.flag), id="conjunction"),
    ],
)
def test_negation_drops_null_input(
    con: Backend,
    nullable_table: str,
    predicate: Callable[[ir.Table], ir.BooleanValue],
) -> None:
    """NOT over a NULL input is NULL, so a filter drops the row; it used to
    compile to IIF(pred, 1, 0) = 0, which kept it."""
    t = con.table(nullable_table)
    ids = t.filter(predicate(t)).select("id").to_pyarrow()["id"].to_pylist()
    assert sorted(ids) == [2]


def test_boolean_projection_is_null_on_null_input(
    con: Backend, nullable_table: str
) -> None:
    t = con.table(nullable_table)
    expr = t.select("id", f=t.flag, n=~t.flag, g=t.x > 0).order_by("id")
    rows = expr.to_pyarrow().to_pylist()
    assert rows == [
        {"id": 1, "f": True, "n": False, "g": True},
        {"id": 2, "f": False, "n": True, "g": False},
        {"id": 3, "f": None, "n": None, "g": None},
    ]


def test_regex_ops(con: Backend, nullable_table: str) -> None:
    t = con.table(nullable_table)
    expr = t.select(
        "id",
        found=t.s.re_search(r"\d|b"),
        ext=t.s.re_extract(r"([a-z])([a-z])", 2),
        rep=t.s.re_replace(r"[ay]", "_"),
    ).order_by("id")
    rows = expr.to_pyarrow().to_pylist()
    assert rows == [
        {"id": 1, "found": True, "ext": "b", "rep": "_bc"},
        {"id": 2, "found": False, "ext": "y", "rep": "x_z"},
        {"id": 3, "found": None, "ext": None, "rep": None},
    ]


def test_json_vector_and_datetime2_round_trip(con: Backend, temp_table: str) -> None:
    """json and vector arrive from the driver as varchar(max) text; the
    schema comes from the catalog and vectors are parsed after the fetch."""
    con.raw_sql(
        f"CREATE TABLE [{temp_table}] (id BIGINT, j JSON, v VECTOR(3), "
        "d2 DATETIME2(3), sd SMALLDATETIME)"
    )
    con.raw_sql(
        f"INSERT INTO [{temp_table}] VALUES "
        """(1, '{"a":1}', '[1,2.5,-3]', '2020-01-02 03:04:05.123', '2020-01-02 03:04'), """
        "(2, NULL, NULL, NULL, NULL)"
    )
    t = con.table(temp_table)
    assert t.schema() == xo.schema(
        {
            "id": dt.int64,
            "j": dt.json,
            "v": dt.Array(dt.float32),
            "d2": dt.Timestamp(scale=3),
            "sd": dt.Timestamp(scale=0),
        }
    )
    table = t.order_by("id").to_pyarrow()
    assert table.schema.field("v").type == pa.list_(pa.float32())
    assert table.to_pylist() == [
        {
            "id": 1,
            "j": '{"a":1}',
            "v": [1.0, 2.5, -3.0],
            "d2": datetime.datetime(2020, 1, 2, 3, 4, 5, 123000),
            "sd": datetime.datetime(2020, 1, 2, 3, 4),
        },
        {"id": 2, "j": None, "v": None, "d2": None, "sd": None},
    ]
    df = t.order_by("id").execute()
    assert list(df["v"][0]) == [1.0, 2.5, -3.0]


def test_naive_datetimes_read_naive_and_offsets_read_as_utc(
    con: Backend, temp_table: str
) -> None:
    """The driver tags datetime/datetime2/smalldatetime tz=UTC and truncates
    to microseconds; the schema says naive and at most scale 6, and the
    values come back naive and unshifted. datetimeoffset arrives as its UTC
    instant (the offset is lost), which Timestamp(timezone='UTC') states."""
    con.raw_sql(
        f"CREATE TABLE [{temp_table}] (id BIGINT, dt DATETIME, d7 DATETIME2(7), "
        "sd SMALLDATETIME, dto DATETIMEOFFSET(7))"
    )
    con.raw_sql(
        f"INSERT INTO [{temp_table}] VALUES (1, '2020-01-02 03:04:05.997', "
        "'2020-01-02 03:04:05.1234567', '2020-01-02 03:04', "
        "'2020-01-02 03:04:05.1234567 +05:30')"
    )
    t = con.table(temp_table)
    assert t.schema() == xo.schema(
        {
            "id": dt.int64,
            "dt": dt.Timestamp(scale=3),
            "d7": dt.Timestamp(scale=6),
            "sd": dt.Timestamp(scale=0),
            "dto": dt.Timestamp(timezone="UTC", scale=6),
        }
    )
    row = t.to_pyarrow().to_pylist()[0]
    assert row["dt"] == datetime.datetime(2020, 1, 2, 3, 4, 5, 997000)
    assert row["d7"] == datetime.datetime(2020, 1, 2, 3, 4, 5, 123456)
    assert row["sd"] == datetime.datetime(2020, 1, 2, 3, 4)
    assert row["dto"] == datetime.datetime(
        2020, 1, 1, 21, 34, 5, 123456, tzinfo=datetime.timezone.utc
    )
    df = t.execute()
    assert df["d7"].dt.tz is None
    assert str(df["dto"].dt.tz) == "UTC"


def test_hierarchyid_reads_as_string(con: Backend, temp_table: str) -> None:
    con.raw_sql(f"CREATE TABLE [{temp_table}] (id BIGINT, h HIERARCHYID)")
    con.raw_sql(f"INSERT INTO [{temp_table}] VALUES (1, '/1/2/')")
    t = con.table(temp_table)
    assert t.schema()["h"] == dt.string
    assert t.to_pyarrow().to_pylist() == [{"id": 1, "h": "/1/2/"}]


def test_contains_an_empty_needle(con: Backend, temp_table: str) -> None:
    """Every non-NULL string contains "" (CHARINDEX alone said no), a blank
    needle is not empty, and contains on NULL stays NULL."""
    t = con.create_table(
        temp_table,
        pa.table(
            {
                "id": [1, 2, 3, 4, 5],
                "s": ["ab", "", "x y", None, "ab"],
                "n": ["", "", " ", "", "zz"],
            }
        ),
    )
    result = (
        t.select("id", empty=t.s.contains(""), column=t.s.contains(t.n))
        .order_by("id")
        .to_pyarrow()
    )
    assert result.column("empty").to_pylist() == [True, True, True, None, True]
    assert result.column("column").to_pylist() == [True, True, True, None, False]
    assert t.filter(t.s.contains("")).count().execute() == 4
