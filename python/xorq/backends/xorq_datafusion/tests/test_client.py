import datetime
import decimal

import pandas as pd
import pyarrow as pa
import pytest
from pytest import param
from xorq_datafusion import TeeTableProvider

import xorq.api as xo
from xorq.tests.util import (
    assert_frame_equal,
)
from xorq.vendor import ibis


def test_register_record_batch_reader(alltypes_df):
    con = xo.connect()
    t = con.register(alltypes_df, "alltypes")
    record_batch_reader = t.to_pyarrow_batches()
    t2 = con.register(record_batch_reader, "t2")
    actual = xo.execute(t2)

    assert isinstance(record_batch_reader, pa.RecordBatchReader)
    assert_frame_equal(actual, alltypes_df)


def test_register_expr(alltypes_df):
    con = xo.connect()
    t = con.register(alltypes_df, "alltypes")
    t2 = con.register(t, "alltypes2")
    actual = xo.execute(t2)
    assert_frame_equal(actual, alltypes_df)


def test_execute_nonnull():
    schema = pa.schema((pa.field("x", pa.int64(), nullable=False),))
    tab = pa.table({"x": [1, 2, 3]}, schema=schema)
    con = xo.connect()
    t = con.register(tab, "my_table")
    xo.execute(t)


def test_register_record_batch_reader_with_filter(alltypes, alltypes_df):
    con = xo.connect()
    t = con.register(alltypes_df, "alltypes")
    record_batch_reader = t.to_pyarrow_batches()
    t2 = con.register(record_batch_reader, "t2")
    cols_a = [ca for ca in alltypes.columns.copy() if ca != "timestamp_col"]
    expr = t2.filter((t2.id >= 5200) & (t2.id <= 5210))[cols_a]
    xo.execute(expr)


def test_create_table(con):
    con.create_table("UPPERCASE", schema=ibis.schema({"A": "int"}))
    con.create_table("name", pd.DataFrame({"a": [1]}))


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        param(
            {"schema": ibis.schema({"a": "!int64", "b": "string"})},
            ibis.schema({"a": "!int64", "b": "string"}),
            id="schema",
        ),
        param(
            {"obj": pa.table({"a": pa.array([], pa.int64())})},
            ibis.schema({"a": "int64"}),
            id="empty-pyarrow",
        ),
        param(
            {
                "obj": pd.DataFrame(
                    {
                        "k": pd.Series([], dtype="int64"),
                        "v": pd.Series([], dtype="float64"),
                    }
                )
            },
            ibis.schema({"k": "int64", "v": "float64"}),
            id="empty-pandas",
        ),
    ],
)
def test_create_empty_table(kwargs: dict, expected: ibis.Schema) -> None:
    t = xo.connect().create_table("t", **kwargs)

    assert t.schema() == expected
    assert t.count().execute() == 0


@pytest.mark.parametrize(
    "dtype",
    ["timestamp('UTC', 6)", "int8", "struct<a: int64>", "!int64", "largestring"],
)
def test_create_table_from_schema_keeps_types(dtype):
    con = xo.connect()
    schema = ibis.schema({"c": dtype})

    assert con.create_table("t", schema=schema).schema() == schema


def test_create_table_from_schema_adds_only_that_table():
    con = xo.connect()
    before = set(con.list_tables())
    con.create_table("t", schema=ibis.schema({"a": "int64"}))

    assert set(con.list_tables()) - before == {"t"}


def test_create_table_from_schema_overwrite():
    con = xo.connect()
    con.create_table("t", schema=ibis.schema({"a": "int64"}))
    t = con.create_table("t", schema=ibis.schema({"b": "string"}), overwrite=True)

    assert t.schema() == ibis.schema({"b": "string"})
    with pytest.raises(ValueError, match="already exists"):
        con.create_table("t", schema=ibis.schema({"b": "string"}))


def test_create_table_from_schema_failed_overwrite_keeps_table():
    con = xo.connect()
    con.create_table("t", pa.table({"a": [1]}))

    with pytest.raises(ValueError, match="precision"):
        con.create_table(
            "t", schema=ibis.schema({"c": "decimal(77, 2)"}), overwrite=True
        )
    assert con.table("t").to_pyarrow() == pa.table({"a": [1]})


@pytest.mark.parametrize(
    "keys",
    [
        param((), id="empty"),
        param((xo.asc("yearID"),), id="one-column"),
        param((xo.asc("yearID"), xo.desc("stint")), id="two-columns"),
    ],
)
def test_register_record_batch_reader_sorted(batting_df, keys):
    con = xo.connect()
    t = con.register(batting_df, "batting")

    if keys:
        t = t.order_by(*keys)

    record_batch_reader = t.select("yearID", "stint").to_pyarrow_batches()
    t = con.register(
        record_batch_reader,
        "t2",
        ordering=[key.resolve(t) for key in keys],
    )
    expr = t.group_by("yearID").agg(max_tiny=t["stint"].max())

    physical_plan = xo.get_plans(expr)["physical_plan"]
    ordering_string = "group_clustering_mode=Full"
    if keys:
        assert ordering_string in physical_plan
    else:
        assert ordering_string not in physical_plan


def test_insert_into_view_names_the_view():
    con = xo.connect()
    data = pa.table({"a": [1]})
    con.create_view("v", con.create_table("t", data))

    con.insert("t", data)
    with pytest.raises(ValueError, match="cannot insert into 'v': it is a view"):
        con.insert("v", data)
    with pytest.raises(ValueError, match="Table not found: missing"):
        con.insert("missing", data)
    # a namespaced target is not the default-schema view: keep its own error
    with pytest.raises(Exception) as excinfo:
        con.insert("v", data, schema="other")
    assert "is a view" not in str(excinfo.value)

    assert con.table("t").count().execute() == 2


@pytest.mark.parametrize(
    "database",
    [
        param("a", id="name"),
        param("datafusion.a", id="dotted"),
        param(("datafusion", "a"), id="tuple"),
    ],
)
def test_insert_into_qualified_view_names_the_view(database):
    con = xo.connect()
    con.raw_sql("CREATE SCHEMA a")
    con.raw_sql("CREATE VIEW a.v AS SELECT 1 AS x")
    con.raw_sql("CREATE TABLE a.t (x BIGINT)")

    with pytest.raises(ValueError, match="cannot insert into 'v': it is a view"):
        con.insert("v", pa.table({"x": [1]}), database=database)
    con.insert("t", pa.table({"x": [1]}), database=database)
    assert con.table("t", database="a").count().execute() == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        param({"database": "analytics"}, id="name"),
        param({"database": "datafusion.analytics"}, id="dotted"),
        param({"database": ("datafusion", "analytics")}, id="tuple"),
        param(
            {"schema": "analytics"},
            marks=pytest.mark.filterwarnings("ignore::FutureWarning"),
            id="schema",
        ),
    ],
)
def test_insert_database(kwargs: dict) -> None:
    con = xo.connect()
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.t (a BIGINT)")

    con.insert("t", pa.table({"a": [1]}), **kwargs)

    assert con.table("t", database="analytics").to_pyarrow().to_pydict() == {"a": [1]}


def test_insert_overwrite_qualified() -> None:
    con = xo.connect()
    con.raw_sql("CREATE SCHEMA a")
    con.raw_sql("CREATE TABLE a.t (x BIGINT)")
    con.insert("t", pa.table({"x": [5, 6]}), database="a")

    con.insert("t", pa.table({"x": [1]}), database="a", overwrite=True)

    assert con.table("t", database="a").to_pyarrow().to_pydict() == {"x": [1]}


def test_insert_overwrite_unqualified() -> None:
    con = xo.connect()
    con.create_table("u", pa.table({"x": [5, 6]}))

    con.insert("u", pa.table({"x": [1]}), overwrite=True)

    assert con.table("u").to_pyarrow().to_pydict() == {"x": [1]}


def test_insert_overwrite_from_target() -> None:
    con = xo.connect()
    t = con.create_table("s", pa.table({"x": [1, 2, 3]}))

    con.insert("s", t.filter(t.x > 1), overwrite=True)

    assert con.table("s").to_pyarrow().to_pydict() == {"x": [2, 3]}


def test_insert_overwrite_from_other_connection() -> None:
    src, dst = xo.connect(), xo.connect()
    src.create_table("t", pa.table({"x": [1, 2]}))
    dst.create_table("t", pa.table({"x": [9]}))

    dst.insert("t", src.table("t"), overwrite=True)

    assert dst.table("t").to_pyarrow().to_pydict() == {"x": [1, 2]}


def test_insert_overwrite_bad_source_keeps_rows() -> None:
    con = xo.connect()
    con.create_table("k", pa.table({"x": [1, 2]}))

    with pytest.raises(ValueError, match="Column count"):
        con.insert("k", pa.table({"y": ["a"], "z": [1]}), overwrite=True)
    with pytest.raises(ValueError, match="Cannot cast string 'invalid'"):
        con.insert("k", pa.table({"x": ["invalid"]}), overwrite=True)

    assert con.table("k").to_pyarrow().to_pydict() == {"x": [1, 2]}


def test_drop_table_with_qualified_database():
    con = xo.connect()
    con.create_table("tp", pa.table({"a": [1]}))

    con.drop_table("tp", database=("datafusion", "public"))

    assert "tp" not in con.list_tables()


@pytest.mark.parametrize(
    "kwargs",
    [
        param({"obj": xo.memtable({"a": [1]})}, id="obj"),
        param({"schema": ibis.schema({"a": "int64"})}, id="schema"),
    ],
)
def test_create_table_temp(kwargs):
    con = xo.connect()
    t = con.create_table("t", temp=True, **kwargs)

    assert t.schema() == ibis.schema({"a": "int64"})
    assert "t" in con.list_tables()


@pytest.mark.parametrize(
    "kwargs",
    [
        param({"obj": pa.table({"a": [1]})}, id="obj"),
        param({"schema": ibis.schema({"a": "int64"})}, id="schema"),
    ],
)
@pytest.mark.parametrize(
    "database",
    [
        param("foo", id="name"),
        param("datafusion.foo", id="dotted"),
        param(("datafusion", "foo"), id="tuple"),
    ],
)
def test_create_table_in_database(kwargs, database):
    con = xo.connect()
    con.create_database("foo")

    t = con.create_table("tt", database=database, **kwargs)

    assert t.schema() == ibis.schema({"a": "int64"})
    assert con.get_schema("tt", database="foo") == t.schema()
    assert "tt" not in con.list_tables()


@pytest.mark.parametrize(
    ("name", "database"),
    [
        param("foo", "foo", id="name"),
        param("foo", "datafusion.foo", id="dotted"),
        param("foo", ("datafusion", "foo"), id="tuple"),
        param("Foo", "Foo", id="mixed-case"),
    ],
)
def test_list_tables_in_database(name, database):
    con = xo.connect()
    con.create_database(name)
    con.create_table("tt", schema=ibis.schema({"a": "int64"}), database=database)

    assert con.list_tables(database=database) == ["tt"]
    assert con.list_tables(like="^x", database=database) == []
    assert "tt" not in con.list_tables()


@pytest.mark.parametrize(
    "database",
    [
        param("nope", id="database"),
        param("nope.foo", id="catalog"),
        param(("datafusion", "nope"), id="tuple"),
    ],
)
def test_list_tables_in_database_missing(database: tuple[str, str] | str) -> None:
    assert xo.connect().list_tables(database=database) == []


def test_mixed_case_database_round_trips():
    con = xo.connect()
    con.create_database("Foo")
    assert "Foo" in con.list_databases()
    con.create_table("tt", obj=pa.table({"a": [1]}), database="Foo")

    assert xo.execute(con.table("tt", database="Foo")).to_dict("list") == {"a": [1]}

    con.drop_table("tt", database="Foo")
    con.drop_database("Foo")
    assert "Foo" not in con.list_databases()


def test_mixed_case_database_in_mixed_case_catalog():
    con = xo.connect()
    con.create_catalog("Cat")
    con.create_database("Foo", catalog="Cat")
    assert "Foo" in con.list_databases(catalog="Cat")

    con.drop_database("Foo", catalog="Cat")
    assert "Foo" not in con.list_databases(catalog="Cat")


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        param({"obj": pa.table({"a": [2]})}, {"a": [2]}, id="obj"),
        param({"schema": ibis.schema({"a": "int64"})}, {"a": []}, id="schema"),
    ],
)
@pytest.mark.parametrize("database", ["foo", "Foo"])
def test_create_table_overwrite_in_database(kwargs, expected, database):
    con = xo.connect()
    con.create_table("tt", obj=pa.table({"a": [9]}))
    con.create_database(database)
    con.create_table("tt", obj=pa.table({"a": [1]}), database=database)

    t = con.create_table("tt", database=database, overwrite=True, **kwargs)

    assert xo.execute(t).to_dict("list") == expected
    assert con.list_tables(database=database) == ["tt"]
    assert xo.execute(con.table("tt")).to_dict("list") == {"a": [9]}


@pytest.mark.parametrize(
    "kwargs",
    [
        param({"obj": pa.table({"a": [1]})}, id="obj"),
        param({"schema": ibis.schema({"a": "int64"})}, id="schema"),
    ],
)
@pytest.mark.parametrize(
    ("catalog", "database"),
    [
        param("cat", "sch", id="custom"),
        param("datafusion", "public", id="default"),
    ],
)
def test_default_catalog_and_schema_from_session(kwargs, catalog, database):
    config = xo.SessionConfig().with_default_catalog_and_schema(catalog, database)
    con = xo.connect(config)

    t = con.create_table("t", **kwargs)

    assert (con.current_catalog, con.current_database) == (catalog, database)
    assert t.schema() == ibis.schema({"a": "int64"})
    assert con.table("t").schema() == t.schema()
    assert con.get_schema("t") == t.schema()
    assert con.get_schema("t", catalog=catalog, database=database) == t.schema()
    assert database in con.list_databases()
    assert "t" in con.list_tables()
    assert "t" in con.list_tables(database=database)
    assert "t" in con.list_tables(database=(catalog, database))

    con.drop_table("t")
    con.read_record_batches(
        TeeTableProvider(pa.table({"a": [1]}).to_reader()), table_name="tmp"
    )
    con.drop_table("tmp")

    assert not {"t", "tmp"} & set(con.list_tables())


def test_default_schema_set_at_runtime():
    con = xo.connect()
    con.create_database("other")
    con.raw_sql("SET datafusion.catalog.default_schema = 'other'").collect()

    t = con.create_table("t", schema=ibis.schema({"a": "int64"}))

    assert con.current_database == "other"
    assert con.get_schema("t") == t.schema()
    assert con.list_tables() == ["t"]
    assert "t" not in con.list_tables(database="public")


@pytest.mark.parametrize(
    "column",
    [
        param(pa.array([{"x": 1, "y": "a"}, None]), id="struct"),
        param(pa.array([{"x": {"y": 1}}]), id="nested-struct"),
        param(pa.array([[{"x": 1}], []]), id="list-of-struct"),
        param(
            pa.array([[("a", 1), ("b", 2)]], type=pa.map_(pa.string(), pa.int64())),
            id="map-int-values",
        ),
        param(
            pa.array([[("a", "x")]], type=pa.map_(pa.string(), pa.string())),
            id="map-string-values",
        ),
        param(
            pa.array([1_700_000_000_000_000], type=pa.timestamp("us", tz="UTC")),
            id="timestamp-tz",
        ),
        param(
            pa.array([1_700_000_000_000_000_000], type=pa.timestamp("ns")),
            id="timestamp-ns",
        ),
        param(
            pa.array([decimal.Decimal("1.50")], type=pa.decimal128(10, 2)), id="decimal"
        ),
        param(pa.array(["a"], type=pa.large_string()), id="largestring"),
    ],
)
def test_create_table_from_data_keeps_types(column):
    con = xo.connect()
    data = pa.table({"c": column})

    t = con.create_table("t", data)

    assert t.schema() == ibis.schema({"c": xo.schema(data.schema)["c"]})
    assert t.to_pyarrow().column("c").to_pylist() == column.to_pylist()


def test_create_table_keeps_nanoseconds_of_an_unscaled_timestamp():
    # coalesce types its result as a timestamp with no scale, but DataFusion
    # evaluates it at the ns column's precision
    con = xo.connect()
    value = pd.Timestamp("2021-01-01 01:02:03.123456789")
    t = xo.memtable(pa.table({"ts": pa.array([value], type=pa.timestamp("ns"))}))
    expr = t.select(c=t.ts.coalesce(xo.literal(datetime.datetime(2020, 1, 1))))
    assert expr.schema()["c"].scale is None

    stored = con.create_table("ns", expr)

    assert stored.to_pyarrow().column("c").to_pylist() == [value]


def test_create_table_from_dataframe_nested_array_of_struct():
    # an array of structs holding an array, loaded from pandas, failed on SQL CAST
    con = xo.connect()
    df = pd.DataFrame({"l": [[{"a": 1, "b": [2]}], []]})

    t = con.create_table("s", df)

    assert t.schema() == ibis.schema({"l": "array<struct<a: int64, b: array<int64>>>"})
    assert t.to_pyarrow().column("l").to_pylist() == [[{"a": 1, "b": [2]}], []]
