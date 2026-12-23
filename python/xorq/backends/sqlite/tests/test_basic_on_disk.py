from __future__ import annotations

from pathlib import Path

import pytest

import xorq.api as xo
from xorq.backends.sqlite import Backend as SqliteBackend
from xorq.caching import ParquetCache, SourceCache
from xorq.ibis_yaml.compiler import build_expr, load_expr
from xorq.tests.util import assert_frame_equal


def test_read_parquet(persistent_sqlite_con, astronauts_parquet_path):
    t = persistent_sqlite_con.read_parquet(astronauts_parquet_path)
    assert not t.execute().empty


def test_can_be_cached(persistent_sqlite_con, astronauts_parquet_path):
    astronauts = persistent_sqlite_con.read_parquet(astronauts_parquet_path)
    expr = (
        astronauts.cache(SourceCache.from_kwargs(source=xo.duckdb.connect()))
        .filter(xo._.number == 104)
        .select(xo._.id, xo._.number, xo._.nationwide_number, xo._.name)
    )

    actual = expr.execute()
    expected = (
        astronauts.filter(xo._.number == 104)
        .select(xo._.id, xo._.number, xo._.nationwide_number, xo._.name)
        .execute()
    )

    assert_frame_equal(expected, actual)


def test_build_over_attached_database_loads(tmp_path):
    other = xo.sqlite.connect(str(tmp_path / "other.sqlite"))
    other.create_table("t", xo.memtable({"a": [1, 2, 3]}))

    con = SqliteBackend().connect(str(tmp_path / "main.sqlite"))
    con.attach("other", tmp_path / "other.sqlite")
    t = con.table("t", database="other")
    build_path = build_expr(t.filter(t.a > 1), builds_dir=tmp_path / "builds")

    assert load_expr(build_path).execute()["a"].tolist() == [2, 3]


def test_reattaching_a_name_replaces_its_recorded_path(tmp_path):
    for name, rows in (("a", [1]), ("b", [2])):
        path = str(tmp_path / f"{name}.sqlite")
        xo.sqlite.connect(path).create_table("t", xo.memtable({"a": rows}))

    con = SqliteBackend().connect(str(tmp_path / "main.sqlite"))
    con.attach("other", tmp_path / "a.sqlite")
    con.raw_sql("DETACH DATABASE other")
    con.attach("other", tmp_path / "b.sqlite")
    t = con.table("t", database="other")
    build_path = build_expr(t, builds_dir=tmp_path / "builds")

    assert load_expr(build_path).execute()["a"].tolist() == [2]


def test_cache_over_table_without_id_column(tmp_path):
    con = xo.sqlite.connect(str(tmp_path / "lite.db"))
    con.create_table("t", xo.memtable({"a": [1, 2], "b": ["x", "y"]}))
    t = con.table("t")
    cache = ParquetCache.from_kwargs(source=xo.connect(), relative_path=tmp_path)
    expr = t.filter(t.a > 1).cache(cache=cache)

    assert expr.execute().to_dict("records") == [{"a": 2, "b": "y"}]


def test_cache_over_table_without_id_column_sees_replaced_row(tmp_path):
    con = xo.sqlite.connect(str(tmp_path / "lite.db"))
    con.create_table("t", xo.memtable({"a": [1, 2], "b": ["x", "y"]}))
    t = con.table("t")
    cache = ParquetCache.from_kwargs(source=xo.connect(), relative_path=tmp_path)
    expr = t.filter(t.a > 1).cache(cache=cache)
    expr.execute()

    # same row count after the swap: only the stamp can tell the tables apart
    con.raw_sql("DELETE FROM t WHERE a = 1")
    con.raw_sql("INSERT INTO t VALUES (3, 'z')")

    assert expr.execute().to_dict("records") == [
        {"a": 2, "b": "y"},
        {"a": 3, "b": "z"},
    ]


def test_cache_over_without_rowid_table_with_uppercase_id(tmp_path):
    con = xo.sqlite.connect(str(tmp_path / "lite.db"))
    con.raw_sql("CREATE TABLE t (ID INTEGER PRIMARY KEY, a INTEGER) WITHOUT ROWID")
    con.raw_sql("INSERT INTO t VALUES (1, 1), (2, 2)")
    t = con.table("t")
    cache = ParquetCache.from_kwargs(source=xo.connect(), relative_path=tmp_path)
    expr = t.filter(t.a > 1).cache(cache=cache)

    assert expr.execute().to_dict("records") == [{"ID": 2, "a": 2}]


@pytest.mark.parametrize("key", ["k", 'k"q'])
def test_cache_over_without_rowid_table_keyed_on_text(tmp_path, key):
    con = xo.sqlite.connect(str(tmp_path / "lite.db"))
    quoted = '"{}"'.format(key.replace('"', '""'))
    con.raw_sql(f"CREATE TABLE t ({quoted} TEXT PRIMARY KEY, a INTEGER) WITHOUT ROWID")
    con.raw_sql("INSERT INTO t VALUES ('a', 1), ('b', 2)")
    t = con.table("t")
    cache = ParquetCache.from_kwargs(source=xo.connect(), relative_path=tmp_path)
    expr = t.filter(t.a > 1).cache(cache=cache)

    assert expr.execute().to_dict("records") == [{key: "b", "a": 2}]

    con.raw_sql(f"DELETE FROM t WHERE {quoted} = 'a'")
    con.raw_sql("INSERT INTO t VALUES ('c', 3)")

    assert expr.execute().to_dict("records") == [
        {key: "b", "a": 2},
        {key: "c", "a": 3},
    ]


@pytest.mark.parametrize(
    ("alias", "database"),
    [("other", "other"), ("other", "OTHER"), ("o'reilly", ("o'reilly",))],
)
def test_cache_over_attached_table_shadowed_in_main(tmp_path, alias, database):
    xo.sqlite.connect(str(tmp_path / "other.sqlite")).create_table(
        "t", xo.memtable({"a": [1, 2, 3]})
    )
    con = SqliteBackend().connect(str(tmp_path / "main.sqlite"))
    con.create_table("t", xo.memtable({"a": [9]}))
    con.attach(alias, tmp_path / "other.sqlite")
    t = con.table("t", database=database)
    cache = ParquetCache.from_kwargs(source=xo.connect(), relative_path=tmp_path)
    expr = t.filter(t.a > 1).order_by("a").cache(cache=cache)

    assert expr.execute()["a"].tolist() == [2, 3]


@pytest.mark.parametrize(
    ("alias", "database"),
    [("other", "other"), ("o'reilly", ("o'reilly",))],
)
@pytest.mark.parametrize("column", ["id", "a"])
def test_cache_over_shadowed_attached_table_sees_insert(
    tmp_path, alias, database, column
):
    xo.sqlite.connect(str(tmp_path / "other.sqlite")).create_table(
        "t", xo.memtable({column: [1, 2, 3]})
    )
    con = SqliteBackend().connect(str(tmp_path / "main.sqlite"))
    con.attach(alias, tmp_path / "other.sqlite")
    con.create_table("t", xo.memtable({column: [9]}))
    cache = ParquetCache.from_kwargs(source=xo.connect(), relative_path=tmp_path)
    expr = con.table("t", database=database).order_by(column).cache(cache=cache)
    assert expr.execute()[column].tolist() == [1, 2, 3]

    con.raw_sql(f'INSERT INTO "{alias}".t VALUES (4)')

    assert expr.execute()[column].tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "column", [pytest.param("id", id="id"), pytest.param("a", id="rowid")]
)
def test_cache_over_temp_table_shadowing_main_sees_insert(
    tmp_path: Path, column: str
) -> None:
    con = xo.sqlite.connect(str(tmp_path / "main.sqlite"))
    con.create_table("t", xo.memtable({column: [1, 2, 3]}))
    con.raw_sql(f"CREATE TEMP TABLE t ({column} INTEGER)")
    con.raw_sql("INSERT INTO temp.t VALUES (9)")
    cache = ParquetCache.from_kwargs(source=xo.connect(), relative_path=tmp_path)
    expr = con.table("t").order_by(column).cache(cache=cache)
    assert expr.execute()[column].tolist() == [9]

    con.raw_sql("INSERT INTO temp.t VALUES (10)")

    assert expr.execute()[column].tolist() == [9, 10]


def test_cache_over_view_without_id_column_sees_redefinition(tmp_path):
    con = xo.sqlite.connect(str(tmp_path / "lite.db"))
    con.create_table("t", xo.memtable({"a": [1, 2, 3]}))
    con.raw_sql("CREATE VIEW v AS SELECT a FROM t WHERE a > 1")
    v = con.table("v")
    cache = ParquetCache.from_kwargs(source=xo.connect(), relative_path=tmp_path)
    expr = v.order_by("a").cache(cache=cache)

    assert expr.execute()["a"].tolist() == [2, 3]

    con.raw_sql("DROP VIEW v")
    con.raw_sql("CREATE VIEW v AS SELECT a FROM t WHERE a < 3")

    assert expr.execute()["a"].tolist() == [1, 2]


def test_cache_over_view_without_id_column_sees_base_table_insert(tmp_path):
    con = xo.sqlite.connect(str(tmp_path / "lite.db"))
    con.create_table("t", xo.memtable({"a": [1, 2, 3]}))
    con.raw_sql("CREATE VIEW v AS SELECT a FROM t WHERE a > 1")
    v = con.table("v")
    cache = ParquetCache.from_kwargs(source=xo.connect(), relative_path=tmp_path)
    expr = v.order_by("a").cache(cache=cache)

    assert expr.execute()["a"].tolist() == [2, 3]

    con.raw_sql("INSERT INTO t VALUES (4)")

    assert expr.execute()["a"].tolist() == [2, 3, 4]


def test_cache_over_non_key_id_column_id_stamp_sees_replaced_row(tmp_path):
    con = xo.sqlite.connect(str(tmp_path / "lite.db"))
    con.raw_sql("CREATE TABLE t (id INTEGER, v INTEGER)")
    con.raw_sql("INSERT INTO t VALUES (1, 1), (2, 2)")
    cache = ParquetCache.from_kwargs(source=xo.connect(), relative_path=tmp_path)
    expr = con.table("t").order_by("id").cache(cache=cache)
    assert expr.execute()["v"].tolist() == [1, 2]
    con.raw_sql("DELETE FROM t WHERE id = 1")
    con.raw_sql("INSERT INTO t VALUES (1, 7)")
    assert expr.execute()["v"].tolist() == [7, 2]
