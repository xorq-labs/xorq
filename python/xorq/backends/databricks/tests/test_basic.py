from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa

import xorq.api as xo
from xorq.common.utils.defer_utils import infer_csv_schema_pandas
from xorq.vendor.ibis.util import gen_name


if TYPE_CHECKING:
    from xorq.backends.databricks import Backend


def test_execute_returns_dataframe(functional_alltypes):
    result = functional_alltypes.limit(5).execute()
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 5


def test_column_names(functional_alltypes):
    # read_files() adds _rescued_data; check that the expected columns are present
    expected = {
        "id",
        "bool_col",
        "tinyint_col",
        "smallint_col",
        "int_col",
        "bigint_col",
        "float_col",
        "double_col",
        "date_string_col",
        "string_col",
        "timestamp_col",
        "year",
        "month",
    }
    assert expected.issubset(set(functional_alltypes.columns))


def test_filter(functional_alltypes):
    result = functional_alltypes.filter(functional_alltypes.bool_col).execute()
    assert result["bool_col"].all()


def test_filter_numeric(batting):
    result = batting.filter(batting.HR > 40).execute()
    assert (result["HR"] > 40).all()
    assert len(result) > 0


def test_projection(functional_alltypes):
    cols = ["id", "int_col", "string_col"]
    result = functional_alltypes.select(cols).limit(10).execute()
    assert list(result.columns) == cols
    assert len(result) == 10


def test_mutate(functional_alltypes):
    # Use double_col (float64) to avoid int32/int64 promotion differences
    result = (
        functional_alltypes.mutate(scaled=functional_alltypes.double_col * 2)
        .select("double_col", "scaled")
        .limit(5)
        .execute()
    )
    assert (result["scaled"] == result["double_col"] * 2).all()


def test_aggregation_count(batting):
    result = batting.count().execute()
    assert result > 0


def test_aggregation_groupby(diamonds):
    result = (
        diamonds.group_by("cut")
        .agg(avg_price=diamonds.price.mean(), n=diamonds.price.count())
        .execute()
    )
    assert set(result.columns) == {"cut", "avg_price", "n"}
    assert len(result) == 5  # Ideal, Premium, Very Good, Good, Fair


def test_sort(diamonds):
    result = diamonds.order_by(diamonds.price.desc()).limit(5).execute()
    prices = result["price"].tolist()
    assert prices == sorted(prices, reverse=True)


def test_limit(functional_alltypes):
    result = functional_alltypes.limit(3).execute()
    assert len(result) == 3


def test_distinct(diamonds):
    cuts = diamonds.select("cut").distinct().execute()
    assert len(cuts) == 5


def test_sql_passthrough(con):
    result = con.sql("SELECT 1 AS n").execute()
    assert result["n"].iloc[0] == 1


def test_chained_filter_project(batting):
    filtered = batting.filter(batting.yearID >= 2000).select(
        "playerID", "yearID", "HR", "AB"
    )
    result = filtered.filter(filtered.AB > 100).limit(20).execute()
    assert (result["yearID"] >= 2000).all()
    assert (result["AB"] > 100).all()
    assert len(result) <= 20


def test_deferred_read_csv_keeps_schema(con: Backend, tmp_path: Path) -> None:
    # a few rows only: ingest into databricks is slow per row
    path = tmp_path / "ids.csv"
    pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]}).to_csv(path, index=False)
    schema = xo.schema({**infer_csv_schema_pandas(path), "id": "float64"})
    table_name = gen_name("ids")
    try:
        result = xo.deferred_read_csv(
            path, con=con, schema=schema, table_name=table_name
        ).execute()
        assert sorted(result["id"]) == [1.0, 2.0, 3.0]
        assert con.table(table_name).schema() == schema
    finally:
        con.drop_table(table_name, force=True)


def test_deferred_read_csv_reader_kwarg(con, tmp_path):
    # a reader option must reach the reader, not the ingestion
    path = tmp_path / "semicolon.csv"
    df = pd.DataFrame({"A": [1, 2, 3], "B": ["a", "b", "c"]})
    df.to_csv(path, index=False, sep=";")
    table_name = gen_name("semicolon")
    try:
        t = xo.deferred_read_csv(path, con=con, table_name=table_name, delimiter=";")
        assert t.execute().sort_values("A", ignore_index=True).equals(df)
    finally:
        con.drop_table(table_name, force=True)


def test_read_csv_ingest_destination(con: Backend, tmp_path: Path) -> None:
    # catalog and schema options must reach the ingestion, not the reader
    path = tmp_path / "dest.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(path, index=False)
    table_name = gen_name("dest")
    try:
        t = con.read_csv(
            path,
            table_name=table_name,
            catalog_name=con.current_catalog,
            db_schema_name=con.current_database,
        )
        assert sorted(t.execute()["a"]) == [1, 2]
    finally:
        con.drop_table(table_name, force=True)


def test_to_pyarrow_table_matches_schema(con, functional_alltypes):
    expr = (
        functional_alltypes.select("id", "int_col", "string_col", "timestamp_col")
        .order_by("id")
        .limit(5)
    )
    result = con.to_pyarrow(expr)
    assert isinstance(result, pa.Table)
    assert result.num_rows == 5
    assert result.column_names == list(expr.columns)
    assert result.schema.equals(expr.schema().to_pyarrow())
    assert result["id"].to_pylist() == expr.execute()["id"].tolist()


def test_to_pyarrow_empty_result_keeps_schema(con, functional_alltypes):
    expr = functional_alltypes.select("id", "string_col").filter(
        functional_alltypes.id < 0
    )
    result = con.to_pyarrow(expr)
    assert isinstance(result, pa.Table)
    assert result.num_rows == 0
    assert result.schema.equals(expr.schema().to_pyarrow())
