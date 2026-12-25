"""Behavioral tests for ``xorq.common.utils.dasher``.

Covers the invariants the legacy ``test_dask_normalize.py`` suite pinned that
still apply to the dasher-backed cache-key subsystem:

- File-change invalidation (DataFusion + DuckDB + xorq) — a parquet rewrite at
  the same path changes the token.
- Same-content stability — repeated construction of the same table on the same
  file produces the same token.
- Different files at different paths produce different tokens.
- Schema sensitivity — same file registered with different projections.
- UDF counter independence — two ``ScalarUDF`` ops built from the same Python
  function produce the same token even if the process-global UDF name counter
  ticked between them.
- Cache-type sensitivity — wrapping the same expression in different cache
  classes produces different build hashes.
- ``Read``-op contract — build-relative path branch, multi-path error,
  nonexistent-path error.
- ``NamedScalarParameter`` handling — stable token across sessions, and
  expressions containing parameters tokenize without raising
  ``OperationNotDefinedError`` during SQL compilation.
"""

from __future__ import annotations

import contextlib
import decimal
import functools
import hashlib
import importlib
import inspect
import numbers
import operator
import pathlib
import pickle
import re
import socket
import sys
import tempfile
import threading
import traceback
import types
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import sqlglot
import toolz
from attrs import define, frozen
from sqlglot.dialects.duckdb import DuckDB
from xorq_dasher import fqn

import xorq.api as xo
import xorq.common.utils.dasher as dasher
import xorq.expr.datatypes as dt
import xorq.expr.relations as rel
from xorq.caching import ParquetCache, ParquetSnapshotCache
from xorq.caching.strategy import ModificationTimeStrategy
from xorq.common.utils.dasher import (
    _EXTRA_RULES,
    HASHER,
    _canonicalize_catalog_path,
    _extract_datafusion_plan_paths,
    _extract_duckdb_file_paths,
    compute_expr_token,
    expr_metadata,
    tokenize,
)
from xorq.common.utils.dasher._gap_rules import (
    normalize_ibis_schema,
    normalize_methodcaller,
    normalize_pandas_dataframe,
    normalize_pandas_series,
    normalize_sklearn_constraint,
    normalize_sklearn_hidden,
    normalize_slice,
)
from xorq.common.utils.dasher._opaque import (
    _normalize_computed_kwargs_expr,
    _parent_token,
)
from xorq.common.utils.dasher._paths import _normalize_path_stat
from xorq.common.utils.dasher._relations import (
    _bigquery_last_modified_query,
    _normalize_bigquery_databasetable_xorq,
)
from xorq.common.utils.file_utils import normalize_read_path_stat
from xorq.common.utils.tests._optional_backends import (
    REDSHIFT_BACKEND_FQN,
    redshift_backend,
)
from xorq.common.utils.tests._test_helpers import BombHasher, MockOp, Probe
from xorq.common.utils.toolz_utils import curry as xo_curry
from xorq.expr import api
from xorq.expr.ml.metrics import MetricComputation, deferred_sklearn_metric
from xorq.expr.udf import agg, make_pandas_expr_udf, make_pandas_udf
from xorq.ibis_yaml.compiler import build_expr
from xorq.vendor.ibis.expr.operations.relations import DatabaseTable, Schema
from xorq.vendor.ibis.expr.operations.udf import ScalarUDF
from xorq.vendor.ibis.expr.types import Expr


try:
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.utils._param_validation import HasMethods as _SklearnHasMethods
    from sklearn.utils._param_validation import Hidden as _SklearnHidden
    from sklearn.utils._param_validation import Interval as _SklearnInterval
    from sklearn.utils._param_validation import (
        MissingValues as _SklearnMissingValues,
    )
    from sklearn.utils._param_validation import StrOptions as _SklearnStrOptions
    from sklearn.utils._param_validation import _Constraint as _SklearnConstraint

    _has_sklearn = True
except ImportError:
    _has_sklearn = False

requires_sklearn = pytest.mark.skipif(not _has_sklearn, reason="sklearn not installed")


# --- file-change invalidation ---------------------------------------------


def _datafusion_table(path, table_name="t"):
    con = xo.datafusion.connect()
    return con.read_parquet(path, table_name=table_name)


def _duckdb_table(path, table_name="t"):
    con = xo.duckdb.connect()
    con.raw_sql(f"CREATE VIEW {table_name} AS SELECT * FROM read_parquet('{path}')")
    return con.table(table_name)


def _xorq_table(path, table_name="t"):
    return xo.connect().read_parquet(path, table_name=table_name)


_PARQUET_BACKENDS = pytest.mark.parametrize(
    "make_table",
    (
        pytest.param(_datafusion_table, id="datafusion"),
        pytest.param(_duckdb_table, id="duckdb"),
        pytest.param(_xorq_table, id="xorq"),
    ),
)


@_PARQUET_BACKENDS
def test_parquet_invalidates_on_file_change(tmp_path, make_table):
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1.0, 2.0, 3.0, 4.0, 5.0]})
    path = tmp_path / "data.parquet"
    df.to_parquet(path)
    token_before = tokenize(make_table(path))
    df.iloc[:2].to_parquet(path)
    token_after = tokenize(make_table(path))
    assert token_before != token_after


@_PARQUET_BACKENDS
def test_parquet_same_file_token_stable(tmp_path, make_table):
    df = pd.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0]})
    path = tmp_path / "data.parquet"
    df.to_parquet(path)
    assert tokenize(make_table(path)) == tokenize(make_table(path))


@_PARQUET_BACKENDS
def test_parquet_different_files_produce_different_tokens(tmp_path, make_table):
    df = pd.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0]})
    p1, p2 = tmp_path / "a.parquet", tmp_path / "b.parquet"
    df.to_parquet(p1)
    df.iloc[:1].to_parquet(p2)
    assert tokenize(make_table(p1, "t1")) != tokenize(make_table(p2, "t2"))


@_PARQUET_BACKENDS
def test_parquet_same_content_different_path_produces_different_token(
    tmp_path, make_table
):
    df = pd.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0]})
    p1, p2 = tmp_path / "a.parquet", tmp_path / "b.parquet"
    df.to_parquet(p1)
    df.to_parquet(p2)
    assert tokenize(make_table(p1, "t1")) != tokenize(make_table(p2, "t2"))


def test_datafusion_parquet_different_schema_produces_different_token(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0], "c": ["x", "y", "z"]})
    path = tmp_path / "data.parquet"
    df.to_parquet(path)
    con = xo.datafusion.connect()
    t_full = con.read_parquet(path, table_name="t_full")
    t_proj = t_full.select("a", "b")
    assert tokenize(t_full) != tokenize(t_proj)


def _decimal_parquet(path, precision, scale):
    # Reuse the ``DataFrame.to_parquet`` idiom the rest of this module uses;
    # pass an explicit pyarrow schema to pin the decimal precision/scale.
    pd.DataFrame({"x": [decimal.Decimal("1.23"), decimal.Decimal("4.56")]}).to_parquet(
        path, schema=pa.schema([("x", pa.decimal128(precision, scale))])
    )


@pytest.mark.parametrize(
    "make_table",
    (
        pytest.param(_datafusion_table, id="datafusion"),
        pytest.param(_duckdb_table, id="duckdb"),
    ),
)
def test_file_table_decimal_precision_distinguishes_schema_component(
    tmp_path, make_table
):
    # Regression guard for xorq-labs/xorq#1973: the file-table DT normalizers
    # must route the schema through ``normalize_ibis_schema`` (which keeps
    # ``str(dtype)``), not ``dt.schema.to_pandas()`` (which collapses every
    # decimal to ``dtype('O')``).  Same column name, different decimal
    # precision must produce distinct schema components in the token.
    #
    # ``HASHER`` is the live rule registry ``tokenize`` uses, so
    # ``HASHER.normalize(dt)`` drives the exact same DatabaseTable normalizer
    # under test — no private dispatcher needed.  The schema lives in element
    # ``[1]`` of the normalized tuple; comparing it directly isolates the
    # schema component from the path/stat component (which differs anyway
    # because the two files live at distinct paths).
    cases = (("a", 18, 3), ("b", 9, 2))
    for name, precision, scale in cases:
        path = tmp_path / f"{name}.parquet"
        _decimal_parquet(path, precision, scale)
        schema = HASHER.normalize(make_table(path, f"t{name}").op())[1]
        assert schema == ("ibis.Schema", (("x", f"decimal({precision}, {scale})"),))


# --- UDF counter independence ---------------------------------------------


def test_scalar_udf_token_stable_across_udf_counter_states():
    def train(df):
        return pickle.dumps({"trained": True})

    def predict(model, df):
        return [0.0] * len(df)

    def _build():
        t = xo.memtable({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
        schema = t[("a", "b")].schema()
        model_udaf = agg.pandas_df(
            fn=train, schema=schema, return_type=dt.binary, name="mymodel"
        )
        predict_udf = make_pandas_expr_udf(
            computed_kwargs_expr=model_udaf.on_expr(t),
            fn=predict,
            schema=schema,
            return_type=dt.float64,
            name="mypredict",
        )
        return predict_udf(t.a, t.b).op()

    op_1 = _build()
    # Build a throwaway UDF to advance the process-global UDF name counter.
    _build()
    op_2 = _build()
    assert tokenize(op_1) == tokenize(op_2)


# --- cache-type sensitivity ----------------------------------------------


def test_different_cache_types_produce_different_hashes():
    t = xo.memtable({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    c0 = t.cache()
    c1 = t.cache(ParquetCache.from_kwargs())
    assert tokenize(c0) != tokenize(c1)


# --- Read normalizer contract --------------------------------------------


def _make_read(read_kwargs):
    return rel.Read(
        method_name="read_parquet",
        name="test_table",
        schema=xo.schema({"a": "int64"}),
        source=xo.connect(),
        read_kwargs=read_kwargs,
        normalize_method=normalize_read_path_stat,
    )


def test_normalize_read_build_relative_path():
    """Build-bundled Read: relative hash_path == read_path is tokenized as a
    content-addressed build-relative path (no filesystem stat)."""
    read = _make_read(
        (
            ("hash_path", "builds/abc123.parquet"),
            ("read_path", "builds/abc123.parquet"),
        )
    )
    flat = str(HASHER.normalize(read))
    assert "build-relative-path" in flat
    assert "builds/abc123.parquet" in flat


def test_normalize_read_nonexistent_multi_path_raises():
    read = _make_read(
        (("hash_path", ("file1.parquet", "file2.parquet")),),
    )
    with pytest.raises(FileNotFoundError, match="local path does not exist"):
        HASHER.normalize(read)


def test_normalize_read_nonexistent_absolute_path_raises():
    read = _make_read(
        (("hash_path", "/nonexistent/path/to/data.parquet"),),
    )
    with pytest.raises(FileNotFoundError, match="local path does not exist"):
        HASHER.normalize(read)


# --- read kwargs are identity -------------------------------------------


def _csv_reads(tmp_path):
    """Two deferred reads of one csv that return different rows: whole file vs
    the last data row (``skip=2`` is a duckdb parse kwarg)."""
    path = tmp_path / "a.csv"
    path.write_text("x,y\n1,2\n9,9\n3,4\n")
    con = xo.duckdb.connect()
    schema = xo.schema({"x": "int64", "y": "int64"})
    whole = xo.deferred_read_csv(path, con, schema=schema)
    skipped = xo.deferred_read_csv(path, con, schema=schema, skip=2)
    return con, whole, skipped


def test_read_kwargs_distinguish_token(tmp_path):
    _, whole, skipped = _csv_reads(tmp_path)
    assert tokenize(whole.op()) != tokenize(skipped.op())


def test_read_kwargs_order_does_not_bear_identity(tmp_path):
    _, _, skipped = _csv_reads(tmp_path)
    op = skipped.op()
    swapped = op.copy(read_kwargs=tuple(reversed(op.read_kwargs)))
    assert tokenize(swapped) == tokenize(op)


def test_read_kwargs_path_value_tokenizes_as_its_string(
    tmp_path: pathlib.Path,
) -> None:
    """A path-valued kwarg dumps as its string, so it keys as one."""
    _, _, skipped = _csv_reads(tmp_path)
    op = skipped.op()
    as_path = op.copy(read_kwargs=(*op.read_kwargs, ("extra", pathlib.Path("f"))))
    as_str = op.copy(read_kwargs=(*op.read_kwargs, ("extra", "f")))
    assert tokenize(as_path) == tokenize(as_str)


@pytest.mark.parametrize("cache_cls", (ParquetCache, ParquetSnapshotCache))
def test_read_kwargs_transport_does_not_bear_identity(
    tmp_path: pathlib.Path, cache_cls: type
) -> None:
    """A transport kwarg changes how bytes arrive, not which rows result: reads
    differing only in postgres' ``chunksize`` share a key, a parse kwarg splits
    them."""
    con, whole, _ = _csv_reads(tmp_path)
    op = whole.op()
    cache = cache_cls.from_kwargs(base_path=tmp_path / "cache", source=con)

    def key(*extra: tuple[str, object]) -> str:
        read = op.copy(read_kwargs=(*op.read_kwargs, *extra))
        return read.to_expr().cache(cache).ls.get_key()

    assert key(("chunksize", 10)) == key(("chunksize", 10_000)) == key()
    assert key(("skip", 2)) != key()


@pytest.mark.parametrize("cache_cls", (ParquetCache, ParquetSnapshotCache))
def test_read_kwargs_cache_serves_each_parse(tmp_path, cache_cls):
    con, whole, skipped = _csv_reads(tmp_path)
    cache = cache_cls.from_kwargs(base_path=tmp_path / "cache", source=con)
    cached_whole, cached_skipped = whole.cache(cache), skipped.cache(cache)
    assert cached_whole.ls.get_key() != cached_skipped.ls.get_key()
    assert cached_whole.execute().to_dict("list") == {"x": [1, 9, 3], "y": [2, 9, 4]}
    assert cached_skipped.execute().to_dict("list") == {"x": [3], "y": [4]}


# --- NamedScalarParameter ------------------------------------------------


def test_named_scalar_parameter_token_stable():
    a = xo.param("threshold", "float64", default=1.5)
    b = xo.param("threshold", "float64", default=1.5)
    assert tokenize(a.op()) == tokenize(b.op())


def test_named_scalar_parameter_default_distinguishes():
    a = xo.param("threshold", "float64", default=1.5)
    b = xo.param("threshold", "float64", default=2.5)
    assert tokenize(a.op()) != tokenize(b.op())


def test_named_scalar_parameter_dtype_distinguishes():
    a = xo.param("threshold", "int64")
    b = xo.param("threshold", "string")
    assert tokenize(a.op()) != tokenize(b.op())


def test_expr_with_named_param_tokenizes_without_raising():
    """Regression: NamedScalarParameter must be replaced with a literal in
    the opaque-placeholder pass before SQL compilation, otherwise the
    ibis SQL compiler raises ``OperationNotDefinedError`` for it."""
    threshold = xo.param("threshold", "float64", default=1.5)
    t = xo.table([("x", "float64")], name="t")
    expr = t.filter(t.x > threshold)
    # The token doesn't need a specific value; it must just compute.
    tok = tokenize(expr)
    assert isinstance(tok, str) and len(tok) > 0


def test_bare_param_as_project_value_tokenizes():
    """Regression (#2037): a NamedScalarParameter as a direct Project column
    value must not be wrapped in Alias — Project forbids Alias values."""
    expr = xo.memtable({"_": [0]}).select(
        year_months=xo.param("year_months", "string", default="2025_11,2025_12")
    )
    tok = tokenize(expr)
    assert isinstance(tok, str) and len(tok) > 0


def test_two_params_same_dtype_produce_distinct_tokens():
    """Two NamedScalarParameters of the same dtype in one expression must not
    collapse to the same placeholder — their tokens must differ."""
    t = xo.memtable({"_": [0]})
    p1 = xo.param("start", "int64")
    p2 = xo.param("end", "int64")

    tok_both = tokenize(t.select(a=p1, b=p2))
    tok_same = tokenize(t.select(a=p1, b=p1))
    assert tok_both != tok_same


def test_two_params_same_dtype_swapped_positions_produce_distinct_tokens():
    """Swapping two same-dtype params across select positions must produce
    a different token, even though the SQL after NULL substitution is identical."""
    t = xo.memtable({"_": [0]})
    p1 = xo.param("start", "int64")
    p2 = xo.param("end", "int64")

    tok_ab = tokenize(t.select(a=p1, b=p2))
    tok_ba = tokenize(t.select(a=p2, b=p1))
    assert tok_ab != tok_ba


def test_two_params_same_dtype_in_filter_produce_distinct_tokens():
    """Same-dtype params used in filter position must also be distinguishable."""
    t = xo.memtable({"x": [1, 2, 3]})
    p1 = xo.param("lo", "int64")
    p2 = xo.param("hi", "int64")

    tok_two = tokenize(t.filter(t.x > p1).filter(t.x < p2))
    tok_one = tokenize(t.filter(t.x > p1).filter(t.x < p1))
    assert tok_two != tok_one


# --- _stat_or_canonical: catalog-extract path canonicalization ------------


def test_canonicalize_catalog_path_strips_tempdir_prefix():
    raw = "/var/tmp/xorq-catalog-abc123def/build_xxx/data.parquet"
    canonical, did_strip = _canonicalize_catalog_path(raw)
    assert did_strip
    assert canonical == "build_xxx/data.parquet"


def test_canonicalize_catalog_path_passes_through_non_catalog():
    raw = "/home/user/data/foo.parquet"
    canonical, did_strip = _canonicalize_catalog_path(raw)
    assert not did_strip
    assert canonical == raw


@pytest.mark.parametrize(
    "ep_str, expected",
    [
        (
            "DataSourceExec: partitions=1, partition_sizes=[1]",
            (),
        ),
        (
            "DataSourceExec: file_groups={1 group: [[tmp/path/file.parquet]]}, file_type=parquet",
            ("/tmp/path/file.parquet",),
        ),
        (
            "DataSourceExec: file_groups={2 groups: [[tmp/a.parquet], [tmp/b.parquet]]}, file_type=parquet",
            ("/tmp/a.parquet", "/tmp/b.parquet"),
        ),
        (
            "DataSourceExec: file_groups={1 group: [[tmp/a.parquet, tmp/b.parquet]]}, file_type=parquet",
            ("/tmp/a.parquet", "/tmp/b.parquet"),
        ),
        (
            "DataSourceExec: file_groups={1 group: [[/tmp/already/absolute.parquet]]}, file_type=parquet",
            ("/tmp/already/absolute.parquet",),
        ),
        (
            "DataSourceExec: file_groups={1 group: [[tmp/data.csv]]}, file_type=csv, has_header=true",
            ("/tmp/data.csv",),
        ),
        (
            "DataSourceExec: file_groups={1 group: [[https://example.com/data.parquet]]}, file_type=parquet",
            ("https://example.com/data.parquet",),
        ),
    ],
)
def test_extract_datafusion_plan_paths(ep_str, expected):
    assert _extract_datafusion_plan_paths(ep_str) == expected


@pytest.mark.parametrize(
    "ddl, expected",
    [
        (
            "CREATE VIEW v AS SELECT * FROM read_parquet('/tmp/file.parquet')",
            ("/tmp/file.parquet",),
        ),
        (
            "CREATE VIEW v AS SELECT * FROM read_parquet(['/tmp/a.parquet', '/tmp/b.parquet'])",
            ("/tmp/a.parquet", "/tmp/b.parquet"),
        ),
        (
            "CREATE VIEW v AS SELECT * FROM read_csv('/tmp/file.csv')",
            ("/tmp/file.csv",),
        ),
        (
            "CREATE TABLE t (a BIGINT, b DOUBLE)",
            (),
        ),
        (
            "CREATE VIEW v AS SELECT * FROM read_parquet('https://example.com/data.parquet')",
            ("https://example.com/data.parquet",),
        ),
    ],
)
def test_extract_duckdb_file_paths(ddl: str, expected: tuple[str, ...]) -> None:
    assert _extract_duckdb_file_paths(ddl) == expected


@pytest.mark.parametrize(
    "ddl, expected",
    [
        pytest.param(
            "CREATE VIEW v AS SELECT * FROM read_parquet('/tmp/file.parquet')",
            ("/tmp/file.parquet",),
            id="single",
        ),
        pytest.param(
            "CREATE VIEW v AS SELECT * FROM read_parquet(['/tmp/a.parquet', '/tmp/b.parquet'])",
            ("/tmp/a.parquet", "/tmp/b.parquet"),
            id="list",
        ),
        pytest.param(
            "CREATE VIEW v AS SELECT * FROM read_parquet('https://example.com/data.parquet')",
            ("https://example.com/data.parquet",),
            id="remote",
        ),
    ],
)
def test_extract_duckdb_file_paths_pre_28_sqlglot_fallback(
    ddl: str, expected: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the sqlglot<28 branch on any installed sqlglot version.

    Pre-28 sqlglot had no typed ``ReadParquet`` node and parsed
    ``read_parquet()`` into an ``Anonymous`` func. Simulate that world by
    dropping the duckdb parser mapping (so the tree carries ``Anonymous``
    nodes) and nulling ``exp.ReadParquet`` (so the extractor takes the
    Anonymous-name-matching branch), then assert path extraction is identical.
    """
    monkeypatch.setattr(
        DuckDB.Parser,
        "FUNCTIONS",
        {k: v for k, v in DuckDB.Parser.FUNCTIONS.items() if k != "READ_PARQUET"},
    )
    monkeypatch.setattr(sqlglot.exp, "ReadParquet", None, raising=False)

    assert _extract_duckdb_file_paths(ddl) == expected


# --- multi-path cache-key invalidation -------------------------------------


def test_duckdb_multi_path_cache_key_invalidates_on_file_change(tmp_path):
    """ParquetCache key changes when one of multiple parquet files backing a view changes."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0]})
    path1 = tmp_path / "part1.parquet"
    path2 = tmp_path / "part2.parquet"
    df.to_parquet(path1)
    df.to_parquet(path2)

    con = xo.duckdb.connect()
    con.raw_sql(
        f"CREATE VIEW test_view AS SELECT * FROM read_parquet(['{path1}', '{path2}'])"
    )
    cache = ParquetCache.from_kwargs(
        source=con, relative_path="cache", base_path=tmp_path
    )
    key_before = cache.calc_key(con.table("test_view"))

    # Modify only path1 — cache key must change even though path2 is unchanged.
    df.iloc[:1].to_parquet(path1)

    con2 = xo.duckdb.connect()
    con2.raw_sql(
        f"CREATE VIEW test_view AS SELECT * FROM read_parquet(['{path1}', '{path2}'])"
    )
    cache2 = ParquetCache.from_kwargs(
        source=con2, relative_path="cache", base_path=tmp_path
    )
    key_after = cache2.calc_key(con2.table("test_view"))

    assert key_before != key_after


def test_xorq_multi_csv_path_cache_key_invalidates_on_file_change(tmp_path):
    """ParquetCache key changes when one of multiple CSV files backing an xorq table changes."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0]})
    path1 = tmp_path / "part1.csv"
    path2 = tmp_path / "part2.csv"
    df.to_csv(path1, index=False)
    df.to_csv(path2, index=False)

    con = xo.connect()
    con.read_csv([path1, path2], table_name="t")
    cache = ParquetCache.from_kwargs(
        source=con, relative_path="cache", base_path=tmp_path
    )
    key_before = cache.calc_key(con.table("t"))

    df.iloc[:1].to_csv(path1, index=False)

    con2 = xo.connect()
    con2.read_csv([path1, path2], table_name="t")
    cache2 = ParquetCache.from_kwargs(
        source=con2, relative_path="cache", base_path=tmp_path
    )
    key_after = cache2.calc_key(con2.table("t"))

    assert key_before != key_after


# --- HTTP-backed table stability -------------------------------------------

_ASTRONAUTS_CSV_URL = (
    "https://raw.githubusercontent.com/ibis-project/testing-data/"
    "refs/heads/master/csv/astronauts.csv"
)


def _duckdb_http_csv_table():
    con = xo.duckdb.connect()
    con.read_csv(_ASTRONAUTS_CSV_URL, table_name="t")
    return con.table("t")


@pytest.mark.parametrize("make_table", [_duckdb_http_csv_table], ids=["duckdb"])
def test_http_csv_token_is_stable(make_table):
    """Token for an HTTP-backed CSV table is deterministic across repeated tokenization.

    Only DuckDB is exercised here: xorq/DataFusion strips scheme+host from HTTP
    URLs, rendering them as local-looking paths that ``_normalize_path_stat``
    cannot resolve (covered by the older xfail test in test_dask_normalize).
    """
    assert tokenize(make_table()) == tokenize(make_table())


class _HeadOnlyHandler(BaseHTTPRequestHandler):
    """Answer HEAD with whatever headers the server currently holds."""

    def do_HEAD(self):
        self.send_response(200)
        for name, value in self.server.headers.items():
            self.send_header(name, value)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def head_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HeadOnlyHandler)
    server.headers = {}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_modification_time_key_tracks_etag(head_server):
    """A server that validates by ETag alone must re-key when the ETag changes.

    Cloudflare-style responses carry an ETag but no Last-Modified or
    Content-Length; the modification-time key has to see the ETag or the
    cache serves stale rows forever.
    """
    host, port = head_server.server_address
    expr = xo.deferred_read_csv(
        f"http://{host}:{port}/data.csv",
        con=xo.connect(),
        schema=xo.schema({"a": "int64"}),
    )
    strategy = ModificationTimeStrategy()

    def key_for(etag):
        head_server.headers = {"ETag": etag, "Content-Type": "text/csv"}
        return strategy.calc_key(expr)

    assert key_for('"v1"') == key_for('"v1"')
    assert key_for('"v1"') != key_for('"v2"')


class _NotFoundHandler(BaseHTTPRequestHandler):
    """404 everything, after redirecting ``/redirect.csv`` to a presigned-looking
    URL (whose signature an HTTPError would hold in ``.url``)."""

    def do_HEAD(self):
        match self.path:
            case "/redirect.csv":
                self.send_response(302)
                self.send_header("Location", "/data.csv?X-Amz-Signature=REDIRECTSIG")
            case "/redirect-file.csv":
                # urllib refuses the scheme and quotes the target URL in its
                # error text
                self.send_response(302)
                self.send_header("Location", "file:///x/a.csv?sig=FILESIG&u=1")
            case "/drop.csv":
                self.close_connection = True
                return
            case echoed if echoed.startswith("/echo-reason.csv"):
                # a reason phrase that echoes the request target, query included
                self.send_response(404, f"no such key {self.path}")
            case _:
                self.send_response(404)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def not_found_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _NotFoundHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# how the query of http://host/a.csv?sig=SECRET prints, redacted
_HEAD_MARKER = f"<redacted:{hashlib.sha256(b'sig=SECRET').hexdigest()[:8]}>"

_HEAD_SECRETS = frozenset(
    (
        "USERNAME",
        "PASSWORD",
        "PASS",
        "WORD",
        "SIGNATURE",
        "FRAGMENT",
        "REDIRECTSIG",
        "FILESIG",
    )
)


@pytest.mark.parametrize(
    ("userinfo", "file_and_tail"),
    (
        pytest.param(
            "", "data.csv?X-Amz-Signature=SIGNATURE#FRAGMENT", id="query-fragment"
        ),
        pytest.param("USERNAME:PASSWORD@", "data.csv", id="userinfo"),
        # urllib reads PASS as a port and quotes it in InvalidURL
        pytest.param(
            "USERNAME:PASS/WORD@", "data.csv", id="userinfo-password-with-slash"
        ),
        # the 404 comes from the redirect target, carrying REDIRECTSIG
        pytest.param("", "redirect.csv", id="redirect-to-presigned"),
        # urllib's error text quotes the file:// target, carrying FILESIG
        pytest.param("", "redirect-file.csv", id="redirect-text-names-a-url"),
    ),
)
def test_http_head_failure_message_carries_no_credentials(
    not_found_server, userinfo, file_and_tail
):
    """A failed HEAD, issued while tokenizing an http read, names the URL
    without its query, fragment or userinfo; no urllib exception (whose
    ``.url`` holds the URL) is chained to it."""
    host, port = not_found_server.server_address
    expr = xo.deferred_read_csv(
        f"http://{userinfo}{host}:{port}/{file_and_tail}",
        con=xo.connect(),
        schema=xo.schema({"a": "int64"}),
    )

    with pytest.raises(OSError, match="failed to HEAD") as excinfo:
        ModificationTimeStrategy().calc_key(expr)

    exc = excinfo.value
    assert f"{host}:{port}/{file_and_tail.partition('?')[0]}" in str(exc)
    assert exc.__cause__ is None
    assert exc.__context__ is None
    shown = (
        "".join(traceback.format_exception(exc)),
        repr((exc.args, exc.filename, exc.filename2, vars(exc))),
    )
    assert not _HEAD_SECRETS & {
        word for text in shown for word in re.findall(r"\w+", text)
    }


def test_http_head_dropped_connection_is_not_an_invalid_url(not_found_server):
    """A server that closes the connection without answering is reported as a
    server failure, not as a malformed URL."""
    host, port = not_found_server.server_address

    with pytest.raises(OSError, match="failed to HEAD") as excinfo:
        _normalize_path_stat(f"http://{host}:{port}/drop.csv")

    assert str(excinfo.value).endswith("metadata: RemoteDisconnected")
    assert excinfo.value.__context__ is None


@pytest.fixture
def echo_peer():
    """A peer that is not an HTTP server: it answers with the request line."""
    listener = socket.create_server(("127.0.0.1", 0))

    def answer():
        conn, _ = listener.accept()
        with conn:
            conn.sendall(conn.recv(65536).split(b"\r\n")[0] + b"\r\n")

    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()
    finally:
        listener.close()
        thread.join(timeout=5)


def test_http_head_echoed_request_line_is_not_printed(echo_peer):
    """A garbage status line that echoes the request line (query and all) is
    named by its kind, not printed."""
    host, port = echo_peer

    with pytest.raises(OSError, match="failed to HEAD") as excinfo:
        _normalize_path_stat(f"http://{host}:{port}/a.csv?X-Amz-Signature=SIGSECRET")

    assert str(excinfo.value).endswith("metadata: BadStatusLine")
    assert "SIGSECRET" not in str(excinfo.value)


def test_http_head_reason_phrase_is_not_printed(not_found_server):
    """An HTTP error is named by its status code: the reason phrase, which the
    server chooses and can echo the request target, is left out."""
    host, port = not_found_server.server_address

    with pytest.raises(OSError, match="failed to HEAD") as excinfo:
        _normalize_path_stat(
            f"http://{host}:{port}/echo-reason.csv?X-Amz-Signature=SIGSECRET"
        )

    assert str(excinfo.value).endswith("metadata: HTTP Error 404")
    assert "SIGSECRET" not in str(excinfo.value)


@pytest.mark.parametrize(
    ("make_error", "reason"),
    (
        pytest.param(
            lambda url: urllib.error.URLError(f"cannot reach {url}"),
            f"<urlopen error cannot reach http://host/a.csv?{_HEAD_MARKER}>",
            id="url-error-naming-the-path",
        ),
        pytest.param(
            # a file name other than the path: redacted on its own
            lambda url: OSError(2, "No such file", "/cache/a.csv?sig=OTHER"),
            "[Errno 2] No such file: '/cache/a.csv?sig="
            f"<redacted:{hashlib.sha256(b'OTHER').hexdigest()[:8]}>'",
            id="os-error-naming-a-file",
        ),
        pytest.param(lambda url: OSError(), "OSError", id="os-error-without-text"),
    ),
)
def test_http_head_local_failure_text(monkeypatch, make_error, reason):
    """A local failure keeps its own text, any URL in it redacted, and falls
    back to its class name when it has none."""
    url = "http://host/a.csv?sig=SECRET"

    def fail(*args, **kwargs):
        raise make_error(url)

    monkeypatch.setattr(urllib.request, "urlopen", fail)

    with pytest.raises(OSError, match="failed to HEAD") as excinfo:
        _normalize_path_stat(url)

    assert str(excinfo.value).endswith(f"metadata: {reason}")


@pytest.mark.parametrize(
    "url",
    (
        # urllib's Request rejects it with a ValueError
        pytest.param("http://[::1/a?sig=SECRET", id="value-error"),
        # http.client reads PASS as a port and raises InvalidURL before
        # connecting
        pytest.param("http://user:PASS/SECRET@127.0.0.1:9/a.csv", id="invalid-url"),
    ),
)
def test_http_head_malformed_url_raises_the_head_failure(url):
    """A URL urllib or http.client rejects still raises the failed-HEAD
    error, its secret redacted, rather than their own exception."""
    with pytest.raises(OSError, match="failed to HEAD") as excinfo:
        _normalize_path_stat(url)

    assert str(excinfo.value).endswith("invalid URL")
    assert "SECRET" not in str(excinfo.value)
    assert excinfo.value.__context__ is None


def test_missing_local_path_message_carries_no_credentials(tmp_path):
    """A missing local path is named redacted in its FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="local path does not exist") as excinfo:
        _normalize_path_stat(f"{tmp_path}/absent.csv?sig=SECRET")

    assert "SECRET" not in str(excinfo.value)


def test_dasher_tokenize_dunder_is_invoked():
    """xorq_dasher's fallback rule must consult ``__dasher_tokenize__``.

    Cache, ParquetStorage, SourceStorage, GCStorage and others rely on it
    for their cache keys.
    """

    assert tokenize(Probe("same")) == tokenize(Probe("same"))
    assert tokenize(Probe("same")) != tokenize(Probe("different"))


def test_opaque_placeholders_are_content_addressed(tmp_path):
    """Each opaque arm in ``_xorq_opaque_to_placeholder`` should produce a
    stable, schema-derived placeholder — re-constructing the same expr in a
    fresh process must produce the same token (no ``id()`` leakage)."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    path = tmp_path / "data.parquet"
    df.to_parquet(path)

    def build_cached():
        return (
            xo.connect().read_parquet(path, table_name="t").filter(xo._.a > 0).cache()
        )

    def build_remote():
        src = xo.connect()
        src.create_table("t", df)
        return src.table("t").into_backend(xo.connect(), name="t_remote")

    def build_param():
        threshold = xo.param("threshold", "float64", default=1.5)
        return xo.table([("x", "float64")], name="t").filter(xo._.x > threshold)

    for build in (build_cached, build_remote, build_param):
        assert tokenize(build()) == tokenize(build())


def test_normalize_computed_kwargs_expr_is_data_free(tmp_path: pathlib.Path) -> None:
    """``_normalize_computed_kwargs_expr`` is free of ``InMemoryTable`` data
    (ADR-0010) -- two cked expressions with the same shape but different
    contents must produce identical helper output, including when the data
    sits under a ``CachedNode`` as it does for ``fit(..., cache=...)``."""
    cache = ParquetCache.from_kwargs(base_path=tmp_path)

    def _cke(values: list[int]) -> Expr:
        return xo.memtable(pd.DataFrame({"x": values})).filter(xo._.x > 0)

    assert _normalize_computed_kwargs_expr(
        _cke([1, 2, 3])
    ) == _normalize_computed_kwargs_expr(_cke([10, 20, 30]))
    assert _normalize_computed_kwargs_expr(
        _cke([1, 2, 3]).cache(cache)
    ) == _normalize_computed_kwargs_expr(_cke([10, 20, 30]).cache(cache))


def _train(df: pd.DataFrame) -> bytes:
    return pickle.dumps({"trained": True})


def _predict(model: bytes, df: pd.DataFrame) -> list[float]:
    return [0.0] * len(df)


def _double(df: pd.DataFrame) -> pd.Series:
    return df["b"] * 2


def _predict_op(t: Expr, train_on: Expr, cache: ParquetCache | None) -> ScalarUDF:
    """A prediction over ``t`` from a model fit on ``train_on``, shaped as
    ``fit_lib`` builds it: with a cache, the model is a cached table."""
    model_udaf = agg.pandas_df(
        fn=_train, schema=train_on.schema(), return_type=dt.binary, name="mymodel"
    )
    model = model_udaf.on_expr(train_on)
    if cache is not None:
        model = model.as_table().cache(cache=cache)
    predict_udf = make_pandas_expr_udf(
        computed_kwargs_expr=model,
        fn=_predict,
        schema=t.schema(),
        return_type=dt.float64,
        name="mypredict",
    )
    return predict_udf(*(t[name] for name in t.schema())).op()


@pytest.mark.parametrize(
    "cached",
    [pytest.param(False, id="uncached"), pytest.param(True, id="cached")],
)
@pytest.mark.parametrize(
    "relation",
    [
        pytest.param(lambda t, u, k: t.filter(t.a < k), id="filter"),
        pytest.param(lambda t, u, k: t.order_by(t.a).limit(k), id="order_by_limit"),
        pytest.param(
            lambda t, u, k: t.join(u.filter(u.a < k), "a").select("a", "b"),
            id="join",
        ),
    ],
)
def test_scalar_udf_token_tracks_computed_kwargs_relations(
    tmp_path: pathlib.Path, cached: bool, relation: Callable
) -> None:
    """Two models fit on different relations over the same tables share every
    leaf, so only the relational ops between the leaves and the fit tell their
    predictions apart; a fit on the same relation rebuilt must still match."""
    cache = ParquetCache.from_kwargs(base_path=tmp_path) if cached else None
    con = xo.connect()
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    t, u = con.register(frame, "t"), con.register(frame, "u")

    low = _predict_op(t, relation(t, u, 2), cache)
    high = _predict_op(t, relation(t, u, 3), cache)
    assert tokenize(low) != tokenize(high)
    assert tokenize(low) == tokenize(_predict_op(t, relation(t, u, 2), cache))


def test_snapshot_cache_key_tracks_computed_kwargs_relations(
    tmp_path: pathlib.Path,
) -> None:
    """The snapshot strategy hashes with its own data-blind rules, which reach
    the model expression through ``_current_hasher``; those must see the
    training filter too."""
    con = xo.connect()
    t = con.register(pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]}), "t")
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path, source=con)

    def _key(train_on: Expr) -> str:
        predicted = _predict_op(t, train_on, cache).to_expr()
        return t.mutate(p=predicted).cache(cache).ls.get_key()

    assert _key(t.filter(t.a < 2)) != _key(t.filter(t.a >= 2))
    assert _key(t.filter(t.a < 2)) == _key(t.filter(t.a < 2))


def test_scalar_udf_token_tracks_nested_computed_kwargs_relations() -> None:
    """A second step trained on the first step's predictions must see the
    first step's training filter: the structure contract holds transitively."""
    t = xo.connect().register(pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]}), "t")

    def _two_steps(first_filter: Expr) -> ScalarUDF:
        first = _predict_op(t, t.filter(first_filter), None)
        return _predict_op(t, t.mutate(p=first.to_expr()), None)

    assert tokenize(_two_steps(t.a < 2)) != tokenize(_two_steps(t.a >= 2))
    assert tokenize(_two_steps(t.a < 2)) == tokenize(_two_steps(t.a < 2))


def test_nested_computed_kwargs_token_stable_across_unnamed_udf_builds() -> None:
    """A first step trained through a UDF given no name, nested under a second
    step, must not give the second step a new token on every build."""
    t = xo.connect().register(pd.DataFrame({"b": [4.0, 5.0, 6.0]}), "t")

    def _two_steps() -> ScalarUDF:
        doubled = make_pandas_udf(_double, schema=t.schema(), return_type=dt.float64)
        first = _predict_op(t, t.mutate(c=doubled(t.b)), None)
        return _predict_op(t, t.mutate(p=first.to_expr()), None)

    assert tokenize(_two_steps()) == tokenize(_two_steps())


@pytest.mark.parametrize(
    "cached",
    [pytest.param(False, id="uncached"), pytest.param(True, id="cached")],
)
@pytest.mark.parametrize(
    "source",
    [
        pytest.param("unnamed_udf", id="unnamed_udf"),
        pytest.param("memtable", id="memtable"),
    ],
)
def test_computed_kwargs_token_stable_across_builds(
    tmp_path: pathlib.Path, source: str, cached: bool
) -> None:
    """A UDF given no name compiles to a counter-suffixed name and a memtable
    to a random one, so a model trained through either must not take a new
    token on every build -- under a cache too, where the model expression is
    a ``CachedNode``'s parent."""
    cache = ParquetCache.from_kwargs(base_path=tmp_path) if cached else None
    t = xo.connect().register(pd.DataFrame({"b": [4.0, 5.0, 6.0]}), "t")

    def _build() -> ScalarUDF:
        match source:
            case "unnamed_udf":
                doubled = make_pandas_udf(
                    _double, schema=t.schema(), return_type=dt.float64
                )
                train_on = t.mutate(c=doubled(t.b))
            case "memtable":
                train_on = xo.memtable(pd.DataFrame({"b": [4.0, 5.0, 6.0]}))
        return _predict_op(t, train_on, cache)

    assert tokenize(_build()) == tokenize(_build())


@pytest.mark.parametrize(
    "cached",
    [pytest.param(False, id="uncached"), pytest.param(True, id="cached")],
)
def test_computed_kwargs_token_compiles_with_the_training_backend(
    tmp_path: pathlib.Path, cached: bool
) -> None:
    """The structural hash compiles the model expression with its own backend:
    duckdb compiles a seeded sample, which the default backend refuses."""
    cache = ParquetCache.from_kwargs(base_path=tmp_path) if cached else None
    t = xo.duckdb.connect().create_table(
        "t", pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    )
    tokenize(_predict_op(t, t.sample(0.5, seed=7), cache))


# NOTE: test_replace_nodes_raises_on_unhandled_opaque was removed: it guarded
# against ``opaque_ops`` drifting from ``replace_nodes``'s match arms, drift
# that is now impossible by construction (both derive from OPAQUE_SPECS and
# resolve via the same isinstance lookup). Its structural replacements live in
# test_graph_utils.py: test_opaque_ops_matches_opaque_edges and
# test_opaque_ops_mutually_non_subclassing.


# --- _gap_rules normalizers ------------------------------------------------


def test_normalize_methodcaller_no_kwargs():
    mc = operator.methodcaller("upper")
    result = normalize_methodcaller(mc)
    assert result == ("operator.methodcaller", "upper", (), {})


def test_normalize_methodcaller_positional_args_only():
    mc = operator.methodcaller("startswith", "foo", 1)
    result = normalize_methodcaller(mc)
    assert result == ("operator.methodcaller", "startswith", ("foo", 1), {})


def test_normalize_methodcaller_with_kwargs():
    mc = operator.methodcaller("encode", encoding="utf-8")
    result = normalize_methodcaller(mc)
    assert result[0] == "operator.methodcaller"
    assert result[1] == "encode"
    assert result[2] == ()
    assert result[3] == {"encoding": "utf-8"}


def test_methodcaller_reduce_shape_no_args():
    """Guard: __reduce__ for methodcaller(name) returns (cls, (name,)).

    _extract_methodcaller_fields relies on this shape.  If a Python upgrade
    changes it, this test fails loudly instead of silently mis-extracting fields.
    """
    mc = operator.methodcaller("upper")
    reduced = mc.__reduce__()
    assert len(reduced) == 2
    constructor, args = reduced
    assert constructor is operator.methodcaller
    assert args == ("upper",)


def test_methodcaller_reduce_shape_positional_args():
    """Guard: __reduce__ for methodcaller(name, *args) returns (cls, (name, *args))."""
    mc = operator.methodcaller("startswith", "foo", 1)
    reduced = mc.__reduce__()
    assert len(reduced) == 2
    constructor, args = reduced
    assert constructor is operator.methodcaller
    assert args == ("startswith", "foo", 1)


def test_methodcaller_reduce_shape_kwargs():
    """Guard: __reduce__ for methodcaller(name, **kw) wraps constructor in functools.partial."""
    mc = operator.methodcaller("encode", encoding="utf-8")
    reduced = mc.__reduce__()
    assert len(reduced) == 2
    constructor, args = reduced
    assert isinstance(constructor, functools.partial)
    assert constructor.func is operator.methodcaller
    assert constructor.args == ("encode",)
    assert constructor.keywords == {"encoding": "utf-8"}
    assert args == ()


def test_normalize_pandas_series_delegates_to_dataframe():
    series = pd.Series([1, 2, 3], name="x")
    result = normalize_pandas_series(series)
    assert result[0] == "pandas.Series"
    assert result[1] == "x"
    inner = result[2]
    assert inner[0] == "pandas.DataFrame"


def test_normalize_pandas_series_same_data_same_hash():
    s1 = pd.Series([1, 2, 3], name="x")
    s2 = pd.Series([1, 2, 3], name="x")
    assert normalize_pandas_series(s1) == normalize_pandas_series(s2)


def test_normalize_pandas_series_different_data_different_hash():
    s1 = pd.Series([1, 2, 3], name="x")
    s2 = pd.Series([1, 2, 4], name="x")
    assert normalize_pandas_series(s1) != normalize_pandas_series(s2)


def test_normalize_slice_full():
    assert normalize_slice(slice(1, 10, 2)) == ("slice", 1, 10, 2)


def test_normalize_slice_stop_only():
    assert normalize_slice(slice(5)) == ("slice", None, 5, None)


def test_normalize_slice_all_none():
    assert normalize_slice(slice(None)) == ("slice", None, None, None)


def test_normalize_slice_negative_indices():
    assert normalize_slice(slice(-3, -1)) == ("slice", -3, -1, None)


def test_normalize_ibis_schema_empty():
    assert normalize_ibis_schema(xo.schema({})) == ("ibis.Schema", ())


def test_normalize_ibis_schema_simple():
    result = normalize_ibis_schema(xo.schema({"a": "int64", "b": "string"}))
    assert result == ("ibis.Schema", (("a", "int64"), ("b", "string")))


def test_normalize_ibis_schema_preserves_column_order():
    result = normalize_ibis_schema(xo.schema({"z": "float64", "a": "int64"}))
    assert [name for name, _ in result[1]] == ["z", "a"]


def test_normalize_ibis_schema_complex_types_not_collapsed():
    # pandas to_pandas() collapses both to dtype('O'), but str(dtype) preserves info
    result_decimal = normalize_ibis_schema(xo.schema({"x": dt.Decimal(12, 3)}))
    result_array = normalize_ibis_schema(xo.schema({"x": dt.Array(dt.int64)}))
    assert result_decimal != result_array


def test_normalize_ibis_schema_decimal_precision_distinguishes():
    result_a = normalize_ibis_schema(xo.schema({"x": dt.Decimal(10, 2)}))
    result_b = normalize_ibis_schema(xo.schema({"x": dt.Decimal(12, 3)}))
    assert result_a != result_b


def test_normalize_pandas_dataframe_returns_pa_table():
    """normalize_pandas_dataframe returns a raw pa.Table for the registered
    pa.Table rule (``_canonical.normalize_pyarrow_table_canonical``) to hash."""
    df = pd.DataFrame({"a": [1, 2, 3]})
    result = normalize_pandas_dataframe(df)
    assert result[0] == "pandas.DataFrame"
    assert isinstance(result[3], pa.Table)


# --- _parent_token on deep chains -------------------------------------------


def test_parent_token_raises_rather_than_substituting_a_hash(monkeypatch):
    """A hash is the full one or an error: no substitute whose value depends on
    how much stack the caller left."""
    monkeypatch.setattr(dasher, "HASHER", BombHasher())

    with pytest.raises(RecursionError, match="synthetic"):
        _parent_token(MockOp())


def _frames_in_use() -> int:
    frame, count = inspect.currentframe(), 0
    while frame is not None:
        count, frame = count + 1, frame.f_back
    return count


def _tokenize_from(expr: Expr, frames: int) -> str:
    """``tokenize(expr)``, called *frames* calls further down the stack."""
    return _tokenize_from(expr, frames - 1) if frames else tokenize(expr)


@contextlib.contextmanager
def _stack_room(frames: int):
    """Lower the recursion limit to *frames* above the caller's stack."""
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(_frames_in_use() + frames)
    try:
        yield
    finally:
        sys.setrecursionlimit(limit)


def _hop_chain(hops: int) -> Expr:
    t = xo.connect().create_table("prices", {"shop": [1, 2], "price": [1.0, 2.0]})
    for i in range(hops):
        t = t.into_backend(xo.connect(), name=f"hop_{i}").mutate(price=xo._.price + 1)
    return t


def _cache_chain(levels: int) -> Expr:
    t = xo.memtable({"shop": [1, 2], "price": [1.0, 2.0]})
    for _ in range(levels):
        t = t.mutate(price=xo._.price + 1).cache(ParquetCache.from_kwargs())
    return t


@pytest.mark.parametrize(
    "make_chain",
    (
        pytest.param(_hop_chain, id="into_backend"),
        pytest.param(_cache_chain, id="cache"),
    ),
)
def test_deep_chain_hashes_the_same_at_any_call_depth(make_chain):
    """Each level of a chain is hashed in a fixed number of frames, so the token
    does not depend on the caller's depth. A lowered recursion limit stands in
    for a long chain: 30 levels used to need about 450 frames, and now hash
    within 100, so 300 frames of room, and then 200, are enough."""
    expr = make_chain(30)
    expected = tokenize(expr)

    with _stack_room(300):
        tokens = {_tokenize_from(expr, frames) for frames in (0, 100)}

    assert tokens == {expected}


def test_a_cached_node_with_a_node_parent_hashes_like_an_expr_parent():
    """``CachedNode.parent`` may hold a node: it hashes as its expression does."""
    t = xo.memtable({"shop": [1, 2], "price": [1.0, 2.0]}).mutate(price=xo._.price + 1)
    cached = t.cache(ParquetCache.from_kwargs()).op()
    fields = dict(zip(cached.__argnames__, cached.__args__))
    with_node_parent = rel.CachedNode(**fields | {"parent": t.op()})

    assert tokenize(with_node_parent.to_expr()) == tokenize(cached.to_expr())


# --- expr_metadata / compute_expr_token ------------------------------------


def test_expr_metadata_round_trip_memtable():
    """tokenize(expr) == compute_expr_token(structural_hash, slot_hashes)."""
    t = xo.memtable({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    expr = t.filter(t.x > 1)
    token = tokenize(expr)
    meta = expr_metadata(expr)

    assert meta["version"] == 4
    assert isinstance(meta["structural_hash"], str)
    assert len(meta["slots"]) >= 1

    recomputed = compute_expr_token(
        meta["structural_hash"], tuple(s["hash"] for s in meta["slots"])
    )
    assert recomputed == token


def test_expr_metadata_round_trip_parquet(tmp_path):
    """Round-trip works for file-backed expressions (Read + DatabaseTable)."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    path = tmp_path / "data.parquet"
    df.to_parquet(path)

    con = xo.connect()
    t = con.read_parquet(path, table_name="rt_test")
    expr = t.filter(t.a > 1)

    token = tokenize(expr)
    meta = expr_metadata(expr)
    recomputed = compute_expr_token(
        meta["structural_hash"], tuple(s["hash"] for s in meta["slots"])
    )
    assert recomputed == token


def test_expr_metadata_round_trip_deferred_read(tmp_path):
    """Round-trip works for deferred reads (Read slots)."""
    df = pd.DataFrame({"a": [10, 20, 30]})
    path = tmp_path / "deferred.parquet"
    df.to_parquet(path)

    con = xo.connect()
    t = xo.deferred_read_parquet(str(path), con, table_name="dr_test")

    token = tokenize(t)
    meta = expr_metadata(t)
    assert any(s["kind"] == "Read" for s in meta["slots"])

    recomputed = compute_expr_token(
        meta["structural_hash"], tuple(s["hash"] for s in meta["slots"])
    )
    assert recomputed == token


def test_expr_metadata_structural_hash_stable_across_data(parquet_dir):
    """Same query shape on identically-named tables → same structural hash."""
    con = xo.connect()
    t1 = con.read_parquet(
        parquet_dir / "astronauts.parquet",
        table_name="data",
    )
    t2 = con.read_parquet(
        parquet_dir / "batting.parquet",
        table_name="data",
    )
    meta1 = expr_metadata(t1.head(10))
    meta2 = expr_metadata(t2.head(10))
    assert meta1["structural_hash"] == meta2["structural_hash"]
    assert meta1["slots"][0]["hash"] != meta2["slots"][0]["hash"]


def test_expr_metadata_slot_hash_changes_on_file_edit(tmp_path):
    """Editing the backing file changes the slot hash but not the structural hash."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    path = tmp_path / "data.parquet"
    df.to_parquet(path)

    con = xo.connect()
    meta_before = expr_metadata(con.read_parquet(path, table_name="t"))

    df.iloc[:1].to_parquet(path)
    con2 = xo.connect()
    meta_after = expr_metadata(con2.read_parquet(path, table_name="t"))

    assert meta_before["structural_hash"] == meta_after["structural_hash"]
    assert meta_before["slots"][0]["hash"] != meta_after["slots"][0]["hash"]


def test_expr_metadata_structural_hash_changes_on_udf_edit():
    """Changing a UDF's function body changes structural_hash but not slot hashes."""

    def train(df):
        return pickle.dumps({"trained": True})

    def predict_v1(model, df):
        return [0.0] * len(df)

    def predict_v2(model, df):
        return [1.0] * len(df)

    def _build(predict_fn):
        t = xo.memtable({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
        schema = t[("a", "b")].schema()
        model_udaf = agg.pandas_df(
            fn=train, schema=schema, return_type=dt.binary, name="mymodel"
        )
        predict_udf = make_pandas_expr_udf(
            computed_kwargs_expr=model_udaf.on_expr(t),
            fn=predict_fn,
            schema=schema,
            return_type=dt.float64,
            name="mypredict",
        )
        return predict_udf(t.a, t.b)

    meta_v1 = expr_metadata(_build(predict_v1))
    meta_v2 = expr_metadata(_build(predict_v2))

    assert meta_v1["structural_hash"] != meta_v2["structural_hash"]
    v1_slot_hashes = [s["hash"] for s in meta_v1["slots"]]
    v2_slot_hashes = [s["hash"] for s in meta_v2["slots"]]
    assert v1_slot_hashes == v2_slot_hashes


def test_expr_metadata_schema_validation():
    """Returned metadata has the expected schema."""
    t = xo.memtable({"x": [1]})
    meta = expr_metadata(t)

    assert set(meta.keys()) == {"version", "structural_hash", "slots"}
    for slot in meta["slots"]:
        assert set(slot.keys()) == {"index", "kind", "name", "hash"}
        assert isinstance(slot["index"], int)
        assert slot["kind"] in ("Read", "DatabaseTable", "InMemoryTable")
        assert isinstance(slot["name"], str)
        assert isinstance(slot["hash"], str) and len(slot["hash"]) == 32


def test_compute_expr_token_minimal_env():
    """compute_expr_token works with only xxhash + struct (no xorq import)."""
    from xorq.common.utils.dasher._recompute import (  # noqa: PLC0415
        compute_expr_token as _standalone,
    )

    structural = "a" * 32
    slots = ("b" * 32, "c" * 32)
    result = _standalone(structural, slots)
    assert isinstance(result, str) and len(result) == 32

    # Deterministic
    assert _standalone(structural, slots) == result

    # Different inputs → different output
    assert _standalone(structural, ("d" * 32, "c" * 32)) != result


def test_recompute_encode_is_dasher_core():
    """When xorq_dasher is installed, _recompute._encode IS the dasher import."""
    from xorq_dasher.core import _encode as _dasher_encode  # noqa: PLC0415

    from xorq.common.utils.dasher._recompute import (  # noqa: PLC0415
        _encode as _recompute_encode,
    )

    assert _recompute_encode is _dasher_encode


def test_recompute_fallback_encode_matches_dasher_core():
    """_encode_fallback must match xorq_dasher.core._encode for all primitive types."""
    from xorq_dasher.core import _encode as _dasher_encode  # noqa: PLC0415

    from xorq.common.utils.dasher._recompute import (  # noqa: PLC0415
        _encode_fallback,
    )

    cases = [
        None,
        True,
        False,
        0,
        42,
        -7,
        3.14,
        float("nan"),
        float("inf"),
        float("-inf"),
        "",
        "hello",
        b"bytes",
        (),
        ("a", 1, None, (True, -3, 2.0, b"\xff")),
        ("ibis.Expr.v4", "a" * 32, "b" * 32, "c" * 32),
    ]
    for obj in cases:
        assert _encode_fallback(obj) == _dasher_encode(obj), f"mismatch for {obj!r}"


def test_expr_metadata_multi_path_read_slot_name(tmp_path):
    """Read node with a tuple-valued read_path produces a comma-joined slot name."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0]})
    path1 = tmp_path / "part1.csv"
    path2 = tmp_path / "part2.csv"
    df.to_csv(path1, index=False)
    df.to_csv(path2, index=False)

    read = _make_read(
        (
            ("hash_path", (str(path1), str(path2))),
            ("read_path", (str(path1), str(path2))),
        )
    )
    meta = expr_metadata(read.to_expr())

    read_slots = [s for s in meta["slots"] if s["kind"] == "Read"]
    assert len(read_slots) == 1
    name = read_slots[0]["name"]
    assert str(path1) in name
    assert str(path2) in name
    assert ", " in name


def test_expr_metadata_zero_slot_scalar():
    """Pure scalar expr has no data leaves → slots == [], round-trip holds."""
    expr = (xo.literal(1) + 2).name("x")
    token = tokenize(expr)
    meta = expr_metadata(expr)

    assert meta["version"] == 4
    assert meta["slots"] == []
    assert isinstance(meta["structural_hash"], str)
    assert compute_expr_token(meta["structural_hash"], ()) == token


@requires_sklearn
def test_extra_rules_fqn_strings() -> None:
    """Guard against class relocations silently breaking hardcoded FQN strings."""
    expected = {
        "functools._lru_cache_wrapper": functools._lru_cache_wrapper,
        "functools.partial": functools.partial,
        "builtins.builtin_function_or_method": types.BuiltinFunctionType,
        "builtins.slice": slice,
        "builtins.property": property,
        "toolz.functoolz.Compose": toolz.functoolz.Compose,
        "toolz.functoolz.curry": toolz.curry,
        "toolz.functoolz.excepts": toolz.functoolz.excepts,
        "operator.methodcaller": operator.methodcaller,
        "xorq.vendor.ibis.expr.operations.relations.DatabaseTable": DatabaseTable,
        "xorq.expr.relations.Read": rel.Read,
        "xorq.vendor.ibis.expr.types.core.Expr": Expr,
        "xorq.vendor.ibis.expr.schema.Schema": Schema,
        "xorq.vendor.ibis.expr.operations.udf.ScalarUDF": ScalarUDF,
        "pyarrow.lib.Table": pa.Table,
        "numpy.dtype": np.dtype,
        "pandas.core.series.Series": pd.Series,
        "pandas.core.frame.DataFrame": pd.DataFrame,
        "xorq.common.utils.toolz_utils.curry": xo_curry,
        "sklearn.utils._param_validation._Constraint": _SklearnConstraint,
        "sklearn.utils._param_validation.Hidden": _SklearnHidden,
        "builtins.object": object,
    }
    # Checked only where its driver extra is installed. Keyed on a string so
    # that the fqn is still compared against production below in every job,
    # and only the class-identity half is conditional.
    if (redshift_cls := redshift_backend()) is not None:
        expected[REDSHIFT_BACKEND_FQN] = redshift_cls

    for literal, cls in expected.items():
        assert fqn(cls) == literal, (
            f"FQN drift: {cls!r} moved from {literal!r} to {fqn(cls)!r}; "
            f"update the string in _EXTRA_RULES"
        )

    production_fqns = {fqn_str for fqn_str, _ in _EXTRA_RULES}
    unchecked = production_fqns - set(expected)
    assert unchecked <= {REDSHIFT_BACKEND_FQN}, (
        f"test/production mismatch: {production_fqns.symmetric_difference(set(expected))}"
    )
    assert not (set(expected) - production_fqns), (
        f"test names rules production does not register: {set(expected) - production_fqns}"
    )


@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "1.25.0",
    reason="before numpy 1.25, np.mean is a plain function whose closure holds "
    "itself, and the function rule recurses on it",
)
def test_numpy_array_function_dispatchers_tokenize() -> None:
    t = xo.connect().register(pd.DataFrame({"x": [1.0, 2.0]}), "t")

    def make_expr(reduce: Callable) -> Expr:
        def summarize(df: pd.DataFrame, reduce: Callable = reduce) -> pd.Series:
            return pd.Series([reduce(df["x"])] * len(df))

        udf = make_pandas_udf(
            summarize, xo.schema({"x": "float64"}), dt.float64, name="m"
        )
        return t.mutate(m=udf.on_expr(t))

    mean, median = (make_expr(reduce).ls.tokenized for reduce in (np.mean, np.median))
    assert mean != median
    assert make_expr(np.mean).ls.tokenized == mean
    assert tokenize(np.linalg.norm) != tokenize(np.fft.fft)


@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "1.25.0",
    reason="before numpy 1.25, dispatchers are plain functions",
)
def test_third_party_array_function_dispatcher_is_refused() -> None:
    overrides = importlib.import_module(
        "numpy._core.overrides"
        if np.lib.NumpyVersion(np.__version__) >= "2.0.0"
        else "numpy.core.overrides"
    )

    @overrides.array_function_dispatch(lambda x: (x,), module="mylib")
    def foo(x: object) -> object:
        return x

    # keyed by name and module only, two bodies would share a token
    with pytest.raises(ValueError, match="No normalizer registered"):
        tokenize(foo)


def test_numpy_novalue_default_tokenizes() -> None:
    # numpy < 1.25 exposes np.mean as a plain function with this default
    def reduce(x: object, keepdims: object = np._NoValue) -> object:
        return x

    def other(x: object, keepdims: object = None) -> object:
        return x

    assert tokenize(reduce) == tokenize(reduce)
    assert tokenize(reduce) != tokenize(other)


# --- sklearn constraint normalizers -----------------------------------------


@requires_sklearn
def test_normalize_sklearn_constraint_stroptions() -> None:
    obj = _SklearnStrOptions({"micro", "macro", "weighted"})
    result = normalize_sklearn_constraint(obj)
    assert result[0] == "sklearn._Constraint"
    assert "StrOptions" in result[1]
    items_dict = dict(result[2])
    assert items_dict["options"] == tuple(sorted({"micro", "macro", "weighted"}))


@requires_sklearn
def test_normalize_sklearn_constraint_interval() -> None:
    obj = _SklearnInterval(type=numbers.Real, left=0, right=1, closed="both")
    result = normalize_sklearn_constraint(obj)
    assert result[0] == "sklearn._Constraint"
    assert "Interval" in result[1]


@requires_sklearn
def test_normalize_sklearn_hidden() -> None:
    obj = _SklearnHidden(constraint="array-like")
    result = normalize_sklearn_hidden(obj)
    assert result == ("sklearn.Hidden", "array-like")


@requires_sklearn
def test_normalize_sklearn_constraint_hasmethods() -> None:
    result = normalize_sklearn_constraint(_SklearnHasMethods(["fit", "predict"]))
    assert result[0] == "sklearn._Constraint"
    assert "HasMethods" in result[1]


@requires_sklearn
def test_normalize_sklearn_constraint_missingvalues() -> None:
    """MissingValues has nested _Constraint objects in __dict__ — dasher must recurse."""
    obj = _SklearnMissingValues()
    tok = tokenize(obj)
    assert isinstance(tok, str) and len(tok) > 0
    assert tok == tokenize(_SklearnMissingValues())


@requires_sklearn
def test_sklearn_constraint_set_order_stable() -> None:
    """StrOptions with the same elements in any insertion order must normalize identically."""
    a = normalize_sklearn_constraint(_SklearnStrOptions({"z", "a", "m"}))
    b = normalize_sklearn_constraint(_SklearnStrOptions({"a", "m", "z"}))
    assert a == b


# --- MetricComputation tokenization -----------------------------------------


@requires_sklearn
def test_metric_computation_tokenize_stable() -> None:
    mc1 = MetricComputation(target="y", pred="pred", metric_fn=roc_auc_score)
    mc2 = MetricComputation(target="y", pred="pred", metric_fn=roc_auc_score)
    assert tokenize(mc1) == tokenize(mc2)


@requires_sklearn
def test_metric_computation_different_fn_different_token() -> None:
    mc_auc = MetricComputation(target="y", pred="pred", metric_fn=roc_auc_score)
    mc_acc = MetricComputation(target="y", pred="pred", metric_fn=accuracy_score)
    assert tokenize(mc_auc) != tokenize(mc_acc)


@requires_sklearn
def test_deferred_sklearn_metric_build_expr() -> None:
    """End-to-end: deferred_sklearn_metric expression tokenizes via build_expr."""
    preds = api.register(
        pd.DataFrame({"y": [0, 1, 0, 1], "pred": [0.1, 0.9, 0.25, 0.8]}),
        "preds",
    )
    expr = deferred_sklearn_metric(
        expr=preds, target="y", pred="pred", metric=roc_auc_score
    )
    result = build_expr(expr, builds_dir=tempfile.mkdtemp())
    assert result is not None


@pytest.mark.parametrize(
    ("catalog", "database", "expected_dataset"),
    (
        pytest.param("proj", "ds", "proj.ds", id="catalog-qualified"),
        pytest.param(None, "ds", "ds", id="database-only"),
        pytest.param(
            "google.com:proj", "ds", "google.com:proj.ds", id="domain-scoped-project"
        ),
    ),
)
def test_bigquery_last_modified_query(
    catalog: str | None, database: str, expected_dataset: str
) -> None:
    namespace = types.SimpleNamespace(catalog=catalog, database=database)
    query = _bigquery_last_modified_query(namespace, "batting")
    assert f"FROM `{expected_dataset}.__TABLES__`" in query
    assert "WHERE table_id = 'batting'" in query


def test_bigquery_last_modified_query_escapes_single_quote() -> None:
    # GoogleSQL escapes quotes with a backslash, not by doubling
    namespace = types.SimpleNamespace(catalog=None, database="ds")
    query = _bigquery_last_modified_query(namespace, "o'brien")
    assert r"table_id = 'o\'brien'" in query


def test_bigquery_last_modified_query_escapes_backslash() -> None:
    # a backslash must itself be escaped, and escaped before the quote so an
    # escaped quote isn't double-escaped back into a literal quote
    namespace = types.SimpleNamespace(catalog=None, database="ds")
    query = _bigquery_last_modified_query(namespace, "a\\b'c")
    assert r"table_id = 'a\\b\'c'" in query


@pytest.mark.parametrize(
    ("catalog", "database"),
    (
        pytest.param("proj`inj", "ds", id="backtick-in-catalog"),
        pytest.param(None, "ds`inj", id="backtick-in-database"),
    ),
)
def test_bigquery_last_modified_query_rejects_bad_identifier(
    catalog: str | None, database: str
) -> None:
    namespace = types.SimpleNamespace(catalog=catalog, database=database)
    with pytest.raises(ValueError, match="invalid BigQuery identifier"):
        _bigquery_last_modified_query(namespace, "batting")


def _fake_bigquery_dt(raw_sql_result: object) -> types.SimpleNamespace:
    # stand-in DatabaseTable whose source.raw_sql(...) either raises (when
    # raw_sql_result is an Exception) or returns something with .to_dataframe()
    class _Query:
        def to_dataframe(self) -> object:
            return raw_sql_result

    class _Source:
        name = "bigquery"

        def raw_sql(self, query: str) -> _Query:
            if isinstance(raw_sql_result, Exception):
                raise raw_sql_result
            return _Query()

    return types.SimpleNamespace(
        namespace=types.SimpleNamespace(catalog="proj", database="ds"),
        name="batting",
        schema={"playerID": "string"},
        source=_Source(),
    )


def _bigquery_base(dt: types.SimpleNamespace) -> tuple:
    return (
        "ibis.DatabaseTable.bigquery",
        dt.name,
        normalize_ibis_schema(dt.schema),
        dt.namespace,
    )


@pytest.mark.bigquery
@pytest.mark.parametrize(
    "case",
    (
        pytest.param("empty", id="empty-frame"),
        pytest.param("null", id="null-last-modified"),
        pytest.param("raises", id="tables-lookup-raises"),
    ),
)
def test_normalize_bigquery_databasetable_falls_back(case: str) -> None:
    # the __TABLES__ lookup degrades to a structural token (no last_modified_time
    # appended) for session/temp/external tables — whether the lookup returns an
    # empty frame, a NULL last_modified_time, or raises because __TABLES__ isn't
    # queryable in the (anonymous session) dataset
    gexc = pytest.importorskip("google.api_core.exceptions")
    if case == "empty":
        raw_sql_result: object = pd.DataFrame({"last_modified_time": []})
    elif case == "null":
        raw_sql_result = pd.DataFrame({"last_modified_time": [pd.NA]})
    else:
        raw_sql_result = gexc.NotFound("no __TABLES__ for the session dataset")

    dt = _fake_bigquery_dt(raw_sql_result)
    assert _normalize_bigquery_databasetable_xorq(dt) == _bigquery_base(dt)


@pytest.mark.bigquery
def test_normalize_bigquery_databasetable_keys_on_last_modified() -> None:
    # a real table appends its native-int last_modified_time to the base token
    pytest.importorskip("google.api_core.exceptions")
    dt = _fake_bigquery_dt(pd.DataFrame({"last_modified_time": [1721000000000]}))
    token = _normalize_bigquery_databasetable_xorq(dt)
    assert token[:-1] == _bigquery_base(dt)
    assert token[-1] == 1721000000000
    assert type(token[-1]) is int


# --- attrs fallback ------------------------------------------------------------


@frozen
class _PlainAttrs:
    a: int
    b: str


@frozen
class _SelectiveAttrs:
    a: int
    noise: int

    def __dasher_tokenize__(self):
        return ("selective", self.a)


def test_attrs_fallback_tokenizes_attrs_class_without_method():
    assert tokenize(_PlainAttrs(1, "x")) == tokenize(_PlainAttrs(1, "x"))
    assert tokenize(_PlainAttrs(1, "x")) != tokenize(_PlainAttrs(2, "x"))
    assert tokenize(_PlainAttrs(1, "x")) != tokenize(_PlainAttrs(1, "y"))


def test_attrs_fallback_keeps_manual_method():
    assert tokenize(_SelectiveAttrs(1, noise=0)) == tokenize(
        _SelectiveAttrs(1, noise=99)
    )
    assert tokenize(_SelectiveAttrs(1, noise=0)) != tokenize(
        _SelectiveAttrs(2, noise=0)
    )


def test_attrs_fallback_still_raises_for_plain_object():
    class Plain:
        pass

    with pytest.raises(ValueError, match="No normalizer registered"):
        tokenize(Plain())


@define(slots=False)
class _DictAttrs:
    a: int

    @functools.cached_property
    def doubled(self):
        return self.a * 2


def test_attrs_fallback_ignores_cached_property_on_dict_class():
    obj = _DictAttrs(1)
    before = tokenize(obj)
    assert obj.doubled == 2
    assert tokenize(obj) == before == tokenize(_DictAttrs(1))


def test_numpy_values_tokenize_by_dtype_and_content() -> None:
    """A longdouble tokenizes, and structured values with different field names differ."""
    assert HASHER.tokenize(np.longdouble(1.5)) == HASHER.tokenize(np.longdouble(1.5))
    assert HASHER.tokenize(np.longdouble(1.5)) != HASHER.tokenize(np.longdouble(2.5))
    ab = np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f4")])
    xy = np.array([(1, 2.0)], dtype=[("x", "i4"), ("y", "f4")])
    assert HASHER.tokenize(ab) != HASHER.tokenize(xy)
    assert HASHER.tokenize(ab[0]) != HASHER.tokenize(xy[0])


def _with_padding(value: np.generic | np.ndarray, fill: int) -> np.ndarray:
    """A copy of *value* whose padding bytes are all *fill*."""
    dtype = value.dtype
    raw = bytearray(np.asarray(value).tobytes())
    if dtype.type is np.longdouble:  # x87 extended: 10 value bytes
        raw[10:] = bytes([fill]) * (dtype.itemsize - 10)
    else:
        taken = {
            i
            for name in dtype.names
            for i in range(
                dtype.fields[name][1], dtype.fields[name][1] + dtype[name].itemsize
            )
        }
        for i in set(range(dtype.itemsize)) - taken:
            raw[i] = fill
    return np.frombuffer(bytes(raw), dtype=dtype)


@pytest.mark.skipif(
    not (np.finfo(np.longdouble).nmant == 63 and np.dtype(np.longdouble).itemsize > 10),
    reason="longdouble is not a padded x87 extended float here",
)
def test_numpy_longdouble_tokenizes_without_its_padding() -> None:
    zeros, junk = (_with_padding(np.longdouble(1.5), fill) for fill in (0x00, 0xAB))
    assert zeros[0] == junk[0]
    assert HASHER.tokenize(zeros[0]) == HASHER.tokenize(junk[0])
    assert HASHER.tokenize(zeros) == HASHER.tokenize(junk)


def test_numpy_aligned_struct_tokenizes_without_its_padding() -> None:
    value = np.array([(1, 2.0)], dtype=np.dtype([("a", "u1"), ("b", "f8")], align=True))
    zeros, junk = (_with_padding(value, fill) for fill in (0x00, 0xCD))
    assert (zeros == junk).all()
    assert HASHER.tokenize(zeros) == HASHER.tokenize(junk)
    assert HASHER.tokenize(zeros[0]) == HASHER.tokenize(junk[0])


def test_numpy_masked_array_is_refused_not_tokenized_without_its_mask() -> None:
    """A MaskedArray's buffer alone would make these two different params one cache key."""
    masked = np.ma.array([1, 2], mask=[0, 1])
    unmasked = np.ma.array([1, 999999], mask=[0, 0])
    for value in (masked, unmasked):
        with pytest.raises(ValueError, match="No normalizer registered"):
            HASHER.tokenize(value)


def test_numpy_scalar_token_follows_its_dtype_not_its_type_name() -> None:
    """Type names are aliases (longlong/int64) and move between numpy majors (bool_ became bool)."""
    assert np.dtype(np.longlong) == np.dtype(np.int64)
    assert HASHER.tokenize(np.longlong(1)) == HASHER.tokenize(np.int64(1))
    assert HASHER.tokenize(np.int64(1)) != HASHER.tokenize(np.array(1, dtype=np.int64))


class _TaggedArray(np.ndarray):
    def __dasher_tokenize__(self) -> tuple:
        return ("tagged", self.tobytes(), getattr(self, "tag", None))


def test_numpy_subclass_dasher_tokenize_hook_wins() -> None:
    """A numpy subclass's own __dasher_tokenize__ decides its token."""
    first, second = (np.arange(3).view(_TaggedArray) for _ in range(2))
    first.tag, second.tag = "a", "b"
    assert HASHER.tokenize(first) != HASHER.tokenize(second)


def test_numpy_object_field_scalar_tokenizes_by_content() -> None:
    """A structured scalar with an object field changes token when the object changes."""
    record = np.array([([1],)], dtype=[("a", object)])[0]
    before = HASHER.tokenize(record)
    record["a"].append(2)
    assert HASHER.tokenize(record) != before
