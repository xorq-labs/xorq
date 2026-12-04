from __future__ import annotations

import inspect
import pathlib
import time
import uuid
from collections.abc import Callable
from datetime import timedelta

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet
import pytest
import toolz

import xorq.api as xo
import xorq.expr.datatypes as dt
from xorq.caching import (
    ParquetCache,
    ParquetSnapshotCache,
    ParquetTTLSnapshotCache,
    SourceCache,
    SourceSnapshotCache,
)
from xorq.common.utils.inspect_utils import get_python_version_no_dot
from xorq.expr.udf import (
    agg,
)
from xorq.tests.util import (
    assert_frame_equal,
)
from xorq.vendor.ibis import _
from xorq.vendor.ibis.expr.types.relations import CACHED_NODE_NAME_PLACEHOLDER


KEY_PREFIX = xo.config.options.cache.key_prefix


@pytest.fixture
def cached_two(ls_con, batting, tmp_path):
    parquet_cache = ParquetCache.from_kwargs(source=ls_con, relative_path=tmp_path)
    return (
        batting[lambda t: t.yearID > 2014]
        .cache()[lambda t: t.stint == 1]
        .cache(cache=parquet_cache)
    )


def test_cache_simple(con, alltypes, alltypes_df):
    initial_tables = con.list_tables()

    expr = alltypes.select(
        alltypes.smallint_col, alltypes.int_col, alltypes.float_col
    ).filter(
        [
            alltypes.float_col > 0,
            alltypes.smallint_col == 9,
            alltypes.int_col < alltypes.float_col * 2,
        ]
    )
    cached = expr.cache(cache=SourceCache.from_kwargs(source=con))
    tables_after_caching = con.list_tables()

    expected = alltypes_df[
        (alltypes_df["float_col"] > 0)
        & (alltypes_df["smallint_col"] == 9)
        & (alltypes_df["int_col"] < alltypes_df["float_col"] * 2)
    ][["smallint_col", "int_col", "float_col"]]

    executed = cached.execute()
    tables_after_executing = con.list_tables()

    assert_frame_equal(executed, expected)
    assert not any(
        table_name.startswith(KEY_PREFIX)
        for table_name in set(tables_after_caching).difference(initial_tables)
    )
    assert any(
        table_name.startswith(KEY_PREFIX)
        for table_name in set(tables_after_executing).difference(initial_tables)
    )


def test_cache_multiple_times(con, alltypes, alltypes_df):
    expr = alltypes.select(
        alltypes.smallint_col, alltypes.int_col, alltypes.float_col
    ).filter(
        [
            alltypes.float_col > 0,
            alltypes.smallint_col == 9,
            alltypes.int_col < alltypes.float_col * 2,
        ]
    )
    cached = expr.cache()

    # reassign the expression
    expr = alltypes.select(
        alltypes.smallint_col, alltypes.int_col, alltypes.float_col
    ).filter(
        [
            alltypes.float_col > 0,
            alltypes.smallint_col == 9,
            alltypes.int_col < alltypes.float_col * 2,
        ]
    )

    re_cached = expr.cache()

    first = cached.execute()
    tables_after_first_caching = con.list_tables()

    second = re_cached.execute()
    tables_after_second_caching = con.list_tables()

    expected = alltypes_df[
        (alltypes_df["float_col"] > 0)
        & (alltypes_df["smallint_col"] == 9)
        & (alltypes_df["int_col"] < alltypes_df["float_col"] * 2)
    ][["smallint_col", "int_col", "float_col"]]

    assert_frame_equal(first, expected)
    assert_frame_equal(second, expected)

    first_tables = [t for t in tables_after_first_caching if t.startswith(KEY_PREFIX)]
    second_tables = [t for t in tables_after_second_caching if t.startswith(KEY_PREFIX)]

    assert sorted(first_tables) == sorted(second_tables)


def test_cache_to_sql(alltypes):
    expr = alltypes.select(
        alltypes.smallint_col, alltypes.int_col, alltypes.float_col
    ).filter(
        [
            alltypes.float_col > 0,
            alltypes.smallint_col == 9,
            alltypes.int_col < alltypes.float_col * 2,
        ]
    )
    cached = expr.cache()

    assert CACHED_NODE_NAME_PLACEHOLDER in xo.to_sql(cached)


def test_op_after_cache(alltypes):
    expr = alltypes.select(alltypes.smallint_col, alltypes.int_col, alltypes.float_col)
    cached = expr.cache()
    cached = cached.filter(
        [
            _.float_col > 0,
            _.smallint_col == 9,
            _.int_col < _.float_col * 2,
        ]
    )

    full_expr = expr.filter(
        [
            alltypes.float_col > 0,
            alltypes.smallint_col == 9,
            alltypes.int_col < alltypes.float_col * 2,
        ]
    )

    actual = cached.execute()
    expected = full_expr.execute()

    assert_frame_equal(actual, expected)

    assert CACHED_NODE_NAME_PLACEHOLDER in xo.to_sql(cached)


def test_cache_recreate(alltypes):
    def make_expr(alltypes):
        return alltypes.select(
            alltypes.smallint_col, alltypes.int_col, alltypes.float_col
        ).filter(
            [
                alltypes.float_col > 0,
                alltypes.smallint_col == 9,
                alltypes.int_col < alltypes.float_col * 2,
            ]
        )

    alltypes_df = alltypes.execute()
    cons = (con0, con1) = xo.connect(), xo.connect()
    ts = tuple(con.create_table("alltypes", alltypes_df) for con in cons)
    exprs = tuple(make_expr(t) for t in ts)

    for con, expr in zip(cons, exprs):
        # FIXME: execute one, simply check the other returns true for `expr.ls.cache_exists()`
        expr.cache(cache=SourceCache.from_kwargs(source=con)).execute()

    (con_cached_tables0, con_cached_tables1) = (
        {
            table_name
            for table_name in con.list_tables()
            if table_name.startswith(KEY_PREFIX)
        }
        for con in cons
    )

    assert con_cached_tables0
    assert con_cached_tables0 == con_cached_tables1
    for table_name in con_cached_tables1:
        assert_frame_equal(
            con0.table(table_name).to_pandas(), con1.table(table_name).to_pandas()
        )


def test_cache_execution(alltypes):
    cached = (
        alltypes.select(alltypes.smallint_col, alltypes.int_col, alltypes.float_col)
        .cache()
        .filter(
            [
                _.float_col > 0,
                _.smallint_col == 9,
                _.int_col < _.float_col * 2,
            ]
        )
        .select(_.int_col * 4)
        .cache()
    )

    actual = cached.execute()

    expected = (
        alltypes.select(alltypes.smallint_col, alltypes.int_col, alltypes.float_col)
        .filter(
            [
                alltypes.float_col > 0,
                alltypes.smallint_col == 9,
                alltypes.int_col < alltypes.float_col * 2,
            ]
        )
        .select(alltypes.int_col * 4)
        .execute()
    )

    assert_frame_equal(actual, expected)


def test_parquet_cache_storage(tmp_path, alltypes_df):
    tmp_path = pathlib.Path(tmp_path)
    path = tmp_path.joinpath("to-delete.parquet")

    con = xo.connect()
    alltypes_df.to_parquet(path)
    t = con.read_parquet(path, "t")
    cols = ["id", "bool_col", "float_col", "string_col"]
    expr = t[cols]
    expected = alltypes_df[cols]
    source = expr._find_backend()
    cache = ParquetCache.from_kwargs(
        source=source,
        relative_path=tmp_path.joinpath("parquet-cache-storage"),
    )
    cached = expr.cache(cache=cache)
    actual = cached.execute()
    assert_frame_equal(actual, expected)
    assert cache.exists(expr), "first execute should populate the cache"

    expected = alltypes_df.head(1)[cols]
    expected.to_parquet(path)  # this modifies the file
    assert not cache.exists(expr), "file change should invalidate the cache key"
    actual = cached.execute()
    assert_frame_equal(actual, expected)

    path.unlink()
    pattern = "No data to cache"
    with pytest.raises(ValueError, match=pattern):
        # if the file doesn't exist, we get a failure, even for cached
        cached.execute()


def test_parquet_cache_sees_a_change_past_the_fifth_file(tmp_path):
    # the default plan display lists five file groups and elides the rest
    paths = [tmp_path.joinpath(f"part{i}.parquet") for i in range(7)]
    for i, path in enumerate(paths):
        pa.parquet.write_table(pa.table({"a": [i]}), path)
    expr = xo.connect().read_parquet(tmp_path, "t")
    cache = ParquetCache.from_kwargs(
        source=expr._find_backend(), relative_path=tmp_path / "cache"
    )
    expr.cache(cache=cache).execute()
    assert cache.exists(expr)

    pa.parquet.write_table(pa.table({"a": [6, 7]}), paths[-1])
    assert not cache.exists(expr), "a change to the last file should invalidate the key"


def test_cache_key_over_record_batches():
    batches = pa.RecordBatchReader.from_batches(
        pa.schema({"a": pa.int64()}), [pa.record_batch({"a": [1, 2]})]
    )
    t = (con := xo.connect()).register(batches, table_name="batches")
    assert SourceCache.from_kwargs(source=con).calc_key(t) is not None


def _doubled_from_reader(
    values: list[int], tmp_path: pathlib.Path
) -> tuple[xo.Table, ParquetCache]:
    schema = pa.schema({"x": pa.int64()})
    reader = pa.RecordBatchReader.from_batches(
        schema, [pa.record_batch({"x": values}, schema=schema)]
    )
    t = (con := xo.connect()).register(reader, "rb")
    cache = ParquetCache.from_kwargs(source=con, base_path=tmp_path)
    return t.mutate(y=t.x * 2), cache


def test_record_batch_reader_cache_key_tracks_rows(tmp_path: pathlib.Path) -> None:
    first, cache = _doubled_from_reader([1, 2, 3], tmp_path)
    assert first.cache(cache).execute().y.tolist() == [2, 4, 6]

    second, cache = _doubled_from_reader([10, 20, 30, 40], tmp_path)
    assert second.cache(cache).execute().y.tolist() == [20, 40, 60, 80]


def test_record_batch_reader_executes_after_key(tmp_path: pathlib.Path) -> None:
    expr, cache = _doubled_from_reader([1, 2, 3], tmp_path)
    cache.calc_key(expr)
    assert expr.execute().y.tolist() == [2, 4, 6]
    assert expr.execute().y.tolist() == [2, 4, 6]


@pytest.mark.parametrize(
    "make_source",
    [
        pytest.param(lambda table: table, id="table"),
        pytest.param(
            lambda table: pa.RecordBatchReader.from_batches(
                table.schema, table.to_batches()
            ),
            id="reader",
        ),
        pytest.param(lambda table: iter(table.to_batches()), id="iterable"),
    ],
)
def test_read_record_batches_executes_twice(make_source: Callable) -> None:
    table = pa.table({"x": [1, 2]})
    t = xo.connect().read_record_batches(make_source(table), table_name="t")
    assert [len(t.execute()) for _ in range(2)] == [2, 2]


def test_parquet_remote_to_local(con, alltypes, tmp_path):
    tmp_path = pathlib.Path(tmp_path)

    expr = alltypes.select(
        alltypes.smallint_col, alltypes.int_col, alltypes.float_col
    ).filter(
        [
            alltypes.float_col > 0,
            alltypes.smallint_col == 9,
            alltypes.int_col < alltypes.float_col * 2,
        ]
    )
    cache = ParquetCache.from_kwargs(
        source=con,
        relative_path=tmp_path.joinpath("parquet-cache-cache"),
    )
    cached = expr.cache(cache=cache)
    expected = expr.execute()
    actual = cached.execute()
    assert_frame_equal(actual, expected)


def test_read_parquet_and_cache(con, parquet_dir, tmp_path):
    batting_path = parquet_dir / "batting.parquet"
    t = con.read_parquet(batting_path, table_name=f"parquet_batting-{uuid.uuid4()}")
    expr = t.cache(cache=ParquetCache.from_kwargs(source=con, relative_path=tmp_path))
    assert expr.execute() is not None


def test_read_parquet_and_cache_xorq(ls_con, parquet_dir, tmp_path):
    batting_path = parquet_dir / "batting.parquet"
    t = ls_con.read_parquet(batting_path, table_name=f"parquet_batting-{uuid.uuid4()}")
    expr = t.cache(
        cache=ParquetCache.from_kwargs(source=ls_con, relative_path=tmp_path)
    )
    assert expr.execute() is not None


def test_read_parquet_compute_and_cache(con, parquet_dir, tmp_path):
    batting_path = parquet_dir / "batting.parquet"
    t = con.read_parquet(batting_path, table_name=f"parquet_batting-{uuid.uuid4()}")
    expr = (
        t[t.yearID == 2015]
        .cache(cache=ParquetCache.from_kwargs(source=con, relative_path=tmp_path))
        .cache()
    )
    assert expr.execute() is not None


def test_read_csv_and_cache(ls_con, csv_dir, tmp_path):
    batting_path = csv_dir / "batting.csv"
    t = ls_con.read_csv(batting_path, table_name=f"csv_batting-{uuid.uuid4()}")
    expr = t.cache(
        cache=ParquetCache.from_kwargs(source=ls_con, relative_path=tmp_path)
    )
    assert expr.execute() is not None


def test_read_csv_compute_and_cache(ls_con, csv_dir, tmp_path):
    batting_path = csv_dir / "batting.csv"
    t = ls_con.read_csv(
        batting_path,
        table_name=f"csv_batting-{uuid.uuid4()}",
        schema_infer_max_records=50_000,
    )
    expr = (
        t[t.yearID == 2015]
        .cache(cache=ParquetCache.from_kwargs(source=ls_con, relative_path=tmp_path))
        .cache()
    )
    assert expr.execute() is not None


def test_repeated_cache(con, ls_con, tmp_path):
    cache = ParquetCache.from_kwargs(
        source=ls_con,
        relative_path=tmp_path,
    )
    t = (
        con.table("batting")[lambda t: t.yearID > 2014]
        .cache(cache=cache)[lambda t: t.stint == 1]
        .cache(cache=cache)
    )

    actual = t.execute()
    expected = con.table("batting").filter([_.yearID > 2014, _.stint == 1]).execute()

    assert_frame_equal(actual, expected)


def test_cache_default_path_set(batting, ls_con, tmp_path):
    xo.options.cache.default_relative_path = tmp_path

    cache = ParquetCache.from_kwargs(
        source=ls_con,
    )

    expr = batting[lambda t: t.yearID > 2014].limit(1).cache(cache=cache)

    result = expr.execute()

    cache_files = [
        path
        for path in tmp_path.iterdir()
        if path.is_file()
        and path.name.startswith(KEY_PREFIX)
        and path.name.endswith(".parquet")
    ]

    assert result is not None
    assert cache_files


@pytest.mark.snapshot_check
@pytest.mark.xfail
def test_udf_caching(ls_con, alltypes_df, snapshot):
    @xo.udf.scalar.pyarrow
    def my_mul(tinyint_col: dt.int16, smallint_col: dt.int16) -> dt.int16:
        return pc.multiply(tinyint_col, smallint_col)

    @toolz.curry
    def wrapper(f, t):
        # here: map pandas into pyarrow
        # goal: map pyarrow into pandas: so users can define functions in pandas land
        inner = f.__wrapped__
        kwargs = {k: pa.array(v) for k, v in t.items()}
        return inner(**kwargs)

    cols = list(inspect.signature(my_mul).parameters)

    expr = (
        ls_con.create_table("alltypes", alltypes_df)[cols]
        .pipe(lambda t: t.mutate(mulled=my_mul(*(t[col] for col in cols))))
        .cache()
    )
    from_ls = expr.execute()
    from_pandas = alltypes_df[cols].assign(mulled=wrapper(my_mul))
    assert from_ls.equals(from_pandas)

    py_version = f"py{get_python_version_no_dot()}"
    snapshot.assert_match(expr.ls.get_key(), f"{py_version}_udf_caching.txt")


@pytest.mark.snapshot_check
@pytest.mark.xfail
def test_udaf_caching(ls_con, alltypes_df, snapshot):
    def my_mul_sum(df):
        return df.sum().sum()

    cols = ["tinyint_col", "smallint_col"]
    ibis_output_type = dt.infer(alltypes_df[cols].sum().sum())
    by = "bool_col"
    name = "my_mul_sum"

    t = ls_con.create_table("alltypes", alltypes_df)
    agg_udf = agg.pandas_df(
        my_mul_sum,
        t[cols].schema(),
        ibis_output_type,
        name=name,
    )
    from_pandas = (
        alltypes_df.groupby(by)[cols]
        .apply(my_mul_sum)
        .rename(name)
        .reset_index()
        .sort_values(by)
    )
    expr = (
        t.group_by(by)
        .agg(**{name: agg_udf(*(t[col] for col in cols))})
        .order_by(by)
        .cache()
    )
    on_expr = t.group_by(by).agg(**{name: agg_udf.on_expr(t)}).order_by(by).cache()
    assert not expr.ls.cache_exists()
    assert not on_expr.ls.cache_exists()

    from_ls = expr.execute().sort_values(by="bool_col")
    assert_frame_equal(from_ls, from_pandas.sort_values(by="bool_col"))
    assert_frame_equal(from_ls, on_expr.execute().sort_values(by="bool_col"))
    assert expr.ls.cache_exists()
    assert on_expr.ls.cache_exists()

    py_version = f"py{get_python_version_no_dot()}"
    snapshot.assert_match(expr.ls.get_key(), f"{py_version}_test_udaf_caching.txt")
    snapshot.assert_match(on_expr.ls.get_key(), f"{py_version}_test_udaf_caching.txt")


def test_cache_exists_doesnt_materialize(cached_two):
    cache = cached_two.ls.cache
    assert not cache.exists(cached_two)
    assert not cache.exists(cached_two)
    assert not cached_two.ls.cache_exists()
    cached_two.count().execute()
    assert cached_two.ls.cache_exists()
    assert cache.exists(cached_two)


def test_ls_cache_exists_doesnt_materialize(cached_two):
    cache = cached_two.ls.cache
    assert not cached_two.ls.cache_exists()
    assert not cached_two.ls.cache_exists()
    assert not cache.exists(cached_two)
    cached_two.count().execute()
    assert cached_two.ls.cache_exists()
    assert cache.exists(cached_two)


@pytest.mark.parametrize(
    "cls",
    [ParquetSnapshotCache, ParquetCache, SourceSnapshotCache, SourceCache],
)
def test_cache_find_embedded_backend(cls, parquet_dir):
    con = xo.connect()
    astronauts_path = parquet_dir / "astronauts.parquet"
    cache = cls.from_kwargs(source=con)
    expr = con.read_parquet(astronauts_path).cache(cache=cache)
    assert expr._find_backend()._profile == con._profile


def test_parquet_ttl_snapshot_cache(ls_con, batting, tmp_path):
    n_rows = 1
    seconds = 1
    tmp_path = pathlib.Path(tmp_path)
    all_rows_path = tmp_path.joinpath("all_rows.parquet")
    n_rows_path = tmp_path.joinpath("n_rows.parquet")
    path = tmp_path.joinpath("data.parquet")
    expr = batting[lambda t: t.yearID > 2014][lambda t: t.stint == 1]
    expr.to_parquet(all_rows_path)
    assert ls_con.read_parquet(all_rows_path).count().execute() != n_rows
    expr.limit(n_rows).to_parquet(n_rows_path)
    path.write_bytes(all_rows_path.read_bytes())

    cache = ParquetTTLSnapshotCache.from_kwargs(
        source=ls_con, relative_path=tmp_path, ttl=timedelta(seconds=1)
    )
    expr = xo.deferred_read_parquet(
        path=path,
        con=ls_con,
    ).cache(cache=cache)
    assert not expr.ls.cache_exists()
    m = expr.count().execute()
    assert expr.ls.cache_exists()
    path.write_bytes(n_rows_path.read_bytes())
    assert expr.ls.cache_exists()
    assert expr.count().execute() == m
    assert ls_con.read_parquet(path).count().execute() == n_rows
    time.sleep(seconds)
    assert not expr.ls.cache_exists()
    assert expr.count().execute() == n_rows


def test_source_cache_under_session_default_catalog():
    config = xo.SessionConfig().with_default_catalog_and_schema("cat", "sch")
    con = xo.connect(config)
    t = con.create_table("t", pa.table({"a": [1, 2, 3]}))
    expr = t.filter(t.a > 1).cache(cache=SourceCache.from_kwargs(source=con))

    assert not expr.ls.cache_exists()
    assert expr.execute().a.tolist() == [2, 3]
    assert expr.ls.cache_exists()
    assert any(name.startswith(KEY_PREFIX) for name in con.list_tables())
    assert expr.execute().a.tolist() == [2, 3]
