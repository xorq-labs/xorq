import time

import pytest

import xorq.api as xo
from xorq.caching import (
    ParquetCache,
    ParquetSnapshotCache,
    SourceCache,
    SourceSnapshotCache,
)
from xorq.common.utils.postgres_utils import (
    do_analyze,
    get_postgres_n_changes,
    get_postgres_n_reltuples,
    get_postgres_n_scans,
)
from xorq.vendor import ibis


@pytest.mark.parametrize(
    "name",
    (
        "diamonds",
        "astronauts",
    ),
)
def test_source_caching(name, pg, parquet_dir):
    con = xo.connect()
    example = xo.deferred_read_parquet(parquet_dir / f"{name}.parquet", con)
    expr = example.cache(cache=SourceCache.from_kwargs(source=pg))
    assert not expr.ls.cache_exists()
    actual = expr.execute()
    expected = example.execute()
    cached = pg.table(expr.ls.get_key()).execute()
    assert actual.equals(expected)
    assert actual.equals(cached)
    assert expr.ls.cache_exists()
    pg.drop_table(expr.ls.get_key())
    assert not expr.ls.cache_exists()


def test_postgres_cache_invalidation(pg, con):
    def modify_postgres_table(dt):
        (con, name) = (dt.source, dt.name)
        statement = f"""
        INSERT INTO "{name}"
        DEFAULT VALUES
        """
        con.raw_sql(statement)

    def assert_n_scans_changes(dt, n_scans_before):
        do_analyze(dt.source, dt.name)
        for _ in range(10):  # noqa: F402
            # give postgres some time to update its tables
            time.sleep(0.1)
            n_scans_after = get_postgres_n_scans(dt)
            if n_scans_before != n_scans_after:
                return n_scans_after
        else:
            raise

    (from_name, to_name) = ("batting", "batting_to_modify")
    if to_name in pg.tables:
        pg.drop_table(to_name)
    pg_t = pg.create_table(to_name, obj=pg.table(from_name).limit(1000))
    expr_cached = (
        pg_t.group_by("playerID")
        .size()
        .order_by("playerID")
        .cache(cache=SourceCache.from_kwargs(source=con))
    )
    dt = pg_t.op()
    (cache, uncached) = (expr_cached.ls.cache, expr_cached.ls.uncached_one)

    # assert initial state
    assert not cache.exists(uncached)
    n_scans_before = get_postgres_n_scans(dt)
    assert n_scans_before == 0

    # assert first execution state
    expr_cached.execute()
    n_scans_after = assert_n_scans_changes(dt, n_scans_before)
    # should we test that SourceCache.get is called?
    assert n_scans_after == 1
    assert cache.exists(uncached)

    # assert no change after re-execution of cached expr
    expr_cached.execute()
    assert n_scans_after == get_postgres_n_scans(dt)

    # assert cache invalidation happens
    modify_postgres_table(dt)
    expr_cached.execute()
    assert_n_scans_changes(dt, n_scans_after)


def test_postgres_snapshot(pg, con):
    def modify_postgres_table(dt):
        (con, name) = (dt.source, dt.name)
        statement = f"""
        INSERT INTO "{name}"
        DEFAULT VALUES
        """
        con.raw_sql(statement)

    def assert_n_scans_changes(dt, n_scans_before):
        do_analyze(dt.source, dt.name)
        for _ in range(10):  # noqa: F402
            # give postgres some time to update its tables
            time.sleep(0.1)
            n_scans_after = get_postgres_n_scans(dt)
            if n_scans_before != n_scans_after:
                return n_scans_after
        else:
            raise

    (from_name, to_name) = ("batting", "batting_to_modify")
    if to_name in pg.tables:
        pg.drop_table(to_name)
    pg_t = pg.create_table(to_name, obj=pg.table(from_name).limit(1000))
    cache = SourceSnapshotCache.from_kwargs(source=con)
    expr_cached = (
        pg_t.group_by("playerID").size().order_by("playerID").cache(cache=cache)
    )
    dt = pg_t.op()
    (cache, uncached) = (expr_cached.ls.cache, expr_cached.ls.uncached_one)

    # assert initial state
    assert not cache.exists(uncached)
    n_scans_before = get_postgres_n_scans(dt)
    assert n_scans_before == 0

    # assert first execution state
    executed0 = expr_cached.execute()
    n_scans_after = assert_n_scans_changes(dt, n_scans_before)
    # should we test that SourceCache.get is called?
    assert n_scans_after == 1
    assert cache.exists(uncached)

    # assert no change after re-execution of cached expr
    executed1 = expr_cached.execute()
    assert n_scans_after == get_postgres_n_scans(dt)
    assert executed0.equals(executed1)

    # assert NO cache invalidation
    modify_postgres_table(dt)
    executed2 = expr_cached.execute()
    assert executed0.equals(executed2)
    with pytest.raises(Exception):  # noqa: B017
        assert_n_scans_changes(dt, n_scans_after)

    executed3 = expr_cached.ls.uncached.execute()
    assert not executed0.equals(executed3)


def test_postgres_parquet_snapshot(pg, tmp_path):
    def modify_postgres_table(dt):
        (con, name) = (dt.source, dt.name)
        statement = f"""
        INSERT INTO "{name}"
        DEFAULT VALUES
        """
        con.raw_sql(statement)

    def assert_n_scans_changes(dt, n_scans_before):
        do_analyze(dt.source, dt.name)
        for _i in range(10):  # noqa: F402
            # give postgres some time to update its tables
            time.sleep(0.1)
            n_scans_after = get_postgres_n_scans(dt)
            if n_scans_before != n_scans_after:
                return n_scans_after
        else:
            raise

    (from_name, to_name) = ("batting", "batting_to_modify")
    if to_name in pg.tables:
        pg.drop_table(to_name)
    pg_t = pg.create_table(to_name, obj=pg.table(from_name).limit(1000))
    cache = ParquetSnapshotCache.from_kwargs(
        relative_path=tmp_path.joinpath("parquet-snapshot-storage")
    )
    expr = pg_t.group_by("playerID").size().order_by("playerID")
    expr_cached = expr.cache(cache=cache)
    dt = pg_t.op()
    (cache, uncached) = (expr_cached.ls.cache, expr_cached.ls.uncached_one)

    # assert initial state
    assert not cache.exists(uncached)
    n_scans_before = get_postgres_n_scans(dt)
    assert n_scans_before == 0

    # assert first execution state
    executed0 = expr_cached.execute()
    n_scans_after = assert_n_scans_changes(dt, n_scans_before)
    # should we test that SourceCache.get is called?
    assert n_scans_after == 1
    assert cache.exists(uncached)
    assert cache.exists(expr)

    # assert no change after re-execution of cached expr
    executed1 = expr_cached.execute()
    assert n_scans_after == get_postgres_n_scans(dt)
    assert executed0.equals(executed1)

    # assert NO cache invalidation
    modify_postgres_table(dt)
    executed2 = expr_cached.execute()
    assert executed0.equals(executed2)
    with pytest.raises(Exception):  # noqa: B017
        assert_n_scans_changes(dt, n_scans_after)

    executed3 = expr_cached.ls.uncached.execute()
    assert not executed0.equals(executed3)


@pytest.fixture
def shadowed_schema_table(pg):
    """A table in a non-default schema, shadowed by a same-named one in public.

    The two hold different row counts so a lookup that resolves the wrong one
    shows up in ``reltuples`` and in the executed result.
    """
    (schema, name) = (ibis.util.gen_name("schema"), ibis.util.gen_name("t"))
    pg.raw_sql(f'CREATE SCHEMA "{schema}"').close()
    pg.raw_sql(
        f'CREATE TABLE "{schema}"."{name}" AS SELECT generate_series(1, 3) AS x'
    ).close()
    pg.raw_sql(
        f'CREATE TABLE public."{name}" AS SELECT generate_series(1, 5) AS x'
    ).close()
    pg.con.commit()
    yield (schema, name)
    pg.raw_sql(f'DROP SCHEMA "{schema}" CASCADE').close()
    pg.raw_sql(f'DROP TABLE IF EXISTS public."{name}"').close()
    pg.con.commit()


@pytest.mark.parametrize("as_tuple", (False, True))
def test_postgres_cache_non_default_schema(
    pg, shadowed_schema_table, tmp_path, as_tuple
):
    (schema, name) = shadowed_schema_table
    database = (pg.current_catalog, schema) if as_tuple else schema
    t = pg.table(name, database=database)
    public_t = pg.table(name)
    dt = t.op()

    # ibis keeps the postgres schema in Namespace.database
    assert dt.namespace.database == schema
    assert get_postgres_n_reltuples(dt) == 3
    assert get_postgres_n_reltuples(public_t.op()) == 5
    assert get_postgres_n_scans(dt) >= 0
    assert get_postgres_n_changes(dt) >= 0

    cache = ParquetCache.from_kwargs(relative_path=tmp_path)
    (cached, public_cached) = (expr.cache(cache=cache) for expr in (t, public_t))
    assert sorted(cached.execute()["x"]) == [1, 2, 3]
    assert sorted(public_cached.execute()["x"]) == [1, 2, 3, 4, 5]
    assert cached.ls.get_key() != public_cached.ls.get_key()
    assert cached.ls.cache_exists()


@pytest.fixture
def search_path_table(pg):
    """A table only in public, read unqualified while ``search_path`` starts
    at an existing schema that lacks it, so ``current_schema()`` is not
    where the table lives."""
    (schema, name) = (ibis.util.gen_name("schema"), ibis.util.gen_name("t"))
    pg.raw_sql(f'CREATE SCHEMA "{schema}"').close()
    pg.raw_sql(
        f'CREATE TABLE public."{name}" AS SELECT generate_series(1, 4) AS x'
    ).close()
    pg.con.commit()
    t = pg.table(name)
    pg.raw_sql(f'SET search_path TO "{schema}", public').close()
    yield (schema, t)
    pg.raw_sql("SET search_path TO DEFAULT").close()
    pg.raw_sql(f'DROP SCHEMA "{schema}" CASCADE').close()
    pg.raw_sql(f'DROP TABLE IF EXISTS public."{name}"').close()
    pg.con.commit()


def test_postgres_cache_unqualified_follows_search_path(pg, search_path_table):
    (schema, t) = search_path_table
    dt = t.op()

    assert dt.namespace.database is None
    assert pg.current_database == schema
    assert get_postgres_n_reltuples(dt) == 4
    assert get_postgres_n_scans(dt) >= 0
    assert get_postgres_n_changes(dt) >= 0
