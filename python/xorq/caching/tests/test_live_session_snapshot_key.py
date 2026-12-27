from __future__ import annotations

import gc
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import xorq.api as xo
from xorq.caching import (
    ParquetCache,
    ParquetDummySnapshotCache,
    ParquetSnapshotCache,
    ParquetTTLSnapshotCache,
    SourceSnapshotCache,
)
from xorq.caching.strategy import LiveSourceRecord
from xorq.catalog.catalog import Catalog
from xorq.common.exceptions import SessionTableCollisionError
from xorq.ibis_yaml.compiler import build_expr, load_expr


SESSION_HELD_NAME_ONLY = [
    pytest.param(lambda: xo.duckdb.connect(), id="duckdb", marks=pytest.mark.duckdb),
    pytest.param(
        lambda: xo.datafusion.connect(),
        id="datafusion",
        marks=pytest.mark.datafusion,
    ),
    pytest.param(lambda: xo.pandas.connect(), id="pandas", marks=pytest.mark.pandas),
    pytest.param(lambda: xo.connect(), id="xorq"),
    pytest.param(lambda: xo.sqlite.connect(), id="sqlite", marks=pytest.mark.sqlite),
]

# executing a cached pandas table refuses to transfer it, which is not this
# refusal; its key-only tests keep it
EXECUTABLE = [param for param in SESSION_HELD_NAME_ONLY if param.id != "pandas"]

SNAPSHOT_CACHES = [
    pytest.param(
        lambda path: ParquetSnapshotCache.from_kwargs(base_path=path),
        id="parquet-snapshot",
    ),
    pytest.param(
        lambda path: ParquetTTLSnapshotCache.from_kwargs(base_path=path),
        id="parquet-ttl-snapshot",
    ),
    pytest.param(
        # a fresh source, so no cache table outlives the test
        lambda _: SourceSnapshotCache.from_kwargs(source=xo.connect()),
        id="source-snapshot",
    ),
]

FIRST, SECOND = [1, 2], [10, 20]


@pytest.fixture(autouse=True)
def live_sources(monkeypatch: pytest.MonkeyPatch) -> LiveSourceRecord:
    # the record is per process: give each test its own
    record = LiveSourceRecord()
    monkeypatch.setattr("xorq.caching.strategy.LIVE_SOURCES", record)
    return record


def _session_table(connect: Callable[[], Any], values: list[int]) -> Any:
    return connect().create_table("t", pd.DataFrame({"a": values}))


def _values(expr: Any) -> list[int]:
    return sorted(expr.execute()["a"])


@pytest.mark.parametrize("make_cache", SNAPSHOT_CACHES)
@pytest.mark.parametrize("connect", SESSION_HELD_NAME_ONLY)
def test_two_live_sessions_cached_in_one_union_raise(
    connect: Callable[[], Any], make_cache: Callable[[Path], Any], tmp_path: Path
) -> None:
    # each .cache() node keys one session's "t", so the per-expression
    # refusal sees one session per key; the two keys are one
    cache, into = make_cache(tmp_path / "cache"), xo.connect()
    left = _session_table(connect, FIRST).into_backend(into)
    right = _session_table(connect, SECOND).into_backend(into)
    with pytest.raises(SessionTableCollisionError, match="ParquetCache"):
        left.cache(cache).union(right.cache(cache)).execute()


@pytest.mark.parametrize("make_cache", SNAPSHOT_CACHES)
@pytest.mark.parametrize("connect", EXECUTABLE)
def test_two_live_sessions_cached_in_two_expressions_raise(
    connect: Callable[[], Any], make_cache: Callable[[Path], Any], tmp_path: Path
) -> None:
    # the second expression was served the first one's rows
    cache = make_cache(tmp_path / "cache")
    first = _session_table(connect, FIRST)
    second = _session_table(connect, SECOND)
    assert _values(first.cache(cache)) == FIRST
    with pytest.raises(SessionTableCollisionError, match="still-live"):
        second.cache(cache).execute()


DISJOINT_SNAPSHOT_CACHES = [
    pytest.param(
        lambda path, name: ParquetSnapshotCache.from_kwargs(base_path=path / name),
        id="parquet-snapshot-two-dirs",
    ),
    pytest.param(
        lambda _, __: SourceSnapshotCache.from_kwargs(source=xo.connect()),
        id="source-snapshot-two-sources",
    ),
]


@pytest.mark.parametrize("make_cache", DISJOINT_SNAPSHOT_CACHES)
@pytest.mark.parametrize("connect", EXECUTABLE)
def test_two_live_sessions_cached_into_disjoint_storage_raise(
    connect: Callable[[], Any],
    make_cache: Callable[[Path, str], Any],
    tmp_path: Path,
) -> None:
    # the record is keyed by the key alone, whatever storage each cache uses
    first_cache, second_cache = (
        make_cache(tmp_path, name) for name in ("first", "second")
    )
    first = _session_table(connect, FIRST)
    second = _session_table(connect, SECOND)
    assert _values(first.cache(first_cache)) == FIRST
    with pytest.raises(SessionTableCollisionError, match="whatever storage"):
        second.cache(second_cache).execute()


@pytest.mark.duckdb
def test_the_refusal_qualifies_parquet_cache_for_in_memory_duckdb(
    tmp_path: Path,
) -> None:
    # duckdb's ParquetCache key ignores an in-memory table's data, so the
    # message must not offer ParquetCache to it unqualified. Pins only the
    # qualification's opening; its reason clause and "could serve" are not
    # pinned
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    first = _session_table(xo.duckdb.connect, FIRST)
    second = _session_table(xo.duckdb.connect, SECOND)
    assert _values(first.cache(cache)) == FIRST
    with pytest.raises(
        SessionTableCollisionError,
        match=r"use ParquetCache \(not for in-memory duckdb tables",
    ):
        second.cache(cache).execute()


@pytest.mark.parametrize("connect", SESSION_HELD_NAME_ONLY)
def test_the_ls_key_helpers_raise_for_a_second_live_session(
    connect: Callable[[], Any], tmp_path: Path
) -> None:
    # they derive the key execution would use, so they refuse as it does
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    first = _session_table(connect, FIRST)
    second = _session_table(connect, SECOND)
    assert first.cache(cache).ls.get_key()
    with pytest.raises(SessionTableCollisionError, match="still-live"):
        second.cache(cache).ls.cache_exists()


@pytest.mark.parametrize("connect", EXECUTABLE)
def test_a_collected_sessions_key_serves_the_next_session(
    connect: Callable[[], Any], tmp_path: Path
) -> None:
    # the contract across processes, reached in one: a re-run that holds "t"
    # with new data is the same source, changed, and reads the old snapshot
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    first = _session_table(connect, FIRST)
    source = weakref.ref(first.op().source)
    assert _values(first.cache(cache)) == FIRST
    del first
    gc.collect()
    assert source() is None
    second = _session_table(connect, SECOND)
    assert cache.exists(second)
    assert _values(second.cache(cache)) == FIRST


def test_a_session_kept_alive_only_by_a_cycle_is_not_live(
    tmp_path: Path,
) -> None:
    # the refusal collects before it raises, so a cycle does not refuse a
    # re-run whose first session nothing reaches
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    first = _session_table(xo.connect, FIRST)
    assert _values(first.cache(cache)) == FIRST
    con = first.op().source
    con.cycle = con
    source = weakref.ref(con)
    del first, con
    assert source() is not None
    second = _session_table(xo.connect, SECOND)
    assert _values(second.cache(cache)) == FIRST
    assert source() is None


@pytest.mark.parametrize("connect", EXECUTABLE)
def test_one_session_recached_after_an_insert_serves_the_old_rows(
    connect: Callable[[], Any], tmp_path: Path
) -> None:
    # one live source: the key is data-blind by design
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    table = _session_table(connect, FIRST)
    cached = table.cache(cache)
    assert _values(cached) == FIRST
    table.op().source.insert("t", pd.DataFrame({"a": SECOND}))
    assert _values(cached) == FIRST
    assert _values(cached.ls.uncached) == [*FIRST, *SECOND]


@pytest.mark.parametrize("connect", EXECUTABLE)
def test_a_parquet_cache_over_two_live_sessions_does_not_raise(
    connect: Callable[[], Any], tmp_path: Path
) -> None:
    # the refusal is SnapshotStrategy's alone; ParquetCache's key is meant to
    # follow the data, so whether it does is not asserted here. Claiming one
    # key for both makes the test fail if its strategy claimed at all
    cache = ParquetCache.from_kwargs(base_path=tmp_path / "cache")
    first = _session_table(connect, FIRST)
    second = _session_table(connect, SECOND)
    first.cache(cache).execute()
    second.cache(cache).execute()
    for table in (first, second):
        cache.strategy.claim_key("one-key", table)


@pytest.mark.parametrize("connect", EXECUTABLE)
def test_two_loaded_builds_of_same_named_tables_raise(
    connect: Callable[[], Any], tmp_path: Path
) -> None:
    # a loaded build rehydrates its table into a session of its own
    first, second = (
        load_expr(
            build_expr(_session_table(connect, values), builds_dir=tmp_path / name)
        )
        for name, values in (("first", FIRST), ("second", SECOND))
    )
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    assert _values(first.cache(cache)) == FIRST
    with pytest.raises(SessionTableCollisionError, match="still-live"):
        second.cache(cache).execute()


@pytest.mark.uv_export
def test_two_catalog_entries_of_same_named_tables_raise(tmp_path: Path) -> None:
    # two catalogs: both builds hash alike, so one catalog keeps one entry
    entries = tuple(
        (catalog, catalog.add(build_expr(table, builds_dir=tmp_path / name)).name)
        for name, table in (
            ("first", _session_table(xo.connect, FIRST)),
            ("second", _session_table(xo.connect, SECOND)),
        )
        for catalog in (
            Catalog.from_repo_path(tmp_path / f"{name}-catalog", init=True),
        )
    )
    first, second = (catalog.load(name) for catalog, name in entries)
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    assert _values(first.cache(cache)) == FIRST
    with pytest.raises(SessionTableCollisionError, match="still-live"):
        second.cache(cache).execute()


def test_building_two_live_sessions_uncached_tables_does_not_raise(
    tmp_path: Path,
) -> None:
    # a build projects an uncached root's key without claiming it
    first = _session_table(xo.connect, FIRST)
    second = _session_table(xo.connect, SECOND)
    for name, table in (("first", first), ("second", second)):
        assert build_expr(table, builds_dir=tmp_path / name)


def test_a_dummy_snapshot_cache_claims_no_key(
    live_sources: LiveSourceRecord,
) -> None:
    # the dummy cache is exempt by class, even keyed directly
    cache = ParquetDummySnapshotCache.from_kwargs()
    first = _session_table(xo.connect, FIRST)
    second = _session_table(xo.connect, SECOND)
    assert cache.calc_key(first) == cache.calc_key(second)
    assert len(live_sources) == 0


@pytest.mark.parametrize("connect", EXECUTABLE)
def test_building_an_executed_snapshot_cached_root_does_not_raise(
    connect: Callable[[], Any], tmp_path: Path
) -> None:
    # a build projects its root's key from a copy whose session tables it
    # moved into sessions of its own: one session, not two
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    cached = _session_table(connect, FIRST).cache(cache)
    assert _values(cached) == FIRST
    assert build_expr(cached, builds_dir=tmp_path / "builds")


def test_one_name_under_two_keys_does_not_raise(tmp_path: Path) -> None:
    # the record is keyed by the computed key, not by the table's name
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    first = _session_table(xo.connect, FIRST)
    second = _session_table(xo.connect, SECOND)
    assert _values(first.cache(cache)) == FIRST
    assert _values(second.filter(second.a > 10).cache(cache)) == [20]


def test_the_record_holds_no_session_alive(
    live_sources: LiveSourceRecord, tmp_path: Path
) -> None:
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    table = _session_table(xo.connect, FIRST)
    cache.calc_key(table)
    assert len(live_sources) == 1
    del table
    gc.collect()
    assert len(live_sources) == 0


def _attached_session_table(attach: Path, values: list[int]) -> Any:
    con = xo.sqlite.connect()
    con.attach("other", attach)
    return con.create_table("t", pd.DataFrame({"a": values})).into_backend(xo.connect())


def _attached_union_key(tmp_path: Path, attaches: tuple[str, str]) -> str:
    for name in set(attaches):
        xo.sqlite.connect(str(tmp_path / name)).create_table(
            "o", pd.DataFrame({"a": [0]}), overwrite=True
        )
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    first, second = (
        _attached_session_table(tmp_path / name, values)
        for name, values in zip(attaches, (FIRST, SECOND))
    )
    return first.union(second).cache(cache).ls.get_key()


@pytest.mark.sqlite
def test_two_in_memory_sqlite_sessions_attaching_different_files_do_not_raise(
    tmp_path: Path,
) -> None:
    # their keys differ by the attached files, so one expression may hold both
    assert _attached_union_key(tmp_path, ("a.db", "b.db"))


@pytest.mark.sqlite
def test_two_in_memory_sqlite_sessions_attaching_one_file_raise(
    tmp_path: Path,
) -> None:
    with pytest.raises(SessionTableCollisionError, match="files its connection"):
        _attached_union_key(tmp_path, ("a.db", "a.db"))
