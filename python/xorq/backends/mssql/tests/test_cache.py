"""Caches over SQL Server, live (kata 8nha).

``SourceStorage.put`` picks its path from the backend of the VALUE, not of the
storage: an mssql value on the storage's own connection is written with a
server-side ``SELECT ... INTO``, an mssql value on another connection streams
through ``read_record_batches``, and a value from a local engine (duckdb,
datafusion) is not remote, so it arrives as a ``pa.Table`` that
``create_table`` bulk-loads over ADBC.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pyarrow as pa
import pytest

import xorq.api as xo
from xorq.backends.mssql import Backend
from xorq.caching import (
    ParquetCache,
    ParquetSnapshotCache,
    SourceCache,
    SourceSnapshotCache,
)
from xorq.caching.storage import ParquetStorage, SourceStorage
from xorq.common.utils.mssql_utils import MSSQLFreshnessUnavailable
from xorq.vendor.ibis import util
from xorq.vendor.ibis.expr import types as ir


EXPECTED_IDS = list(range(10))


def ids_of(table: ir.Table) -> list[int]:
    return sorted(table.to_pyarrow()["id"].to_pylist())


class Spy:
    """Records which of a backend's write methods ``put`` called, and with
    what kind of object, then calls through."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, con: Backend) -> None:
        self.calls: list[tuple[str, type]] = []
        for method in ("create_table", "read_record_batches"):
            monkeypatch.setattr(con, method, self._wrap(method, getattr(con, method)))

    def _wrap(self, method: str, fn: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            # create_table(name, obj) and read_record_batches(batches, name)
            obj = args[1] if method == "create_table" else args[0]
            self.calls.append((method, type(obj)))
            return fn(*args, **kwargs)

        return wrapper


@pytest.fixture
def other_con(mssql_settings: dict) -> Iterator[Backend]:
    """A second connection to the same server and database."""
    other = xo.mssql.connect(**mssql_settings)
    yield other
    other.disconnect()


@pytest.fixture
def key(con: Backend) -> Iterator[str]:
    name = util.gen_name("mssql_cache_put")
    yield name
    con.drop_table(name, force=True)


def test_put_of_a_value_on_the_same_connection_is_a_server_side_ctas(
    con: Backend, alltypes: ir.Table, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = Spy(monkeypatch, con)
    value = alltypes.filter(alltypes.id < 10).select("id")
    got = SourceStorage(source=con).put(key, value.op())
    [(method, typ)] = spy.calls
    assert method == "create_table"
    assert issubclass(typ, ir.Table)
    assert ids_of(got.to_expr()) == EXPECTED_IDS


def test_put_of_a_value_on_another_mssql_connection_streams_record_batches(
    con: Backend,
    other_con: Backend,
    key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = Spy(monkeypatch, con)
    other = other_con.table("functional_alltypes")
    value = other.filter(other.id < 10).select("id")
    got = SourceStorage(source=con).put(key, value.op())
    [(method, typ)] = spy.calls
    assert method == "read_record_batches"
    assert issubclass(typ, pa.RecordBatchReader)
    assert ids_of(got.to_expr()) == EXPECTED_IDS


@pytest.mark.parametrize(
    "local",
    (pytest.param("duckdb", id="duckdb"), pytest.param("datafusion", id="datafusion")),
)
def test_put_of_a_local_value_bulk_loads_an_arrow_table(
    con: Backend, key: str, local: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_con = getattr(xo, local).connect()
    value = local_con.create_table(
        util.gen_name("local"), pa.table({"id": EXPECTED_IDS[::-1]})
    )
    ingested = []
    real_ingest = con.adbc.adbc_ingest
    monkeypatch.setattr(
        type(con.adbc),
        "adbc_ingest",
        lambda self, *args, **kwargs: (
            ingested.append(args[0]) or real_ingest(*args, **kwargs)
        ),
    )
    spy = Spy(monkeypatch, con)
    got = SourceStorage(source=con).put(key, value.op())
    assert spy.calls == [("create_table", pa.Table)]
    assert ingested == [key]
    assert ids_of(got.to_expr()) == EXPECTED_IDS


def _counting_puts(monkeypatch: pytest.MonkeyPatch, cls: type) -> list[str]:
    puts = []
    real_put = cls.put

    def put(self, key, value, parquet_metadata=None):
        puts.append(key)
        return real_put(self, key, value, parquet_metadata=parquet_metadata)

    monkeypatch.setattr(cls, "put", put)
    return puts


def test_source_snapshot_cache_misses_then_hits(
    con: Backend, alltypes: ir.Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    puts = _counting_puts(monkeypatch, SourceStorage)
    expr = alltypes.filter(alltypes.id < 10).select("id")
    cached = expr.cache(cache=SourceSnapshotCache.from_kwargs(source=con))
    try:
        assert not cached.ls.cache_exists()
        assert sorted(cached.execute()["id"]) == EXPECTED_IDS
        assert cached.ls.cache_exists()
        assert sorted(cached.execute()["id"]) == EXPECTED_IDS
        assert len(puts) == 1
        assert puts[0] in con.list_tables()
    finally:
        con.drop_table(cached.ls.get_key(), force=True)


def test_parquet_snapshot_cache_misses_then_hits(
    alltypes: ir.Table, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    puts = _counting_puts(monkeypatch, ParquetStorage)
    expr = alltypes.filter(alltypes.id < 10).select("id")
    cached = expr.cache(
        cache=ParquetSnapshotCache.from_kwargs(relative_path=tmp_path / "snap")
    )
    assert not cached.ls.cache_exists()
    assert sorted(cached.execute()["id"]) == EXPECTED_IDS
    assert cached.ls.cache_exists()
    assert sorted(cached.execute()["id"]) == EXPECTED_IDS
    assert len(puts) == 1


@pytest.mark.parametrize(
    "make_cache",
    (
        pytest.param(
            lambda con, tmp_path: ParquetCache.from_kwargs(relative_path=tmp_path),
            id="ParquetCache",
        ),
        pytest.param(
            lambda con, tmp_path: SourceCache.from_kwargs(source=con),
            id="SourceCache",
        ),
    ),
)
def test_freshness_caches_refuse_an_untracked_table(
    con: Backend, alltypes: ir.Table, tmp_path: Path, make_cache: Callable
) -> None:
    """``functional_alltypes`` has no change tracking, so no data-sensitive
    key can be built for it: the freshness caches refuse rather than
    recompute or serve a stale entry."""
    expr = alltypes.filter(alltypes.id < 10).select("id")
    with pytest.raises(MSSQLFreshnessUnavailable):
        expr.cache(cache=make_cache(con, tmp_path)).execute()
