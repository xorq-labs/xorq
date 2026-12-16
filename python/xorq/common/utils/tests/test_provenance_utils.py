from __future__ import annotations

import datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import xorq.api as xo
import xorq.common.utils.provenance_utils as provenance_utils
from xorq.caching import (
    ParquetCache,
    ParquetDummySnapshotCache,
    ParquetSnapshotCache,
)
from xorq.caching.storage import ParquetStorage, ParquetTTLStorage
from xorq.caching.strategy import ModificationTimeStrategy, SnapshotStrategy
from xorq.common.enums import ProvenanceField
from xorq.common.utils.provenance_utils import (
    build_provenance_metadata,
    get_expr_hash,
    get_expr_hash_and_cache_key,
    inject_metadata_into_schema,
    read_parquet_provenance,
)


def test_build_provenance_metadata():
    F = ProvenanceField
    strategy = SnapshotStrategy()
    storage = ParquetStorage()
    t = xo.memtable({"x": [1, 2, 3]})
    meta = build_provenance_metadata(t, strategy, storage)

    assert F.expr_hash.encode() in meta
    assert meta[F.expr_hash.encode()] == get_expr_hash(t).encode()
    assert meta[F.cache_strategy.encode()] == b"SnapshotStrategy"
    assert meta[F.cache_storage.encode()] == b"ParquetStorage"
    assert F.cache_ttl_seconds.encode() not in meta


def test_build_provenance_metadata_with_ttl():
    F = ProvenanceField
    strategy = SnapshotStrategy()
    storage = ParquetTTLStorage(ttl=datetime.timedelta(hours=2))
    t = xo.memtable({"y": [10, 20]})
    meta = build_provenance_metadata(t, strategy, storage)

    assert meta[F.expr_hash.encode()] == get_expr_hash(t).encode()
    assert meta[F.cache_strategy.encode()] == b"SnapshotStrategy"
    assert meta[F.cache_storage.encode()] == b"ParquetTTLStorage"
    assert meta[F.cache_ttl_seconds.encode()] == b"7200"


def test_build_provenance_metadata_modification_time():
    F = ProvenanceField
    strategy = ModificationTimeStrategy()
    storage = ParquetStorage()
    t = xo.memtable({"z": [1]})
    meta = build_provenance_metadata(t, strategy, storage)

    assert meta[F.cache_strategy.encode()] == b"ModificationTimeStrategy"


def test_inject_metadata_into_schema():
    schema = pa.schema([("x", pa.int64())])
    meta = {b"xorq:expr_hash": b"test"}
    result = inject_metadata_into_schema(schema, meta)

    assert result.metadata[b"xorq:expr_hash"] == b"test"


def test_inject_metadata_preserves_existing():
    schema = pa.schema([("x", pa.int64())]).with_metadata({b"pandas": b"existing"})
    meta = {b"xorq:expr_hash": b"test"}
    result = inject_metadata_into_schema(schema, meta)

    assert result.metadata[b"pandas"] == b"existing"
    assert result.metadata[b"xorq:expr_hash"] == b"test"


def _write_test_parquet(path, metadata_dict=None):
    schema = pa.schema([("x", pa.int64())])
    if metadata_dict is not None:
        schema = inject_metadata_into_schema(schema, metadata_dict)
    table = pa.table({"x": [1, 2, 3]}, schema=schema)
    pq.write_table(table, path)


def test_read_parquet_provenance(tmp_path):
    F = ProvenanceField
    path = tmp_path / "test.parquet"
    meta = {F.expr_hash.encode(): b"abc", F.cache_strategy.encode(): b"Snapshot"}
    _write_test_parquet(path, meta)
    prov = read_parquet_provenance(path)
    assert prov == {
        F.expr_hash: "abc",
        F.cache_strategy: "Snapshot",
    }


def test_read_parquet_provenance_none_without_metadata(tmp_path):
    path = tmp_path / "test.parquet"
    _write_test_parquet(path)
    assert read_parquet_provenance(path) is None


def test_parquet_storage_embeds_metadata():
    cache = xo.ParquetSnapshotCache.from_kwargs()
    t = xo.memtable({"x": [1, 2, 3]})
    expr = t.cache(cache=cache)
    expr.execute()

    cached_nodes = expr.ls.cached_nodes
    assert cached_nodes, "expression must have cached nodes"

    cn = cached_nodes[0]
    key = cn.cache.calc_key(cn.parent)
    path = cn.cache.storage.get_path(key)
    assert path.exists()

    F = ProvenanceField
    prov = read_parquet_provenance(path)
    assert prov is not None
    assert prov[F.expr_hash] == get_expr_hash(expr)
    assert prov[F.cache_strategy] == "SnapshotStrategy"
    assert prov[F.cache_storage] == "ParquetStorage"


def test_parquet_ttl_storage_embeds_ttl():
    F = ProvenanceField
    cache = xo.ParquetTTLSnapshotCache(
        strategy=SnapshotStrategy(),
        storage=ParquetTTLStorage(ttl=datetime.timedelta(hours=6)),
    )
    t = xo.memtable({"y": [10, 20]})
    expr = t.cache(cache=cache)
    expr.execute()

    cached_nodes = expr.ls.cached_nodes
    assert cached_nodes

    cn = cached_nodes[0]
    key = cn.cache.calc_key(cn.parent)
    path = cn.cache.storage.get_path(key)
    assert path.exists()

    prov = read_parquet_provenance(path)
    assert prov is not None
    assert prov[F.cache_ttl_seconds] == "21600"


def _nested_backends():
    return (
        xo.memtable({"a": [1, 2, 3], "b": [4, 5, 6]})
        .into_backend(xo.duckdb.connect(), "into_duck")
        .filter(xo._.a > 1)
        .into_backend(xo.connect(), "into_df")
        .select("b")
    )


def _cached(tmp_path):
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path)
    return _nested_backends().cache(cache)


def _read_parquet(tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3]}), path)
    return xo.deferred_read_parquet(path, xo.connect(), "t").filter(xo._.a > 1)


def _teed(tmp_path):
    return _nested_backends().tee(tmp_path / "teed.parquet")


@pytest.mark.parametrize(
    "make_expr, make_cache, one_pass",
    [
        # one pass: a snapshot key over upstreams in RemoteTables
        (
            lambda tmp: _nested_backends(),
            lambda tmp: ParquetDummySnapshotCache.from_kwargs(),
            True,
        ),
        # one pass: keyed as the cached expression's own cache keys it
        (_cached, lambda tmp: ParquetSnapshotCache.from_kwargs(base_path=tmp), True),
        # two passes: a key from another strategy
        (_read_parquet, lambda tmp: ParquetCache.from_kwargs(base_path=tmp), False),
        # two passes: a tee counts in the build hash, not in the key
        (_teed, lambda tmp: ParquetDummySnapshotCache.from_kwargs(), False),
    ],
    ids=["nested-backends", "cached", "modification-time", "tee"],
)
def test_expr_hash_and_cache_key_equal_the_separate_calls(
    tmp_path, monkeypatch, make_expr, make_cache, one_pass
):
    expr = make_expr(tmp_path)
    cache = make_cache(tmp_path)
    keyed = expr.as_table()
    separate = (get_expr_hash(expr), cache.calc_key(keyed))

    separate_calls = []
    monkeypatch.setattr(
        provenance_utils,
        "get_expr_hash",
        lambda e: separate_calls.append(e) or get_expr_hash(e),
    )
    assert get_expr_hash_and_cache_key(expr, cache, keyed) == separate
    assert bool(separate_calls) is not one_pass
