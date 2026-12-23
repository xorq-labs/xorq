from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import xorq.api as xo
from xorq.caching.storage import ParquetStorage, ParquetTTLStorage
from xorq.caching.strategy import ModificationTimeStrategy, SnapshotStrategy
from xorq.common.enums import ProvenanceField
from xorq.common.utils.provenance_utils import (
    build_provenance_metadata,
    get_expr_hash,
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


def _users_build_id(con: Any) -> str:
    t = con.create_table("users", pd.DataFrame({"user_id": [1, 2], "age": [25, 32]}))
    return get_expr_hash(t.filter(t.age > 30))


def test_in_memory_sqlite_build_id_does_not_depend_on_the_connection() -> None:
    # both kept alive, so the second cannot reuse the first's address
    first, second = xo.sqlite.connect(), xo.sqlite.connect()
    assert _users_build_id(first) == _users_build_id(second)


def _attached_build_id(tmp_path: Path, filename: str) -> str:
    path = tmp_path / filename
    if not path.exists():
        xo.sqlite.connect(str(path)).create_table("t", pd.DataFrame({"x": [1]}))
    con = xo.sqlite.connect()
    con.attach("other", path)
    return get_expr_hash(con.table("t", database="other"))


def test_in_memory_sqlite_build_id_keeps_two_attached_files_apart(
    tmp_path: Path,
) -> None:
    assert _attached_build_id(tmp_path, "a.db") != _attached_build_id(tmp_path, "b.db")


def test_in_memory_sqlite_build_id_is_one_for_one_attached_file(
    tmp_path: Path,
) -> None:
    assert _attached_build_id(tmp_path, "a.db") == _attached_build_id(tmp_path, "a.db")


def _two_attached_build_id(tmp_path: Path, names: tuple[str, str]) -> str:
    for name in ("first", "second"):
        path = tmp_path / f"{name}.db"
        if not path.exists():
            xo.sqlite.connect(str(path)).create_table(name, pd.DataFrame({"x": [1]}))
    con = xo.sqlite.connect()
    for name in names:
        con.attach(name, tmp_path / f"{name}.db")
    return get_expr_hash(con.table("first", database="first"))


def test_in_memory_sqlite_build_id_ignores_attach_order(tmp_path: Path) -> None:
    assert _two_attached_build_id(
        tmp_path, ("first", "second")
    ) == _two_attached_build_id(tmp_path, ("second", "first"))


def test_file_sqlite_build_id_keeps_the_database(tmp_path: Path) -> None:
    first = xo.sqlite.connect(str(tmp_path / "first.db"))
    second = xo.sqlite.connect(str(tmp_path / "second.db"))
    assert _users_build_id(first) != _users_build_id(second)
