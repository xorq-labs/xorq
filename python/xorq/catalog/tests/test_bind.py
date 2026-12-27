from __future__ import annotations

import gc
import warnings
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import xorq.api as xo
from xorq.caching import ParquetCache
from xorq.catalog.backend import GitBackend
from xorq.catalog.bind import (
    CatalogTag,
    _make_source_expr,
    _validate_schema,
    bind,
    fuse_catalog_source,
)
from xorq.catalog.catalog import Catalog, CatalogEntry
from xorq.catalog.composer import ExprComposer
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.common.utils.graph_utils import find_all_sources, walk_nodes
from xorq.common.utils.lineage_utils import catalog_source_remote_tables
from xorq.expr.relations import CacheTag, HashingTag, Read, RemoteTable
from xorq.ibis_yaml.compiler import ConCacheDuckDBWarning
from xorq.ibis_yaml.enums import ExprKind
from xorq.vendor.ibis import Schema
from xorq.vendor.ibis.expr import operations as ops
from xorq.vendor.ibis.expr.types.core import ExprMetadata


@pytest.fixture
def catalog(tmpdir):
    repo = Catalog.init_repo_path(Path(tmpdir).joinpath("bind-repo"))
    return Catalog(backend=GitBackend(repo=repo))


@pytest.fixture
def source_expr():
    return xo.memtable(
        {"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0], "name": ["a", "b", "c"]}
    )


@pytest.fixture
def transform_expr(source_expr):
    """An unbound transform that filters on amount > 0."""
    schema = source_expr.schema()
    unbound = ops.UnboundTable(name="placeholder", schema=schema).to_expr()
    return unbound.filter(unbound.amount > 0).select("user_id", "amount")


@pytest.fixture
def catalog_with_entries(catalog, source_expr, transform_expr):
    """Catalog populated with a source and an unbound transform."""
    source_entry = catalog.add(source_expr, aliases=("my-source",))
    transform_entry = catalog.add(transform_expr, aliases=("my-transform",))
    return catalog, source_entry, transform_entry


@pytest.fixture
def catalog_with_bound(catalog_with_entries):
    """Catalog with source, transform, bound entry, and a second transform."""
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry)
    bound_entry = catalog.add(bound, aliases=("bound1",))

    output_schema = bound.as_table().schema()
    unbound2 = ops.UnboundTable(name="ph2", schema=output_schema).to_expr()
    transform2 = unbound2.filter(unbound2.amount > 15)
    transform2_entry = catalog.add(transform2, aliases=("transform2",))
    return catalog, bound_entry, transform2_entry


# --- ExprKind tests ---


def test_source_kind(source_expr):
    meta = ExprMetadata.from_expr(source_expr)
    assert meta.kind == ExprKind.Source


def test_unbound_kind(transform_expr):
    meta = ExprMetadata.from_expr(transform_expr)
    assert meta.kind == ExprKind.UnboundExpr
    assert meta.schema_in is not None


def test_bound_kind(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry)
    meta = ExprMetadata.from_expr(bound)
    assert meta.kind == ExprKind.Composed
    assert len(meta.composed_from) == 2
    source_entries = [s for s in meta.composed_from if s["kind"] == "source"]
    assert len(source_entries) == 1


def test_bound_to_dict_includes_composed_from(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry)
    meta = ExprMetadata.from_expr(bound)
    d = meta.to_dict()
    assert d["kind"] == "composed"
    assert "composed_from" in d
    assert len(d["composed_from"]) == 2


def test_chained_bind_kind(catalog_with_bound):
    catalog, bound_entry, transform2_entry = catalog_with_bound
    bound2 = bind(bound_entry, transform2_entry)
    meta = ExprMetadata.from_expr(bound2)
    assert meta.kind == ExprKind.Composed
    assert len(meta.composed_from) >= 1


# --- Schema validation tests ---


def test_validate_schema_exact_match():
    s = Schema({"a": "int64", "b": "string"})
    _validate_schema(s, s, "src", "trn")


def test_validate_schema_superset_match():
    source = Schema({"a": "int64", "b": "string", "c": "float64"})
    transform = Schema({"a": "int64", "b": "string"})
    _validate_schema(source, transform, "src", "trn")


def test_validate_schema_missing_column():
    source = Schema({"a": "int64"})
    transform = Schema({"a": "int64", "b": "string"})
    with pytest.raises(ValueError, match="missing"):
        _validate_schema(source, transform, "src", "trn")


def test_validate_schema_type_mismatch():
    source = Schema({"a": "int64", "b": "string"})
    transform = Schema({"a": "int64", "b": "float64"})
    with pytest.raises(ValueError, match="type mismatch"):
        _validate_schema(source, transform, "src", "trn")


def test_validate_schema_missing_and_type_mismatch():
    source = Schema({"a": "int64", "b": "string"})
    transform = Schema({"a": "float64", "c": "int64"})
    with pytest.raises(ValueError, match="missing") as exc_info:
        _validate_schema(source, transform, "src", "trn")
    assert "type mismatch" in str(exc_info.value)


# --- Bind tests ---


def test_bind_produces_expr(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry)
    assert bound is not None
    meta = ExprMetadata.from_expr(bound)
    assert meta.kind == ExprKind.Composed


def test_bind_not_unbound_raises(catalog_with_entries):
    catalog, source_entry, _ = catalog_with_entries
    with pytest.raises(ValueError, match="no UnboundTable"):
        bind(source_entry, source_entry)


def test_bind_roundtrip_catalog(catalog_with_entries):
    """Bound entry can be added to catalog and loaded back."""
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry)
    bound_entry = catalog.add(bound, aliases=("bound-result",))
    assert bound_entry.kind == ExprKind.Composed
    assert len(bound_entry.composed_from) == 2


def test_bind_with_alias(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry, alias="custom-alias")
    meta = ExprMetadata.from_expr(bound)
    source_sources = tuple(s for s in meta.composed_from if s["kind"] == "source")
    assert source_sources[0]["alias"] == "custom-alias"


def test_bind_bound_entry_as_source(catalog_with_bound):
    """A bound entry can be used as the source for another bind."""
    catalog, bound_entry, transform2_entry = catalog_with_bound
    bound2 = bind(bound_entry, transform2_entry)
    assert bound2 is not None
    meta = ExprMetadata.from_expr(bound2)
    assert meta.kind == ExprKind.Composed


def test_bind_bound_entry_executes(catalog_with_bound):
    """Binding a bound entry produces an executable expression."""
    catalog, bound_entry, transform2_entry = catalog_with_bound
    bound2 = bind(bound_entry, transform2_entry)
    result = bound2.execute()
    assert len(result) == 2
    assert set(result["user_id"]) == {2, 3}


def test_bind_bound_roundtrip_catalog(catalog_with_bound):
    """Chained bind can be added to catalog and loaded back."""
    catalog, bound_entry, transform2_entry = catalog_with_bound
    bound2 = bind(bound_entry, transform2_entry)
    bound2_entry = catalog.add(bound2, aliases=("bound2",))
    assert bound2_entry.kind == ExprKind.Composed
    assert len(bound2_entry.composed_from) >= 1


def test_bind_schema_mismatch(catalog):
    """Binding incompatible schemas raises ValueError."""
    source = xo.memtable({"x": [1, 2], "y": ["a", "b"]})
    schema = xo.Schema({"a": "int64", "b": "float64"})
    unbound = ops.UnboundTable(name="placeholder", schema=schema).to_expr()
    transform = unbound.filter(unbound.a > 0)

    source_entry = catalog.add(source)
    transform_entry = catalog.add(transform)

    with pytest.raises(ValueError, match="mismatch"):
        bind(source_entry, transform_entry)


def test_bind_variadic(catalog_with_entries):
    """bind(source, t1, t2) chains all transforms in one call."""
    catalog, source_entry, transform_entry = catalog_with_entries

    output_schema = xo.Schema({"user_id": "int64", "amount": "float64"})
    ub2 = ops.UnboundTable(name="ph2", schema=output_schema).to_expr()
    t2_entry = catalog.add(ub2.filter(ub2.amount > 15), aliases=("t2",))

    bound = bind(source_entry, transform_entry, t2_entry)
    result = bound.execute()
    assert len(result) == 2
    assert set(result["user_id"]) == {2, 3}


def test_bind_no_transforms_raises(catalog_with_entries):
    """bind() with zero transforms raises ValueError."""
    _, source_entry, _ = catalog_with_entries
    with pytest.raises(ValueError, match="At least one transform"):
        bind(source_entry)


def test_bind_plain_expr_as_transform_raises(catalog_with_entries):
    """Using a source (no UnboundTable) as transform raises ValueError."""
    catalog, source_entry, _ = catalog_with_entries
    another_source = xo.memtable({"user_id": [4], "amount": [40.0]})
    another_entry = catalog.add(another_source, aliases=("another-source",))
    with pytest.raises(ValueError, match="no UnboundTable"):
        bind(source_entry, another_entry)


def test_bind_cross_catalog_raises(catalog_with_entries, tmpdir):
    """Binding entries from different catalogs raises ValueError."""
    catalog, source_entry, _ = catalog_with_entries
    other_repo = Catalog.init_repo_path(Path(tmpdir).joinpath("other-repo"))
    other_catalog = Catalog(backend=GitBackend(repo=other_repo))
    other_transform = xo.memtable({"user_id": [1], "amount": [10.0]})
    schema = other_transform.schema()
    unbound = ops.UnboundTable(name="ph", schema=schema).to_expr()
    transform = unbound.filter(unbound.amount > 0)
    other_entry = other_catalog.add(transform)
    with pytest.raises(ValueError, match="Got multiple catalogs"):
        bind(source_entry, other_entry)


# --- get_catalog_entry tests ---


def test_get_catalog_entry_by_name(catalog_with_entries):
    catalog, source_entry, _ = catalog_with_entries
    resolved = catalog.get_catalog_entry(source_entry.name)
    assert resolved.name == source_entry.name


def test_get_catalog_entry_by_alias(catalog_with_entries):
    catalog, source_entry, _ = catalog_with_entries
    resolved = catalog.get_catalog_entry("my-source", maybe_alias=True)
    assert resolved.name == source_entry.name


def test_get_catalog_entry_unknown_raises(catalog_with_entries):
    catalog, _, _ = catalog_with_entries
    with pytest.raises(ValueError, match="not found"):
        catalog.get_catalog_entry("nonexistent", maybe_alias=True)


# --- catalog.load() tests ---


def test_catalog_source_returns_catalog_source_expr(catalog_with_entries):
    catalog, source_entry, _ = catalog_with_entries
    expr = catalog.load("my-source")
    assert expr is not None
    meta = ExprMetadata.from_expr(expr)
    assert meta.kind == ExprKind.Composed
    assert len(meta.composed_from) == 1
    assert meta.composed_from[0]["kind"] == "source"
    assert meta.composed_from[0]["entry_name"] == source_entry.name


def test_catalog_source_by_name(catalog_with_entries):
    catalog, source_entry, _ = catalog_with_entries
    expr = catalog.load(source_entry.name)
    meta = ExprMetadata.from_expr(expr)
    assert meta.composed_from[0]["kind"] == "source"


def test_catalog_source_executes(catalog_with_entries):
    catalog, _, _ = catalog_with_entries
    expr = catalog.load("my-source")
    result = expr.execute()
    assert len(result) == 3


@pytest.fixture
def one_profile_catalog(
    catalog: Catalog, tmp_path: Path
) -> tuple[Catalog, tuple[CatalogEntry, ...]]:
    """Two source entries, each built on its own connection to one sqlite file.

    Both connections share one profile (con_name + kwargs), so a shared
    ``con_cache`` hydrates them onto one connection; without it each load
    hydrates its own.
    """
    db_path = str(tmp_path / "shared.sqlite")
    seed = xo.sqlite.connect(db_path)
    seed.create_table("left", pd.DataFrame({"id": [1, 2], "v": ["a", "b"]}))
    seed.create_table("right", pd.DataFrame({"id": [1, 2], "w": ["x", "y"]}))
    entries = tuple(
        catalog.add(xo.sqlite.connect(db_path).table(name), aliases=(name,))
        for name in ("left", "right")
    )
    return catalog, entries


def test_catalog_load_con_cache_shares_one_connection_per_profile(
    one_profile_catalog: tuple[Catalog, tuple[CatalogEntry, ...]],
) -> None:
    catalog, entries = one_profile_catalog
    con_cache = {}
    left, right = (
        catalog.load(name, con_cache=con_cache) for name in ("left", "right")
    )

    (con,) = con_cache.values()
    assert left._find_backend() is right._find_backend() is con
    joined = left.join(right, "id")
    assert sorted(joined.execute().itertuples(index=False, name=None)) == [
        (1, "a", "x"),
        (2, "b", "y"),
    ]
    tagged = {
        alias: catalog_source_remote_tables(expr)
        for alias, expr in (("left", left), ("right", right))
    }
    assert {alias: len(rts) for alias, rts in tagged.items()} == {
        "left": 1,
        "right": 1,
    }
    assert all(rt.source is con for rts in tagged.values() for rt in rts)
    composed = catalog.add(joined, aliases=("joined",))
    assert sorted(
        (source["kind"], source["entry_name"]) for source in composed.composed_from
    ) == sorted(("source", entry.name) for entry in entries)


def test_catalog_load_without_con_cache_hydrates_per_load(
    one_profile_catalog: tuple[Catalog, tuple[CatalogEntry, ...]],
) -> None:
    catalog, _ = one_profile_catalog
    left, right = (catalog.load(name) for name in ("left", "right"))
    assert left._find_backend() is not right._find_backend()
    with pytest.raises(Exception, match="Multiple backends found"):
        left.join(right, "id").execute()


def test_catalog_load_con_and_con_cache_are_independent(
    one_profile_catalog: tuple[Catalog, tuple[CatalogEntry, ...]],
) -> None:
    """con_cache hydrates the entry; con picks the wrapping RemoteTable's backend."""
    catalog, _ = one_profile_catalog
    con_cache = {}
    local = xo.connect()
    left = catalog.load("left", con=local, con_cache=con_cache)

    (con,) = con_cache.values()
    (rt,) = catalog_source_remote_tables(left)
    assert rt.source is local
    assert rt.remote_expr._find_backend() is con


def test_catalog_load_con_cache_is_keyword_only(
    one_profile_catalog: tuple[Catalog, tuple[CatalogEntry, ...]],
) -> None:
    catalog, _ = one_profile_catalog
    with pytest.raises(TypeError, match="positional argument"):
        catalog.load("left", None, {})


def test_catalog_bind_con_cache_shares_connections(
    one_profile_catalog: tuple[Catalog, tuple[CatalogEntry, ...]],
) -> None:
    catalog, _ = one_profile_catalog
    unbound = ops.UnboundTable(
        name="placeholder", schema=Schema({"id": "int64", "v": "string"})
    ).to_expr()
    transform = catalog.add(unbound.filter(unbound.id > 1))
    con_cache = {}
    bound = catalog.bind(
        catalog.get_catalog_entry("left", maybe_alias=True),
        transform,
        con_cache=con_cache,
    )
    right = catalog.load("right", con_cache=con_cache)

    (con,) = con_cache.values()
    assert bound.join(right, "id")._find_backend() is con


@pytest.fixture
def duckdb_catalog(catalog: Catalog, tmp_path: Path) -> Catalog:
    """Two source entries, each a deferred parquet read on its own in-memory
    duckdb connection: one profile, so ``con_cache`` would share it."""
    for name, v in (("a", 100), ("b", -1)):
        path = tmp_path / f"{name}.parquet"
        pd.DataFrame({"id": [1], "v": [v]}).to_parquet(path)
        catalog.add(
            deferred_read_parquet(str(path), xo.duckdb.connect()), aliases=(name,)
        )
    return catalog


def test_catalog_load_duckdb_executes_unfused(duckdb_catalog: Catalog) -> None:
    """w4c7: the RemoteTable around a duckdb load is not put on the connection
    its payload streams from (duckdb streams one result per connection)."""
    loaded = duckdb_catalog.load("a")
    (rt,) = catalog_source_remote_tables(loaded)
    assert rt.source is not rt.remote_expr._find_backend()
    assert list(loaded.execute().itertuples(index=False, name=None)) == [(1, 100)]


def test_catalog_load_without_con_cache_does_not_warn(duckdb_catalog: Catalog) -> None:
    """The unshared-duckdb warning is for a caller who passed ``con_cache``."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConCacheDuckDBWarning)
        duckdb_catalog.load("a")


def test_catalog_load_con_cache_gives_duckdb_loads_their_own_connections(
    duckdb_catalog: Catalog,
) -> None:
    """w4c7: ``con_cache`` does not share a duckdb connection between loads; the
    loads wrap on one host connection instead, so they still compose, and the
    join runs unfused and fused."""
    con_cache = {}
    with pytest.warns(ConCacheDuckDBWarning, match="duckdb streams one result"):
        left, right = (
            duckdb_catalog.load(name, con_cache=con_cache) for name in ("a", "b")
        )
    (left_rt,), (right_rt,) = map(catalog_source_remote_tables, (left, right))
    (host,) = (
        con for key, con in con_cache.items() if key.startswith("remote-table-host:")
    )
    payloads = (
        left_rt.remote_expr._find_backend(),
        right_rt.remote_expr._find_backend(),
    )
    assert left_rt.source is right_rt.source is host
    assert sorted(map(id, con_cache.values())) == sorted(map(id, (host, *payloads)))
    assert len(con_cache) == 3
    joined = left.join(right.rename(w="v"), "id")
    # the dict's owner can close every connection the join runs on
    assert {id(con) for con in find_all_sources(joined)} == set(
        map(id, con_cache.values())
    )
    assert [
        list(expr.execute().itertuples(index=False, name=None))
        for expr in (joined, joined.ls.fused)
    ] == [[(1, 100, -1)], [(1, 100, -1)]]


def test_catalog_load_con_wins_over_the_duckdb_host(duckdb_catalog: Catalog) -> None:
    """An explicit ``con`` wraps an in-memory duckdb load, not a host
    connection: with ``con_cache`` no host is created, so N loads hold N
    connections."""
    con = xo.connect()
    con_cache = {}
    with pytest.warns(ConCacheDuckDBWarning):
        loaded = duckdb_catalog.load("a", con=con, con_cache=con_cache)
    (rt,) = catalog_source_remote_tables(loaded)
    assert (rt.source is con, len(con_cache)) == (True, 1)


def test_catalog_load_file_duckdb_wraps_on_its_own_connection(
    catalog: Catalog, tmp_path: Path
) -> None:
    """Without ``con_cache``, a file-backed duckdb entry's ``RemoteTable`` goes
    on the connection its payload hydrated onto, as on main: only unnamed
    in-memory duckdb gets a host connection."""
    db_path = str(tmp_path / "own.duckdb")
    seed = xo.duckdb.connect(db_path)
    seed.create_table("l", pd.DataFrame({"id": [1], "v": [100]}))
    seed.disconnect()
    catalog.add(xo.duckdb.connect(db_path).table("l"), aliases=("l",))
    (rt,) = catalog_source_remote_tables(catalog.load("l"))
    assert rt.source is rt.remote_expr._find_backend()


def test_catalog_load_con_cache_shares_file_duckdb_and_fuses(
    catalog: Catalog, tmp_path: Path
) -> None:
    """w4c7 leaves file-backed duckdb as it was: entries reading persistent
    tables of one file share one connection through ``con_cache``, wrap on it,
    and the fused join runs as one query."""
    db_path = str(tmp_path / "shared.duckdb")
    seed = xo.duckdb.connect(db_path)
    seed.create_table("l", pd.DataFrame({"id": [1], "v": [100]}))
    seed.create_table("r", pd.DataFrame({"id": [1], "w": [-1]}))
    seed.disconnect()
    for name in ("l", "r"):
        catalog.add(xo.duckdb.connect(db_path).table(name), aliases=(name,))
    con_cache = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConCacheDuckDBWarning)
        left, right = (catalog.load(name, con_cache=con_cache) for name in ("l", "r"))
    (con,) = con_cache.values()
    assert all(
        rt.source is con
        for expr in (left, right)
        for rt in catalog_source_remote_tables(expr)
    )
    fused = left.join(right, "id").ls.fused
    assert not walk_nodes(RemoteTable, fused)
    assert list(fused.execute().itertuples(index=False, name=None)) == [(1, 100, -1)]


def test_catalog_source_tag_enters_the_build_hash(
    one_profile_catalog: tuple[Catalog, tuple[CatalogEntry, ...]],
) -> None:
    """HashingTag metadata is hashed by design (see HashingTag's docstring), so
    the same RemoteTables with and without their catalog-source tags build
    under different names."""
    catalog, _ = one_profile_catalog
    con_cache = {}
    left, right = (
        catalog.load(name, con_cache=con_cache) for name in ("left", "right")
    )
    tagged = catalog.add(left.join(right, "id"), aliases=("tagged",))
    untagged = catalog.add(
        left.op().parent.to_expr().join(right.op().parent.to_expr(), "id"),
        aliases=("untagged",),
    )
    assert tagged.name != untagged.name


# --- catalog.bind() tests ---


def test_catalog_bind_produces_composed(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = catalog.bind(source_entry, transform_entry)
    meta = ExprMetadata.from_expr(bound)
    assert meta.kind == ExprKind.Composed
    assert len(meta.composed_from) == 2


def test_catalog_bind_source_provenance(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = catalog.bind(source_entry, transform_entry)
    meta = ExprMetadata.from_expr(bound)

    source_entries = tuple(s for s in meta.composed_from if s["kind"] == "source")
    assert len(source_entries) == 1
    assert source_entries[0]["entry_name"] == source_entry.name


def test_catalog_bind_has_source_and_transform_tags(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = catalog.bind(source_entry, transform_entry)
    meta = ExprMetadata.from_expr(bound)

    source_entries = [s for s in meta.composed_from if s["kind"] == "source"]
    transform_entries = [s for s in meta.composed_from if s["kind"] == "unbound_expr"]
    assert len(source_entries) == 1
    assert source_entries[0]["entry_name"] == source_entry.name
    assert len(transform_entries) == 1
    assert transform_entries[0]["entry_name"] == transform_entry.name


def test_catalog_bind_executes(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = catalog.bind(source_entry, transform_entry)
    result = bound.execute()
    assert len(result) == 3
    assert set(result.columns) == {"user_id", "amount"}


def test_catalog_bind_not_unbound_raises(catalog_with_entries):
    catalog, source_entry, _ = catalog_with_entries
    with pytest.raises(ValueError, match="no UnboundTable"):
        catalog.bind(source_entry, source_entry)


def test_catalog_bind_roundtrip_catalog(catalog_with_entries):
    """bind() result can be added to catalog and loaded back with kind info."""
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = catalog.bind(source_entry, transform_entry)
    bound_entry = catalog.add(bound, aliases=("bound-result",))
    assert bound_entry.kind == ExprKind.Composed
    assert len(bound_entry.composed_from) == 2


def test_catalog_bind_variadic(catalog_with_entries):
    """catalog.bind(source, t1, t2) chains transforms."""
    catalog, source_entry, transform_entry = catalog_with_entries

    output_schema = xo.Schema({"user_id": "int64", "amount": "float64"})
    ub2 = ops.UnboundTable(name="ph2", schema=output_schema).to_expr()
    t2_entry = catalog.add(ub2.filter(ub2.amount > 15), aliases=("t2",))

    bound = catalog.bind(source_entry, transform_entry, t2_entry)
    result = bound.execute()
    assert len(result) == 2
    assert set(result["user_id"]) == {2, 3}


# --- Inline chaining tests ---


def test_bind_expr_as_source(catalog_with_entries):
    """bind accepts an expr (from a previous bind) as the source."""
    catalog, source_entry, transform_entry = catalog_with_entries
    step1 = bind(source_entry, transform_entry)

    output_schema = step1.as_table().schema()
    unbound2 = ops.UnboundTable(name="ph2", schema=output_schema).to_expr()
    transform2 = unbound2.filter(unbound2.amount > 15)
    transform2_entry = catalog.add(transform2, aliases=("t2",))

    expr = bind(step1, transform2_entry)
    result = expr.execute()
    assert len(result) == 2
    assert set(result["user_id"]) == {2, 3}


def test_chain_three_steps(catalog_with_entries):
    """Three-step inline chain without intermediate catalog adds."""
    catalog, source_entry, transform_entry = catalog_with_entries

    schema2 = xo.Schema({"user_id": "int64", "amount": "float64"})
    ub2 = ops.UnboundTable(name="ph2", schema=schema2).to_expr()
    t2_entry = catalog.add(ub2.filter(ub2.amount > 15), aliases=("t2",))

    schema3 = xo.Schema({"user_id": "int64", "amount": "float64"})
    ub3 = ops.UnboundTable(name="ph3", schema=schema3).to_expr()
    t3_entry = catalog.add(ub3.select("user_id"), aliases=("t3",))

    # All in one call
    result = bind(source_entry, transform_entry, t2_entry, t3_entry).execute()
    assert list(result.columns) == ["user_id"]
    assert set(result["user_id"]) == {2, 3}


def test_chain_has_source_and_all_transform_tags(catalog_with_entries):
    """Chained bind tags source and every transform step."""
    catalog, source_entry, transform_entry = catalog_with_entries

    schema2 = xo.Schema({"user_id": "int64", "amount": "float64"})
    ub2 = ops.UnboundTable(name="ph2", schema=schema2).to_expr()
    t2_entry = catalog.add(ub2.filter(ub2.amount > 15), aliases=("t2",))

    bound = bind(source_entry, transform_entry, t2_entry)
    meta = ExprMetadata.from_expr(bound)
    source_entries = [s for s in meta.composed_from if s["kind"] == "source"]
    transform_entries = [s for s in meta.composed_from if s["kind"] == "unbound_expr"]
    assert len(source_entries) == 1
    assert len(transform_entries) == 2


# --- Kind YAML roundtrip test ---


def test_kind_survives_yaml_roundtrip(catalog_with_entries):
    """kind field is preserved through build/load (YAML serialization)."""
    catalog, source_entry, transform_entry = catalog_with_entries
    bound = catalog.bind(source_entry, transform_entry)

    bound_entry = catalog.add(bound, aliases=("roundtrip-test",))

    loaded_expr = bound_entry.expr
    meta = ExprMetadata.from_expr(loaded_expr)

    assert meta.kind == ExprKind.Composed
    assert len(meta.composed_from) >= 1


# --- ExprComposer tests ---


def test_composed_expr_single_transform(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    composed = ExprComposer(source=source_entry, transforms=(transform_entry,))
    result = composed.expr.execute()
    assert len(result) == 3
    assert set(result.columns) == {"user_id", "amount"}


def test_composed_expr_has_transform_tag(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    composed = ExprComposer(source=source_entry, transforms=(transform_entry,))
    tags = walk_nodes(HashingTag, composed.expr)
    transform_tags = [t for t in tags if t.metadata.get("tag") == CatalogTag.TRANSFORM]
    assert len(transform_tags) == 1
    assert transform_tags[0].metadata["entry_name"] == transform_entry.name
    assert transform_tags[0].metadata["kind"] == str(transform_entry.kind)


def test_composed_expr_preserves_source_tag(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    composed = ExprComposer(source=source_entry, transforms=(transform_entry,))
    tags = walk_nodes(HashingTag, composed.expr)
    source_tags = [t for t in tags if t.metadata.get("tag") == CatalogTag.SOURCE]
    assert len(source_tags) == 1
    assert source_tags[0].metadata["entry_name"] == source_entry.name


def test_composed_expr_variadic_transforms(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    output_schema = xo.Schema({"user_id": "int64", "amount": "float64"})
    ub2 = ops.UnboundTable(name="ph2", schema=output_schema).to_expr()
    t2_entry = catalog.add(ub2.filter(ub2.amount > 15))

    composed = ExprComposer(source=source_entry, transforms=(transform_entry, t2_entry))
    result = composed.expr.execute()
    assert len(result) == 2
    assert set(result["user_id"]) == {2, 3}


def test_composed_expr_multiple_tags_ordered(catalog_with_entries):
    """Transform tags appear outermost-first: last-applied transform is first."""
    catalog, source_entry, transform_entry = catalog_with_entries
    output_schema = xo.Schema({"user_id": "int64", "amount": "float64"})
    ub2 = ops.UnboundTable(name="ph2", schema=output_schema).to_expr()
    t2_entry = catalog.add(ub2.filter(ub2.amount > 15))

    composed = ExprComposer(source=source_entry, transforms=(transform_entry, t2_entry))
    tags = walk_nodes(HashingTag, composed.expr)
    transform_tags = [t for t in tags if t.metadata.get("tag") == CatalogTag.TRANSFORM]
    assert len(transform_tags) == 2
    # DFS from root finds outermost (last applied) tag first
    assert transform_tags[0].metadata["entry_name"] == t2_entry.name
    assert transform_tags[1].metadata["entry_name"] == transform_entry.name


def test_composed_expr_with_code(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    composed = ExprComposer(
        source=source_entry,
        transforms=(transform_entry,),
        code="source.filter(source.amount > 15)",
    )
    result = composed.expr.execute()
    assert len(result) == 2
    assert set(result["user_id"]) == {2, 3}


def test_composed_expr_code_tag(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    composed = ExprComposer(
        source=source_entry,
        transforms=(transform_entry,),
        code="source.filter(source.amount > 15)",
    )
    tags = walk_nodes(HashingTag, composed.expr)
    code_tags = [t for t in tags if t.metadata.get("tag") == CatalogTag.CODE]
    transform_tags = [t for t in tags if t.metadata.get("tag") == CatalogTag.TRANSFORM]
    assert len(code_tags) == 1
    assert code_tags[0].metadata["code"] == "source.filter(source.amount > 15)"
    assert len(transform_tags) == 1


def test_composed_expr_code_only(catalog_with_entries):
    catalog, source_entry, _ = catalog_with_entries
    composed = ExprComposer(
        source=source_entry,
        code="source.filter(source.amount > 15)",
    )
    result = composed.expr.execute()
    assert len(result) == 2


def test_composed_expr_code_only_has_tag(catalog_with_entries):
    catalog, source_entry, _ = catalog_with_entries
    composed = ExprComposer(
        source=source_entry,
        code="source.filter(source.amount > 15)",
    )
    tags = walk_nodes(HashingTag, composed.expr)
    code_tags = [t for t in tags if t.metadata.get("tag") == CatalogTag.CODE]
    source_tags = [t for t in tags if t.metadata.get("tag") == CatalogTag.SOURCE]
    assert len(code_tags) == 1
    assert len(source_tags) == 1


def test_composed_expr_bare_source(catalog_with_entries):
    _, source_entry, _ = catalog_with_entries
    composed = ExprComposer(source=source_entry)
    result = composed.expr.execute()
    assert len(result) > 0


def test_composed_expr_bad_source_raises():
    with pytest.raises(TypeError, match="must be.*CatalogEntry"):
        ExprComposer(source="not-an-entry", transforms=("also-bad",))


# --- ExprComposer.from_expr tests ---


def test_from_expr_single_transform(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    original = ExprComposer(source=source_entry, transforms=(transform_entry,))
    recovered = ExprComposer.from_expr(original.expr, catalog)

    assert recovered.source.name == source_entry.name
    assert len(recovered.transforms) == 1
    assert recovered.transforms[0].name == transform_entry.name
    assert recovered.code is None
    # alias resolves to the entry's first alias even when not explicitly passed
    assert recovered.alias == "my-source"


def test_from_expr_bare_source(catalog_with_entries):
    catalog, source_entry, _ = catalog_with_entries
    original = ExprComposer(source=source_entry)
    recovered = ExprComposer.from_expr(original.expr, catalog)

    assert recovered.source.name == source_entry.name
    assert recovered.transforms == ()
    assert recovered.code is None


def test_from_expr_with_code(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    code = "source.filter(source.amount > 15)"
    original = ExprComposer(
        source=source_entry, transforms=(transform_entry,), code=code
    )
    recovered = ExprComposer.from_expr(original.expr, catalog)

    assert recovered.source.name == source_entry.name
    assert len(recovered.transforms) == 1
    assert recovered.transforms[0].name == transform_entry.name
    assert recovered.code == code


def test_from_expr_code_only(catalog_with_entries):
    catalog, source_entry, _ = catalog_with_entries
    code = "source.filter(source.amount > 15)"
    original = ExprComposer(source=source_entry, code=code)
    recovered = ExprComposer.from_expr(original.expr, catalog)

    assert recovered.source.name == source_entry.name
    assert recovered.transforms == ()
    assert recovered.code == code


def test_from_expr_with_alias(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    original = ExprComposer(
        source=source_entry, transforms=(transform_entry,), alias="custom-alias"
    )
    recovered = ExprComposer.from_expr(original.expr, catalog)

    assert recovered.alias == "custom-alias"


def test_from_expr_chained_transforms(catalog_with_entries):
    catalog, source_entry, transform_entry = catalog_with_entries
    output_schema = xo.Schema({"user_id": "int64", "amount": "float64"})
    ub2 = ops.UnboundTable(name="ph2", schema=output_schema).to_expr()
    t2_entry = catalog.add(ub2.filter(ub2.amount > 15))

    original = ExprComposer(source=source_entry, transforms=(transform_entry, t2_entry))
    recovered = ExprComposer.from_expr(original.expr, catalog)

    assert recovered.source.name == source_entry.name
    assert len(recovered.transforms) == 2
    assert recovered.transforms[0].name == transform_entry.name
    assert recovered.transforms[1].name == t2_entry.name


def test_from_expr_no_tags_raises(catalog_with_entries):
    catalog, _, _ = catalog_with_entries
    bare = xo.memtable({"x": [1, 2, 3]})
    with pytest.raises(ValueError, match="No catalog-source tag found"):
        ExprComposer.from_expr(bare, catalog)


# --- fuse_catalog_source tests ---


def test_fuse_strips_catalog_wrappers(catalog_with_entries):
    """Fusing a bound expression removes all CatalogTag HashingTag nodes."""
    _, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry)

    tags_before = walk_nodes(HashingTag, bound)
    catalog_tags_before = tuple(
        t for t in tags_before if t.metadata.get("tag") in frozenset(CatalogTag)
    )
    assert len(catalog_tags_before) >= 2  # at least SOURCE + TRANSFORM

    fused = fuse_catalog_source(bound)
    tags_after = walk_nodes(HashingTag, fused)
    catalog_tags_after = tuple(
        t for t in (tags_after or ()) if t.metadata.get("tag") in frozenset(CatalogTag)
    )
    assert len(catalog_tags_after) == 0


def test_fuse_strips_catalog_remote_tables(catalog_with_entries):
    """Fusing removes all RemoteTable wrappers created by bind."""
    _, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry)
    fused = fuse_catalog_source(bound)

    rts = walk_nodes(RemoteTable, fused)
    assert not rts


def test_fuse_preserves_correctness(catalog_with_entries):
    """Fused expression produces the same result as the unfused one."""
    _, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry)
    fused = fuse_catalog_source(bound)

    expected = bound.execute()
    actual = fused.execute()
    assert actual.reset_index(drop=True).equals(expected.reset_index(drop=True))


def test_fuse_chained_transforms(catalog_with_entries):
    """Fusing a multi-transform chain strips all intermediate wrappers."""
    catalog, source_entry, transform_entry = catalog_with_entries
    output_schema = xo.Schema({"user_id": "int64", "amount": "float64"})
    ub2 = ops.UnboundTable(name="ph2", schema=output_schema).to_expr()
    t2_entry = catalog.add(ub2.filter(ub2.amount > 15))

    bound = bind(source_entry, transform_entry, t2_entry)
    fused = fuse_catalog_source(bound)

    tags_after = walk_nodes(HashingTag, fused)
    catalog_tags_after = tuple(
        t for t in (tags_after or ()) if t.metadata.get("tag") in frozenset(CatalogTag)
    )
    assert len(catalog_tags_after) == 0

    expected = bound.execute()
    actual = fused.execute()
    assert actual.reset_index(drop=True).equals(expected.reset_index(drop=True))


def test_fuse_bare_source(catalog_with_entries):
    """Fusing a bare source (no transforms) strips its catalog wrappers."""
    _, source_entry, _ = catalog_with_entries
    source_expr = _make_source_expr(source_entry)

    fused = fuse_catalog_source(source_expr)
    tags_after = walk_nodes(HashingTag, fused)
    catalog_tags_after = tuple(
        t for t in (tags_after or ()) if t.metadata.get("tag") in frozenset(CatalogTag)
    )
    assert len(catalog_tags_after) == 0


def test_fuse_noop_without_catalog_tags():
    """Fusing an expression without CatalogTag markers returns it unchanged."""
    plain = xo.memtable({"x": [1, 2, 3]})
    result = fuse_catalog_source(plain)
    assert result is plain


def test_fuse_idempotent(catalog_with_entries):
    """Fusing an already-fused expression returns it unchanged."""
    _, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry)
    fused = fuse_catalog_source(bound)
    fused_again = fuse_catalog_source(fused)
    assert fused_again is fused


def test_fuse_read_source(catalog, tmpdir):
    """Fusing strips catalog wrappers even when the source contains Read ops."""
    pq_path = Path(tmpdir) / "data.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3], "y": [4, 5, 6]}), pq_path)

    source_expr = deferred_read_parquet(pq_path)
    reads = walk_nodes(Read, source_expr)
    assert reads, "Expected Read ops for a deferred parquet source"

    source_entry = catalog.add(source_expr)
    transform_schema = source_expr.schema()
    ub = ops.UnboundTable(name="ph", schema=transform_schema).to_expr()
    transform_entry = catalog.add(ub.limit(1))
    bound = bind(source_entry, transform_entry)

    result = fuse_catalog_source(bound)
    # Catalog wrappers should be stripped
    tags = walk_nodes(HashingTag, result)
    catalog_tags = tuple(
        t for t in (tags or ()) if t.metadata.get("tag") in frozenset(CatalogTag)
    )
    assert len(catalog_tags) == 0

    # Read nodes should still be present
    assert walk_nodes(Read, result)

    # Results should be correct
    expected = bound.execute()
    actual = result.execute()
    assert actual.reset_index(drop=True).equals(expected.reset_index(drop=True))


def test_fuse_preserves_non_catalog_hashing_tag(catalog_with_entries):
    """Fusing strips CatalogTag wrappers but preserves unrelated HashingTags."""
    _, source_entry, transform_entry = catalog_with_entries
    bound = bind(source_entry, transform_entry)

    # Add a non-catalog HashingTag on top
    tagged = bound.hashing_tag("custom-provenance", author="test")
    fused = fuse_catalog_source(tagged)

    tags = walk_nodes(HashingTag, fused) or ()
    catalog_tags = tuple(
        t for t in tags if t.metadata.get("tag") in frozenset(CatalogTag)
    )
    custom_tags = tuple(t for t in tags if t.metadata.get("tag") == "custom-provenance")
    assert len(catalog_tags) == 0
    assert len(custom_tags) == 1
    assert custom_tags[0].metadata["author"] == "test"


def test_fuse_preserves_non_catalog_remote_table(source_expr):
    """Fusing does not strip user-created RemoteTables (e.g. into_backend)."""
    con = xo.connect()
    remote = source_expr.into_backend(con, name="user_rt")

    # No catalog tags → fuse is a no-op, RemoteTable preserved
    result = fuse_catalog_source(remote)
    assert result is remote

    rts = walk_nodes(RemoteTable, result)
    assert len(rts) == 1


def test_fuse_preserves_non_catalog_remote_table_inside_bind(catalog):
    """User-created RemoteTables inside a source expression survive fusing."""
    con = xo.connect()
    inner = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    remote_source = inner.into_backend(con, name="user_rt")
    source_entry = catalog.add(remote_source, aliases=("remote-src",))

    schema = remote_source.schema()
    ub = ops.UnboundTable(name="ph", schema=schema).to_expr()
    transform_entry = catalog.add(ub.filter(ub.amount > 0).select("user_id", "amount"))

    bound = bind(source_entry, transform_entry)
    fused = fuse_catalog_source(bound)

    # Catalog wrappers stripped
    tags = walk_nodes(HashingTag, fused) or ()
    catalog_tags = tuple(
        t for t in tags if t.metadata.get("tag") in frozenset(CatalogTag)
    )
    assert len(catalog_tags) == 0

    # The user-created RemoteTable is still present
    rts = walk_nodes(RemoteTable, fused)
    assert len(rts) == 1

    # Still produces correct results
    expected = bound.execute()
    actual = fused.execute()
    assert actual.reset_index(drop=True).equals(expected.reset_index(drop=True))


def test_fuse_pinned_entry_with_relocated_read(
    catalog: Catalog, tmp_path: Path
) -> None:
    """Fusing an entry with a relocated (bundled) read is correct, not empty.

    ``xorq catalog pin --relocate-reads`` (the default) / ``catalog.add(...,
    relocate_reads=True)`` bundles the frozen cache into the build under
    ``reads/<hash>`` as a relocated ``Read``. ``_resolve_source`` loads each
    entry via ``load_expr``, which rewrites that bundled read to an absolute
    ``hash_path`` under the entry's extract dir *before* fuse strips the catalog
    wrappers, and the extract dir is kept alive for the fused expr's lifetime. So
    a fused, relocated entry executes to the same non-empty result as the eager
    expr (#2133).
    """
    pq_path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3], "y": [4, 5, 6]}), pq_path)

    con = xo.connect()
    cache = ParquetCache.from_kwargs(source=con, base_path=tmp_path / "cache")
    t = deferred_read_parquet(pq_path, con, table_name="t")
    cached = t.filter(t.x > 1).cache(cache=cache)
    cached.execute()  # materialize the cache so it can be pinned

    pinned = cached.ls.pin()
    source_entry = catalog.add(pinned, relocate_reads=True)

    # the pinned cache is a relocated Read bundled into the entry's build
    src_expr = _make_source_expr(source_entry)
    assert walk_nodes((CacheTag,), src_expr)
    relocated = [
        r for r in walk_nodes(Read, src_expr) if "read_path" in dict(r.read_kwargs)
    ]
    assert relocated, "pinned cache read should be bundled (relocated)"

    schema = pinned.schema()
    ub = ops.UnboundTable(name="ph", schema=schema).to_expr()
    transform_entry = catalog.add(ub.limit(10))
    bound = bind(source_entry, transform_entry)

    result = fuse_catalog_source(bound)
    # fuse must strip catalog wrappers ...
    catalog_tags = [
        t
        for t in (walk_nodes(HashingTag, result) or ())
        if t.metadata.get("tag") in frozenset(CatalogTag)
    ]
    assert not catalog_tags
    # ... and the fused result must equal the eager result and be non-empty.
    gc.collect()  # drop the transient loaded-expr wrappers; extract dir must survive
    expected = pinned.execute()
    actual = result.execute()
    assert actual.reset_index(drop=True).equals(expected.reset_index(drop=True))
    assert len(actual) == 2


def test_fuse_lean_pinned_entry_is_correct(catalog: Catalog, tmp_path: Path) -> None:
    """A lean (``--no-relocate-reads``) pinned entry fuses to the correct result.

    With ``relocate_reads=False`` the frozen cache stays external and relocates
    via ``base_path`` at load time, which the fuse path resolves correctly. This
    guards the lean path against regression now that the catalog default is
    ``relocate_reads=True`` (see ``test_fuse_pinned_entry_with_relocated_read``).
    """
    pq_path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3], "y": [4, 5, 6]}), pq_path)

    con = xo.connect()
    cache = ParquetCache.from_kwargs(source=con, base_path=tmp_path / "cache")
    t = deferred_read_parquet(pq_path, con, table_name="t")
    cached = t.filter(t.x > 1).cache(cache=cache)
    cached.execute()

    pinned = cached.ls.pin()
    source_entry = catalog.add(pinned, relocate_reads=False)  # explicit lean

    src_expr = _make_source_expr(source_entry)
    assert walk_nodes((CacheTag,), src_expr)
    assert not [
        r for r in walk_nodes(Read, src_expr) if "read_path" in dict(r.read_kwargs)
    ], "lean entry must not bundle reads"

    schema = pinned.schema()
    ub = ops.UnboundTable(name="ph", schema=schema).to_expr()
    transform_entry = catalog.add(ub.limit(10))
    bound = bind(source_entry, transform_entry)

    result = fuse_catalog_source(bound)
    expected = pinned.execute()
    actual = result.execute()
    assert actual.reset_index(drop=True).equals(expected.reset_index(drop=True))
    assert len(actual) == 2


def test_fuse_multi_origin_relocated_reads_are_correct(
    catalog: Catalog, tmp_path: Path
) -> None:
    """Fuse composes two entries that each bundle a *different* relocated read.

    Fuse is provenance-lossy and multi-origin: one fused expr can carry bundled
    reads from several builds' extract dirs at once. Each source entry loads
    independently, so its bundled reads resolve against *its own* extract dir,
    and both dirs stay alive for the fused expr. The singular-"the"-extract-dir
    framing would miss this case (#2133).
    """
    pq_a = tmp_path / "a.parquet"
    pq_b = tmp_path / "b.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3], "y": [4, 5, 6]}), pq_a)
    pq.write_table(pa.table({"x": [10, 20, 30], "y": [40, 50, 60]}), pq_b)

    def make_pinned_entry(pq_path, tag):
        con = xo.connect()
        cache = ParquetCache.from_kwargs(
            source=con, base_path=tmp_path / f"cache-{tag}"
        )
        t = deferred_read_parquet(pq_path, con, table_name=f"t_{tag}")
        cached = t.filter(t.x > 1).cache(cache=cache)
        cached.execute()
        pinned = cached.ls.pin()
        entry = catalog.add(pinned, relocate_reads=True)
        return pinned, entry

    pinned_a, source_a = make_pinned_entry(pq_a, "a")
    pinned_b, source_b = make_pinned_entry(pq_b, "b")

    # A single transform entry, reused for both sources (identical unbound
    # transforms share a content hash, so add it once).
    schema = pinned_a.schema()
    ub = ops.UnboundTable(name="ph", schema=schema).to_expr()
    transform_entry = catalog.add(ub.select("x", "y"))
    bound_a = bind(source_a, transform_entry)
    bound_b = bind(source_b, transform_entry)

    fused_a = fuse_catalog_source(bound_a)
    fused_b = fuse_catalog_source(bound_b)

    # Combine both fused, relocated sources into one expression.
    combined = fused_a.union(fused_b.into_backend(fused_a._find_backend()))

    gc.collect()  # both origins' extract dirs must survive the fused expr
    actual = combined.execute()
    # A: x in [1,2,3] filtered x>1 -> {2,3}; B: x in [10,20,30] filtered -> all.
    assert len(actual) == 5
    assert set(actual["x"]) == {2, 3, 10, 20, 30}


SQLITE_SPELLINGS = {
    "positional": lambda path: xo.sqlite.connect(str(path)),
    "keyword": lambda path: xo.sqlite.connect(database=str(path)),
    "relative": lambda path: xo.sqlite.connect(path.name),
}


@pytest.mark.parametrize(
    ("files", "spelling", "fused"),
    (
        (("one", "one"), "positional", True),
        (("one", "one"), "keyword", True),
        (("one", "one"), "relative", True),
        (("a", "b"), "positional", False),
    ),
    ids=(
        "one-database",
        "one-database-keyword",
        "one-database-relative",
        "two-databases",
    ),
)
def test_fuse_strips_remote_tables_only_within_one_database(
    catalog: Catalog,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: tuple[str, str],
    spelling: str,
    fused: bool,
) -> None:
    """Sources on separate connections to one database fuse into one query,
    however the second connection spells the file; sources in two databases keep
    their RemoteTables. Either way the rows are right."""
    monkeypatch.chdir(tmp_path)
    for file, table_name, v in zip(files, ("l", "r"), (100, -1)):
        xo.sqlite.connect(str(tmp_path / f"{file}.sqlite")).create_table(
            table_name, pd.DataFrame({"id": [1], "v": [v]})
        )
    connects = (SQLITE_SPELLINGS["positional"], SQLITE_SPELLINGS[spelling])
    sources = tuple(
        catalog.add(connect(tmp_path / f"{file}.sqlite").table(table_name))
        for connect, file, table_name in zip(connects, files, ("l", "r"))
    )
    local = xo.connect()
    left, right = (catalog.load(source.name, con=local) for source in sources)
    joined = left.join(right.rename(w="v"), "id")

    result = fuse_catalog_source(joined)

    assert (not walk_nodes(RemoteTable, result)) == fused
    assert result.to_pyarrow().to_pylist() == [{"id": 1, "v": 100, "w": -1}]


@pytest.mark.parametrize("spelling", tuple(SQLITE_SPELLINGS))
def test_fuse_joins_a_source_with_a_live_connection_to_its_database(
    catalog: Catalog,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spelling: str,
) -> None:
    """A catalog source joined with the user's own connection to the same file
    fuses into one query and runs, even when the two connections spell the
    file differently."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "one.sqlite"
    seed = xo.sqlite.connect(str(path))
    seed.create_table("l", pd.DataFrame({"id": [1], "v": [100]}))
    seed.create_table("r", pd.DataFrame({"id": [1], "w": [-1]}))
    source = catalog.add(xo.sqlite.connect(str(path)).table("l"))
    live = SQLITE_SPELLINGS[spelling](path)
    joined = catalog.load(source.name).join(live.table("r"), "id")

    result = fuse_catalog_source(joined)

    assert not walk_nodes(RemoteTable, result)
    assert result.to_pyarrow().to_pylist() == [{"id": 1, "v": 100, "w": -1}]


def test_fused_entry_survives_gc_of_loaded_wrapper(catalog: Catalog) -> None:
    """GH #1998: a fused entry still returns its rows once the loaded Expr wrapper is collected (the catalog run --limit path)."""
    con = xo.connect()
    expr = con.create_table("scalar", pa.table({"total": [11910941]})).select("total")
    catalog.add(expr, aliases=("src",))
    loaded = _make_source_expr(catalog.get_catalog_entry("src", maybe_alias=True))
    fused = loaded.ls.fused
    del loaded
    gc.collect()
    assert fused.limit(5).execute()["total"].tolist() == [11910941]


def _write_keyed_parquets(tmp_path, names):
    for name in names:
        pd.DataFrame({"k": [1, 2, 3], name: [1.0, 2.0, 3.0]}).to_parquet(
            tmp_path / f"{name}.parquet"
        )


def test_reads_of_one_file_on_two_connections_survive_a_save(catalog, tmp_path):
    # each entry reads the shared panel file and its own file on its own
    # connection; the two panel reads must stay on their own connections, or
    # the saved composition runs one of them away from what it joins
    _write_keyed_parquets(tmp_path, ("a", "b", "panel"))

    def entry(name):
        con = xo.connect()

        def read(table):
            return deferred_read_parquet(
                tmp_path / f"{table}.parquet", con=con, table_name=table
            )

        return read("panel").join(read(name), "k").select("k", name)

    for name in "ab":
        catalog.add(entry(name), aliases=(name,), relocate_reads=False)
    con = xo.connect()
    both = fuse_catalog_source(
        catalog.load("a", con=con)
        .join(catalog.load("b", con=con), "k")
        .select("k", "a", "b")
    )
    expected = both.execute().sort_values("k", ignore_index=True)

    catalog.add(both, aliases=("both",), relocate_reads=False)
    loaded = fuse_catalog_source(catalog.load("both"))

    assert len(walk_nodes(Read, loaded)) == 4
    pd.testing.assert_frame_equal(
        loaded.execute().sort_values("k", ignore_index=True), expected
    )
