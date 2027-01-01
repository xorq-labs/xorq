"""A fused run collapses a same-cache stack only where the unfused one does.

A source ending in a cache, composed into a transform starting with the same
cache, is no stack unfused: the composition boundary sits between the two.
Fusing removes the boundary, so the fused form must still write both caches,
while a stack within one side stays one parquet, computed fused.

The boundary is built as a catalog composition builds it (``RemoteTable`` over
the source tag over a ``RemoteTable``), in process with one cache object on
both sides. Entries loaded from a catalog carry unequal caches (each holds its
own storage source), so a catalog run has not been seen to reach this.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

import xorq.api as xo
from xorq.caching import ParquetSnapshotCache
from xorq.catalog.enums import CatalogTag
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.common.utils.provenance_utils import read_parquet_provenance
from xorq.expr.relations import RemoteTable, pin_cache
from xorq.ibis_yaml.compiler import YamlExpressionTranslator, build_expr, load_expr
from xorq.vendor.ibis.backends import BaseBackend
from xorq.vendor.ibis.expr.types.core import Expr


def _boundary(expr: Expr, con: BaseBackend) -> Expr:
    """*expr* wrapped as a catalog composition wraps a source entry."""
    return expr.into_backend(con).hashing_tag(CatalogTag.SOURCE).into_backend(con)


def _orders(tmp_path: Path, con: BaseBackend) -> Expr:
    path = tmp_path / "orders.parquet"
    pd.DataFrame({"shop": ["a", "b", "c"], "amount": [1.0, 20.0, 30.0]}).to_parquet(
        path
    )
    return deferred_read_parquet(path, con, table_name="orders")


def _cache_on_both_sides_direct(
    t: Expr, cache: ParquetSnapshotCache, con: BaseBackend
) -> Expr:
    c = _boundary(t.filter(t.amount > 2).cache(cache), con).cache(cache)
    return c.mutate(z=c.amount + 1)


def _cache_on_both_sides_mutate_between(
    t: Expr, cache: ParquetSnapshotCache, con: BaseBackend
) -> Expr:
    u = _boundary(t.filter(t.amount > 2).cache(cache), con)
    c = u.mutate(y=u.amount * 2).cache(cache)
    return c.mutate(z=c.amount + 1)


def _stack_above_the_boundary(
    t: Expr, cache: ParquetSnapshotCache, con: BaseBackend
) -> Expr:
    u = _boundary(t.filter(t.amount > 2), con)
    c = u.mutate(y=u.amount * 2).cache(cache).cache(cache)
    return c.mutate(z=c.amount + 1)


SHAPES = {
    "cache-on-both-sides-direct": _cache_on_both_sides_direct,
    "cache-on-both-sides-mutate-between": _cache_on_both_sides_mutate_between,
    "stack-above-the-boundary": _stack_above_the_boundary,
}

Shape = Callable[[Expr, ParquetSnapshotCache, BaseBackend], Expr]


def _build(tmp_path: Path, base_path: Path, shape: Shape) -> Expr:
    con = xo.connect()
    cache = ParquetSnapshotCache.from_kwargs(source=con, base_path=base_path)
    return shape(_orders(tmp_path, con), cache, con)


def _parquets(base_path: Path) -> list[str]:
    return sorted(p.name for p in base_path.rglob("*.parquet"))


@pytest.mark.parametrize(
    "shape", [pytest.param(shape, id=name) for name, shape in SHAPES.items()]
)
def test_a_fused_run_writes_the_caches_an_unfused_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: Shape
) -> None:
    _build(tmp_path, tmp_path / "unfused", shape).execute()
    fused_base = tmp_path / "fused"
    expr = _build(tmp_path, fused_base, shape)
    fused = expr.ls.fused
    assert fused.op() is not expr.op()
    computed = []
    set_default = ParquetSnapshotCache.set_default

    def spy(self, key_expr, default, *args, **kwargs):
        computed.append(default.to_expr())
        return set_default(self, key_expr, default, *args, **kwargs)

    monkeypatch.setattr("xorq.caching.Cache.set_default", spy)
    fused.execute()

    assert _parquets(fused_base) == _parquets(tmp_path / "unfused")
    assert computed and not any(e.op().find(RemoteTable) for e in computed)


def test_the_unfused_expression_pins_after_a_fused_run(tmp_path: Path) -> None:
    # pinned with an operation between the boundary and the cache: a cache
    # placed directly on the boundary's RemoteTable is keyed one way by pin
    # and another by the cache pass, fused or not
    shape = _cache_on_both_sides_mutate_between
    expr = _build(tmp_path, tmp_path / "cache", shape)
    expr.ls.fused.execute()

    assert not pin_cache(expr).ls.has_cached


def test_a_fused_expression_fused_again_keeps_its_keys(tmp_path: Path) -> None:
    con = xo.connect()
    cache = ParquetSnapshotCache.from_kwargs(source=con, base_path=tmp_path / "c")
    fused = _cache_on_both_sides_direct(_orders(tmp_path, con), cache, con).ls.fused
    keys = [node.to_expr().ls.get_key() for node in fused.ls.cached_nodes]
    composed = _boundary(fused, con)
    again = composed.mutate(q=composed.z + 1).ls.fused

    assert [node.to_expr().ls.get_key() for node in again.ls.cached_nodes] == keys


def test_a_cache_placed_on_a_fused_expression_keys_as_on_the_unfused_one(
    tmp_path: Path,
) -> None:
    # the boundary lies under a cache, so the fused expression keeps the
    # unfused form a new cache above it keys on
    expr = _build(tmp_path, tmp_path / "c", _cache_on_both_sides_mutate_between)
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "c")

    def keyed(e: Expr) -> str:
        return e.mutate(w=e.z + 1).cache(cache).ls.get_key()

    assert keyed(expr.ls.fused) == keyed(expr)


def test_a_fused_expression_keeps_its_keys_through_yaml(tmp_path: Path) -> None:
    fused = _build(
        tmp_path, tmp_path / "c", _cache_on_both_sides_mutate_between
    ).ls.fused
    profiles = {
        con._profile.hash_name: con
        for con in {node.source for node in fused.ls.cached_nodes}
    }
    loaded = YamlExpressionTranslator.from_yaml(
        YamlExpressionTranslator.to_yaml(fused, profiles), profiles
    )

    def keys(e: Expr) -> list[str]:
        return [node.to_expr().ls.get_key() for node in e.ls.cached_nodes]

    assert keys(loaded) == keys(fused)


def test_a_fused_and_an_unfused_run_write_one_footer(tmp_path: Path) -> None:
    # run-cached's shape: a cache on the whole expression, then fused
    def footer(base: Path, fuse: bool) -> tuple[str, dict]:
        con = xo.connect()
        u = _boundary(_orders(tmp_path, con).filter(lambda t: t.amount > 2), con)
        expr = u.mutate(y=u.amount * 2).cache(
            ParquetSnapshotCache.from_kwargs(source=con, base_path=base)
        )
        (expr.ls.fused if fuse else expr).execute()
        (path,) = base.rglob("*.parquet")
        return path.name, read_parquet_provenance(path)

    assert footer(tmp_path / "fused", True) == footer(tmp_path / "unfused", False)


def test_fused_expressions_keyed_apart_build_apart(tmp_path: Path) -> None:
    # fused, both compute the filter above the read; unfused, one filters
    # inside the boundary and one above it, so their caches key apart
    con = xo.connect()
    t = _orders(tmp_path, con)
    cache = ParquetSnapshotCache.from_kwargs(source=con, base_path=tmp_path / "c")
    inside = _boundary(t.filter(t.amount > 2), con)
    above = _boundary(t, con)
    above = above.filter(above.amount > 2)
    exprs = [u.mutate(y=u.amount * 2).cache(cache).ls.fused for u in (inside, above)]
    keys = [e.ls.get_key() for e in exprs]
    assert keys[0] != keys[1]

    paths = [build_expr(e, builds_dir=tmp_path / "builds") for e in exprs]

    # neither build overwrote the other (a build over a raw deferred read
    # keys apart from its source expression, fused or not)
    loaded = [load_expr(path).ls.get_key() for path in paths]
    assert paths[0] != paths[1] and loaded[0] != loaded[1]
