"""A fused run collapses a same-cache stack only where the unfused one does.

A source ending in a cache, composed into a transform starting with the same
cache, is no stack unfused: the composition boundary sits between the two.
Fusing removes the boundary, so the fused form must still write both caches.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import xorq.api as xo
from xorq.caching import ParquetSnapshotCache
from xorq.catalog.enums import CatalogTag
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.expr.relations import pin_cache
from xorq.vendor.ibis.expr.types.core import Expr


def _cache_on_both_sides(tmp_path: Path, base_path: Path, *, direct: bool) -> Expr:
    path = tmp_path / "orders.parquet"
    pd.DataFrame({"shop": ["a", "b", "c"], "amount": [1.0, 20.0, 30.0]}).to_parquet(
        path
    )
    con = xo.connect()
    t = deferred_read_parquet(path, con, table_name="orders")
    cache = ParquetSnapshotCache.from_kwargs(source=con, base_path=base_path)
    # the boundary a catalog composition puts between two entries
    u = t.filter(t.amount > 2).cache(cache).into_backend(con)
    u = u.hashing_tag(CatalogTag.SOURCE)
    c = (u if direct else u.mutate(y=u.amount * 2)).cache(cache)
    return c.mutate(z=c.amount + 1)


def _parquets(base_path: Path) -> list[str]:
    return sorted(p.name for p in base_path.rglob("*.parquet"))


@pytest.mark.parametrize(
    "direct",
    [pytest.param(True, id="direct"), pytest.param(False, id="mutate-between")],
)
def test_a_fused_run_writes_both_caches_of_a_stack_across_the_boundary(
    tmp_path: Path, direct: bool
) -> None:
    unfused = _cache_on_both_sides(tmp_path, tmp_path / "unfused", direct=direct)
    unfused.execute()
    fused_base = tmp_path / "fused"
    expr = _cache_on_both_sides(tmp_path, fused_base, direct=direct)
    fused = expr.ls.fused
    assert fused.op() is not expr.op()

    fused.execute()

    assert _parquets(fused_base) == _parquets(tmp_path / "unfused")
    assert not pin_cache(expr).ls.has_cached
