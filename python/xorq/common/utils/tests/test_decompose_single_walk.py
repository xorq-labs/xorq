"""``_decompose_expr`` walks each subtree once, and no hash moves for it.

``_decompose_expr`` used to call ``walk_nodes`` once per node type it collects
(eight full traversals). It runs again at every opaque level a hash descends
(each ``RemoteTable`` re-decomposes its whole subtree through
``_parent_token``), so on a deeply nested ``into_backend`` entry those walks
dominated a warm run-cached hit. It now partitions one ``visit_order`` walk.

The visit order does not depend on the types asked for, so every partition is
the tuple a separate walk returned. These tests hold that three ways:

* per type, ``walk_nodes`` against main's loop, restated here verbatim;
* per decomposition, every ``_decompose_expr`` a hash runs against a
  decomposition built from main's separate walks;
* end to end, a few path-free provenance hashes and cache keys under
  ``SnapshotStrategy`` and ``ModificationTimeStrategy`` captured at 344653c2.

The oracle comparisons are the guard; the absolute values are a backstop and
may be regenerated when the hashing rules legitimately change.
"""

from __future__ import annotations

import collections
import os
import sys
from collections import OrderedDict
from collections.abc import Callable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import xorq.api as xo
import xorq.common.utils.dasher._opaque as _opaque
import xorq.common.utils.graph_utils as graph_utils
import xorq.expr.datatypes as dt
import xorq.expr.operations as xops
from xorq.caching import ParquetCache, ParquetSnapshotCache
from xorq.common.utils.provenance_utils import get_expr_hash
from xorq.expr.relations import (
    CachedNode,
    CacheTag,
    HashingTag,
    Read,
    TeeNode,
    pin_cache,
)
from xorq.vendor.ibis.expr.operations.core import Node
from xorq.vendor.ibis.expr.operations.relations import DatabaseTable, InMemoryTable
from xorq.vendor.ibis.expr.operations.udf import AggUDF, ScalarUDF
from xorq.writes import ParquetWriteThrough


DECOMPOSED_TYPES = (
    xops.NamedScalarParameter,
    Read,
    DatabaseTable,
    (AggUDF, ScalarUDF),
    InMemoryTable,
    HashingTag,
    TeeNode,
    CacheTag,
)


def _main_walk_nodes(node_types, expr, *, gen_children=graph_utils.gen_children_of):
    """``walk_nodes`` as main wrote it (tuple concatenation), the oracle."""
    visited = set()
    to_visit = [graph_utils.to_node(expr)]
    result = ()
    while to_visit:
        node = to_visit.pop()
        if node in visited:
            continue
        visited.add(node)
        if isinstance(node, node_types):
            result += (node,)
        to_visit += (
            child
            for child in OrderedDict.fromkeys(gen_children(node))
            if child not in visited
        )
    return result


def _main_exclusively_pinned_leaves(expr: Node, leaf_types: tuple) -> frozenset:
    """``exclusively_pinned_leaves`` restated over main's walk, so the oracle's
    pinned-leaf pruning shares no walk with the code under test."""
    under_pin = {
        n
        for ct in _main_walk_nodes((CacheTag,), expr)
        for n in _main_walk_nodes(leaf_types, ct)
    }
    if not under_pin:
        return frozenset()
    live = set(
        _main_walk_nodes(
            leaf_types, expr, gen_children=graph_utils._gen_children_skip_pins
        )
    )
    return frozenset(under_pin - live)


def _main_decomposition(op):
    """The node collections main's ``_decompose_expr`` built, one walk per type."""
    reads = _main_walk_nodes(Read, op)
    dts = tuple(
        n
        for n in _main_walk_nodes(DatabaseTable, op)
        if not isinstance(n, (CachedNode, Read))
    )
    udfs = _main_walk_nodes((AggUDF, ScalarUDF), op)
    mems = _main_walk_nodes(InMemoryTable, op)
    hashing_tags = _main_walk_nodes(HashingTag, op)
    tee_nodes = _main_walk_nodes(TeeNode, op)
    cache_tags = _main_walk_nodes(CacheTag, op)
    if cache_tags:
        pinned = _main_exclusively_pinned_leaves(
            op,
            (
                Read,
                DatabaseTable,
                InMemoryTable,
                AggUDF,
                ScalarUDF,
                HashingTag,
                TeeNode,
            ),
        )
        reads, dts, udfs, mems, hashing_tags, tee_nodes = (
            tuple(n for n in coll if n not in pinned)
            for coll in (reads, dts, udfs, mems, hashing_tags, tee_nodes)
        )
    params = _main_walk_nodes(xops.NamedScalarParameter, op)
    return (
        reads,
        dts,
        udfs,
        mems,
        tuple(
            _opaque._stable_opaque_name("param", p.label, str(p.dtype), str(p.default))
            for p in params
        ),
        hashing_tags,
        tee_nodes,
        cache_tags,
    )


def _write(path, offset=0):
    pq.write_table(
        pa.table({"k": list(range(10)), "v": [i + offset for i in range(10)]}), path
    )
    return path


def _nest(a, b, con):
    a2, b2 = a.into_backend(con), b.into_backend(con)
    joined = a2.join(b2, "k")
    return joined.select(
        "k", *(c for c in joined.columns if c != "k" and not c.endswith("_right"))
    )


def _datafusion_tables(n):
    """In-memory datafusion tables: name-only snapshot identity, no paths."""
    cons = tuple(xo.connect() for _ in range(3))
    tables = tuple(
        cons[i % 3].create_table(
            f"t{i}",
            pa.table({"k": list(range(10)), f"v{i}": [i * j for j in range(10)]}),
        )
        for i in range(n)
    )
    return cons, tables


@xo.udf.make_pandas_udf(
    schema=xo.schema({"k": "int64", "v0": "int64"}),
    return_type=dt.int64,
    name="k_plus_v",
)
def _k_plus_v(df):
    return df["k"] + df["v0"]


@xo.udf.agg.pandas_df(
    schema=xo.schema({"v1": "int64"}),
    return_type=dt.int64,
    name="v1_sum",
)
def _v1_sum(df: pd.DataFrame) -> int:
    return df["v1"].sum()


def _corpus(tmp_path):
    """Varied exprs: reads, memtables, into_backend nesting, tees, caches, pins,
    params, hashing tags, UDFs."""
    cons, ts = _datafusion_tables(6)
    reads = tuple(
        xo.deferred_read_parquet(
            _write(tmp_path / f"r{i}.parquet", i), cons[i % 3], table_name=f"r{i}"
        )
        for i in range(3)
    )
    mem = xo.memtable({"k": [1, 2, 3], "m": [4.0, 5.0, 6.0]})
    snap = ParquetSnapshotCache.from_kwargs(source=cons[0], relative_path=tmp_path)
    lvl1 = _nest(ts[0], ts[1], cons[2])
    lvl2 = _nest(lvl1, _nest(ts[2], reads[0], cons[1]), cons[0])
    lvl3 = _nest(lvl2, _nest(ts[3], reads[1], cons[2]), cons[1])
    thresh = xo.param("thresh", "int64", default=3)
    read_cached = reads[2].filter(reads[2].k > 2).cache(cache=snap)
    return {
        "read": reads[2].filter(reads[2].k > 2),
        "read_cached_root": read_cached,
        "pinned": pin_cache(
            read_cached.join(ts[5].into_backend(cons[2]), "k"),
            ensure_materialized=True,
        ),
        # the pinned read's upstream also feeds a live branch, so it stays live
        "pinned_shared": reads[2].join(
            pin_cache(read_cached, ensure_materialized=True), "k"
        )[["k"]],
        "udf": ts[0].mutate(w=_k_plus_v.on_expr(ts[0])).into_backend(cons[1]),
        "agg_udf": ts[1]
        .group_by("k")
        .agg(s=_v1_sum.on_expr(ts[1]))
        .into_backend(cons[2]),
        "memtable_join": ts[4].join(mem.into_backend(cons[1]), "k"),
        "nest3": lvl3.aggregate(n=lvl3.k.count()),
        "cached_root": lvl2.aggregate(n=lvl2.k.count()).cache(cache=snap),
        "inner_cached": lvl1.cache(cache=snap).join(ts[5].into_backend(cons[0]), "k"),
        "tee": ts[2]
        .tee(ParquetWriteThrough(path=tmp_path / "tee.parquet"))
        .into_backend(cons[1])
        .cache(cache=snap),
        "param": ts[0].filter(ts[0].k > thresh),
        "hashing_tag": ts[1].hashing_tag(tag="x").into_backend(cons[2]),
    }, snap


@pytest.fixture
def corpus(tmp_path):
    return _corpus(tmp_path)


@pytest.mark.parametrize(
    "gen_children",
    (
        pytest.param(graph_utils.gen_children_of, id="default"),
        pytest.param(graph_utils._gen_children_skip_pins, id="skip_pins"),
    ),
)
def test_walk_nodes_matches_main_per_type(
    corpus: tuple, gen_children: Callable
) -> None:
    exprs, _ = corpus
    types = (*DECOMPOSED_TYPES, CachedNode, object)
    mismatches = tuple(
        (name, typ)
        for name, expr in exprs.items()
        for typ in types
        if graph_utils.walk_nodes(typ, expr, gen_children=gen_children)
        != _main_walk_nodes(typ, expr, gen_children=gen_children)
    )
    assert mismatches == ()


def _record_decompositions(monkeypatch):
    """Record (op, node collections) for every ``_decompose_expr`` a hash runs."""
    seen = []
    original = _opaque._decompose_expr

    def recording(expr, op):
        out = original(expr, op)
        seen.append((op, out[1:]))
        return out

    monkeypatch.setattr(_opaque, "_decompose_expr", recording)
    return seen


def _count_decompose_walks(monkeypatch):
    """Count ``_decompose_expr`` calls and the walks each one makes itself.

    A ``visit_order`` call is charged to the innermost ``_decompose_expr`` on
    the stack, directly or through a helper such as ``walk_nodes``, unless a
    frame in between hands the work to someone else: ``_parent_token`` (a
    nested hash, whose decompositions count themselves) or
    ``exclusively_pinned_leaves`` (pinned-leaf pruning, its own walk). Walks
    outside any decomposition (sources, cache detection) never count, so the
    bound does not drift as callers elsewhere are added.
    """
    counts = collections.Counter()
    original_visit, original_decompose = (
        graph_utils.visit_order,
        _opaque._decompose_expr,
    )
    owner = original_decompose.__code__
    handed_off = frozenset(
        (
            _opaque._parent_token.__code__,
            graph_utils.exclusively_pinned_leaves.__code__,
        )
    )

    def charged_to_decompose():
        frame = sys._getframe(2)
        while frame is not None:
            match frame.f_code:
                case code if code is owner:
                    return True
                case code if code in handed_off:
                    return False
                case _:
                    frame = frame.f_back
        return False

    def counting_visit(*args, **kwargs):
        counts["decompose_walks"] += charged_to_decompose()
        return original_visit(*args, **kwargs)

    def counting_decompose(expr, op):
        counts["decompose"] += 1
        return original_decompose(expr, op)

    monkeypatch.setattr(graph_utils, "visit_order", counting_visit)
    monkeypatch.setattr(_opaque, "_decompose_expr", counting_decompose)
    return counts


@pytest.mark.parametrize(
    "strategy_hash",
    ("provenance", "snapshot_key", "mtime_key"),
)
def test_every_decomposition_matches_main(corpus, tmp_path, monkeypatch, strategy_hash):
    exprs, snap = corpus
    mtime = ParquetCache.from_kwargs(source=snap.storage.source, relative_path=tmp_path)
    hashes = {
        "provenance": get_expr_hash,
        "snapshot_key": snap.calc_key,
        "mtime_key": mtime.calc_key,
    }
    seen = _record_decompositions(monkeypatch)
    for expr in exprs.values():
        hashes[strategy_hash](expr)
    monkeypatch.undo()
    # nested opaque levels each decompose: the corpus must reach them
    assert len(seen) > len(exprs)
    # and every partition, the pinned-leaf pruning included, must be exercised
    reached = {
        label: any(collections_[i] for _, collections_ in seen)
        for i, label in enumerate(
            ("reads", "dts", "udfs", "mems", "params", "hashing_tags", "tees", "pins")
        )
    }
    assert all(reached.values()), reached
    # a partition over several types is reached through each of them
    udf_types = {
        typ
        for _, collections_ in seen
        for node in collections_[2]
        for typ in (AggUDF, ScalarUDF)
        if isinstance(node, typ)
    }
    assert udf_types == {AggUDF, ScalarUDF}, udf_types
    assert any(graph_utils.walk_nodes(CachedNode, op) for op, _ in seen)
    mismatches = tuple(
        op for op, collections_ in seen if collections_ != _main_decomposition(op)
    )
    assert mismatches == ()


@pytest.mark.parametrize("name", ("nest3", "pinned"))
def test_one_walk_per_decomposition(corpus, monkeypatch, name):
    exprs, snap = corpus
    counts = _count_decompose_walks(monkeypatch)
    snap.calc_key(exprs[name])
    monkeypatch.undo()
    assert counts["decompose"] > 1
    # one walk per decomposition, nested ones included (main: eight each)
    assert counts["decompose_walks"] == counts["decompose"]


def test_warm_hit_walk_count(tmp_path, monkeypatch):
    cons, ts = _datafusion_tables(8)
    level = ts
    for depth in range(3):
        level = tuple(
            _nest(level[j], level[j + 1], cons[(j + depth) % 3])
            for j in range(0, len(level), 2)
        )
    (root,) = level
    snap = ParquetSnapshotCache.from_kwargs(source=cons[0], relative_path=tmp_path)
    expr = root.aggregate(n=root.k.count()).cache(cache=snap)
    expr.execute()  # cold: materialize
    counts = _count_decompose_walks(monkeypatch)
    expr.execute()  # warm: provenance hash + cache key, then a cache read
    monkeypatch.undo()
    assert counts["decompose"] >= 14  # 14 RemoteTables, hashed by two walks
    assert counts["decompose_walks"] == counts["decompose"]  # main: eight each


# Captured at 344653c2 (before the single-walk change), stable across
# processes. They backstop the oracle tests above, which are the real guard;
# regenerate them when the hashing rules change on purpose. The provenance
# values were regenerated when the mssql dasher rule was registered: a new
# rule pair moves the rule-set fingerprint folded into them (#2200). The
# cache keys still date from 344653c2.
GOLDENS = {
    "nest3": {
        "provenance": "0d93b3976289",
        "snapshot_key": "xorq_cache-snapshot-dac88638d88225fa67cbd2003363dabe",
        "mtime_key": "xorq_cache-4aaddf294186d1f8080bf12bc5244f23",
    },
    "tee": {
        "provenance": "c84e23d2c50e",
        "snapshot_key": "xorq_cache-snapshot-3884662f190bba799e90fb63dee51399",
        "mtime_key": "xorq_cache-beac912696729b02ebf42ce2649e4557",
    },
}


def _golden_corpus():
    """Path-free exprs (in-memory datafusion tables), so values are portable."""
    cons, ts = _datafusion_tables(6)
    lvl1 = _nest(ts[0], ts[1], cons[2])
    lvl2 = _nest(lvl1, _nest(ts[2], ts[3], cons[1]), cons[0])
    lvl3 = _nest(lvl2, _nest(ts[4], ts[5], cons[2]), cons[1])
    return cons, {
        "nest3": lvl3.aggregate(n=lvl3.k.count()),
        "tee": ts[2].tee(ParquetWriteThrough(path="tee.parquet")).into_backend(cons[1]),
    }


def _golden_values():
    cons, exprs = _golden_corpus()
    snap = ParquetSnapshotCache.from_kwargs(source=cons[0], relative_path="cache")
    mtime = ParquetCache.from_kwargs(source=cons[0], relative_path="cache")
    return {
        name: {
            "provenance": get_expr_hash(expr),
            "snapshot_key": snap.calc_key(expr),
            "mtime_key": mtime.calc_key(expr),
        }
        for name, expr in exprs.items()
    }


def test_hashes_match_goldens_captured_at_344653c2():
    assert _golden_values() == GOLDENS


def test_mtime_key_follows_the_file_between_executions(tmp_path):
    con = xo.connect()
    path = _write(tmp_path / "src.parquet")
    expr = xo.deferred_read_parquet(path, con, table_name="src")
    cache = ParquetCache.from_kwargs(source=con, relative_path=tmp_path / "cache")
    cached = expr.filter(expr.k > 2).cache(cache=cache)

    first_key = cache.calc_key(cached)
    first = cached.execute()
    assert cache.calc_key(cached) == first_key  # warm: same key, same artifact

    # rewrite with different rows and a later mtime: nothing may carry over
    _write(path, offset=100)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    second_key = cache.calc_key(cached)
    second = cached.execute()

    assert second_key != first_key
    assert second["v"].tolist() == [v + 100 for v in first["v"].tolist()]
