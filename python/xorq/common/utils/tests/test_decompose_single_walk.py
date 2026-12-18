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
* end to end, provenance hashes and cache keys under ``SnapshotStrategy`` and
  ``ModificationTimeStrategy`` pinned to the values main produced.
"""

from __future__ import annotations

import collections
import contextlib
import os
from collections import OrderedDict

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import xorq.api as xo
import xorq.expr.operations as xops
from xorq.caching import ParquetCache, ParquetSnapshotCache
from xorq.common.utils import graph_utils  # xorq-style: disable=unlisted-import
from xorq.common.utils.dasher import _opaque  # xorq-style: disable=unlisted-import
from xorq.common.utils.provenance_utils import get_expr_hash
from xorq.expr.relations import CachedNode, CacheTag, HashingTag, Read, TeeNode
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
        pinned = graph_utils.exclusively_pinned_leaves(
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


def _corpus(tmp_path):
    """Varied exprs: reads, memtables, into_backend nesting, tees, caches, params."""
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
    return {
        "read": reads[2].filter(reads[2].k > 2),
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


def test_walk_nodes_matches_main_per_type(corpus):
    exprs, _ = corpus
    types = (*DECOMPOSED_TYPES, CachedNode, object)
    mismatches = tuple(
        (name, typ)
        for name, expr in exprs.items()
        for typ in types
        if graph_utils.walk_nodes(typ, expr) != _main_walk_nodes(typ, expr)
    )
    assert mismatches == ()


@contextlib.contextmanager
def _recording_decompositions():
    """Record (op, node collections) for every ``_decompose_expr`` a hash runs."""
    seen = []
    original = _opaque._decompose_expr

    def recording(expr, op):
        out = original(expr, op)
        seen.append((op, out[1:]))
        return out

    _opaque._decompose_expr = recording
    try:
        yield seen
    finally:
        _opaque._decompose_expr = original


@pytest.mark.parametrize(
    "strategy_hash",
    ("provenance", "snapshot_key", "mtime_key"),
)
def test_every_decomposition_matches_main(corpus, tmp_path, strategy_hash):
    exprs, snap = corpus
    mtime = ParquetCache.from_kwargs(source=snap.storage.source, relative_path=tmp_path)
    hashes = {
        "provenance": get_expr_hash,
        "snapshot_key": snap.calc_key,
        "mtime_key": mtime.calc_key,
    }
    with _recording_decompositions() as seen:
        for expr in exprs.values():
            hashes[strategy_hash](expr)
    # nested opaque levels each decompose: the corpus must reach them
    assert len(seen) > len(exprs)
    mismatches = tuple(
        op for op, collections_ in seen if collections_ != _main_decomposition(op)
    )
    assert mismatches == ()


def test_one_walk_per_decomposition(corpus):
    exprs, snap = corpus
    counts = collections.Counter()
    original_visit, original_decompose = (
        graph_utils.visit_order,
        _opaque._decompose_expr,
    )
    depth = [0]

    def counting_visit(*args, **kwargs):
        # only walks _decompose_expr itself runs, not its nested decompositions
        counts["visit_in_decompose"] += depth[0] > 0
        return original_visit(*args, **kwargs)

    def counting_decompose(expr, op):
        counts["decompose"] += 1
        depth[0] += 1
        try:
            return original_decompose(expr, op)
        finally:
            depth[0] -= 1

    graph_utils.visit_order = counting_visit
    _opaque._decompose_expr = counting_decompose
    try:
        # nest3 has no CacheTag, so no pinned-leaf walk
        snap.calc_key(exprs["nest3"])
    finally:
        graph_utils.visit_order = original_visit
        _opaque._decompose_expr = original_decompose
    assert counts["decompose"] > 1
    # one walk per decomposition, nested ones included (main: eight each);
    # replace_nodes and to_sql do not walk through visit_order
    assert counts["visit_in_decompose"] == counts["decompose"]


def _warm_hit_walks(expr):
    """visit_order calls and decompositions in one warm execute of *expr*."""
    counts = collections.Counter()
    original_visit, original_decompose = (
        graph_utils.visit_order,
        _opaque._decompose_expr,
    )

    def counting_visit(*args, **kwargs):
        counts["visit"] += 1
        return original_visit(*args, **kwargs)

    def counting_decompose(expr, op):
        counts["decompose"] += 1
        return original_decompose(expr, op)

    graph_utils.visit_order = counting_visit
    _opaque._decompose_expr = counting_decompose
    try:
        expr.execute()
    finally:
        graph_utils.visit_order = original_visit
        _opaque._decompose_expr = original_decompose
    return counts


def test_warm_hit_walk_count(tmp_path):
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
    counts = _warm_hit_walks(expr)
    assert counts["decompose"] >= 14  # 14 RemoteTables, hashed by two walks
    # main walked eight times per decomposition; what remains outside
    # _decompose_expr is a handful of fixed walks (sources, cache detection)
    assert counts["visit"] < 2 * counts["decompose"]


# Values main (344653c2) produced for these exprs; stable across processes.
# A change here means this PR moved a hash, which it must not.
GOLDENS = {
    "nest3": {
        "provenance": "69739b75b3b4",
        "snapshot_key": "xorq_cache-snapshot-dac88638d88225fa67cbd2003363dabe",
        "mtime_key": "xorq_cache-4aaddf294186d1f8080bf12bc5244f23",
    },
    "param": {
        "provenance": "2cecd1bdee80",
        "snapshot_key": "xorq_cache-snapshot-ed3d6ebf0509f3e6d835b8f4fe305810",
        "mtime_key": "xorq_cache-a9718d04ae87250c68672ae432b8e6ef",
    },
    "hashing_tag": {
        "provenance": "c25478cb5a99",
        "snapshot_key": "xorq_cache-snapshot-aa9cf174c69b44507bb654b2e49c5b49",
        "mtime_key": "xorq_cache-bd83849025ee5c9f3d0728e3a6a473b3",
    },
    "tee": {
        "provenance": "e5847f48da5f",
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
    thresh = xo.param("thresh", "int64", default=3)
    return cons, {
        "nest3": lvl3.aggregate(n=lvl3.k.count()),
        "param": ts[0].filter(ts[0].k > thresh),
        "hashing_tag": ts[1].hashing_tag(tag="x").into_backend(cons[2]),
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


def test_hashes_match_main_goldens():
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
