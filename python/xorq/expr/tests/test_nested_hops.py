from __future__ import annotations

import xorq.api as xo
from xorq.expr.remote_table_exec import chain_below


def test_chain_below_lists_a_straight_chain_innermost_first() -> None:
    con = xo.connect()
    base = xo.memtable({"a": [1, 2]}, name="base")
    first = base.into_backend(con, name="first")
    second = first.mutate(b=xo._.a + 1).into_backend(con, name="second")
    top = second.into_backend(con, name="top")

    assert [hop.name for hop in chain_below(top.op())] == ["first", "second"]


def test_chain_below_stops_at_a_hop_that_reads_several() -> None:
    con = xo.connect()
    base = xo.memtable({"a": [1, 2]}, name="base")
    left = base.into_backend(con, name="left")
    right = base.mutate(b=xo._.a).into_backend(con, name="right")
    joined = left.join(right, "a").into_backend(con, name="joined")
    top = joined.into_backend(con, name="top")

    # joined's own remote pass opens left and right, one after the other
    assert [hop.name for hop in chain_below(top.op())] == ["joined"]


def test_sibling_hops_are_registered_one_at_a_time() -> None:
    # each sibling streams from one duckdb connection into sqlite, which reads
    # a stream whole on registering it; the second may open only after that
    duck = xo.duckdb.connect()
    lite = xo.sqlite.connect()
    s1 = xo.memtable({"k": [1, 2], "v": [10, 20]}, name="s1")
    s2 = xo.memtable({"k": [1, 2], "w": [5, 6]}, name="s2")
    a = s1.into_backend(duck, "i").mutate(v=xo._.v + 1).into_backend(lite, "a")
    b = s2.into_backend(duck, "j").mutate(w=xo._.w + 1).into_backend(lite, "b")
    expr = a.join(b, "k").into_backend(xo.connect(), "x")

    result = expr.execute().sort_values("k")

    assert result.to_dict("list") == {"k": [1, 2], "v": [11, 21], "w": [6, 7]}
