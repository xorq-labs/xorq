import xorq.api as xo
from xorq.expr.relations import RemoteTable
from xorq.expr.remote_table_exec import nested_hops


def test_nested_hops_lists_inner_hops_innermost_first_once_per_reader():
    con = xo.connect()
    base = xo.memtable({"a": [1, 2]}, name="base")
    inner = base.into_backend(con, name="inner")
    left = inner.into_backend(con, name="left")
    right = inner.mutate(b=xo._.a + 1).into_backend(con, name="right")
    outer = left.join(right, "a").into_backend(con, name="outer")

    hops = nested_hops(outer.op())

    assert all(isinstance(hop, RemoteTable) for hop in hops)
    names = [hop.name for hop in hops]
    # each of left and right opens its own reader of inner, just before itself
    assert names in (
        ["inner", "left", "inner", "right"],
        ["inner", "right", "inner", "left"],
    )
