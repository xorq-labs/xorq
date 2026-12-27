import pandas as pd
import pytest

import xorq.api as xo
from xorq.ibis_yaml.compiler import build_expr, load_expr


# Minimal test mimicking h07 join chain with self-reference in projection
def test_minimal_joinchain_self_reference(
    compiler, con, orders, supplier, lineitem, customer, nation
):
    q = supplier.join(lineitem, supplier.s_suppkey == lineitem.l_suppkey)
    q = q.join(orders, orders.o_orderkey == lineitem.l_orderkey)
    q = q.join(customer, customer.c_custkey == orders.o_custkey)
    n1 = nation
    n2 = nation.view()
    q = q.join(n1, supplier.s_nationkey == n1.n_nationkey)
    q = q.join(n2, customer.c_nationkey == n2.n_nationkey)
    q = q.projection(
        {
            "supp_nation": n1.n_name,
            "cust_nation": n2.n_name,
            "l_shipdate": lineitem.l_shipdate,
            "l_extendedprice": lineitem.l_extendedprice,
            "l_discount": lineitem.l_discount,
        }
    )
    q = q.filter(
        (
            ((q.cust_nation == "FRANCE") & (q.supp_nation == "GERMANY"))
            | ((q.cust_nation == "GERMANY") & (q.supp_nation == "FRANCE"))
        )
    )

    yaml_dict = compiler.to_yaml(q)
    profiles = {con._profile.hash_name: con}
    q_roundtrip = compiler.from_yaml(yaml_dict, profiles)

    try:
        _ = q_roundtrip["cust_nation"]
    except Exception as e:
        pytest.fail(f"Accessing 'cust_nation' on the roundtrip query failed: {e}")


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda left, right, middle: left.asof_join(right, "t"), id="on"),
        pytest.param(
            lambda left, right, middle: left.asof_join(right, "t", "k"),
            id="on-predicates",
        ),
        pytest.param(
            lambda left, right, middle: left.asof_join(right, left.t >= right.t, "k"),
            id="on-expression",
        ),
        pytest.param(
            lambda left, right, middle: left.asof_join(right, "t", "k", tolerance=1),
            id="tolerance",
        ),
        pytest.param(
            lambda left, right, middle: left.join(middle, "k").asof_join(
                right, "t", "k"
            ),
            id="asof-after-join",
        ),
    ],
)
def test_asof_join_roundtrip(compiler, con, build):
    left = con.create_table(
        "asof_left", pd.DataFrame({"k": [1, 1], "t": [1, 5]}), overwrite=True
    )
    right = con.create_table(
        "asof_right",
        pd.DataFrame({"k": [1, 1], "t": [0, 3], "v": [10, 30]}),
        overwrite=True,
    )
    middle = con.create_table(
        "asof_middle", pd.DataFrame({"k": [1], "w": [7]}), overwrite=True
    )
    expr = build(left, right, middle)

    yaml_dict = compiler.to_yaml(expr)
    roundtrip = compiler.from_yaml(yaml_dict, {con._profile.hash_name: con})

    assert roundtrip.equals(expr)
    pd.testing.assert_frame_equal(
        roundtrip.execute().sort_values("t").reset_index(drop=True),
        expr.execute().sort_values("t").reset_index(drop=True),
    )


def _rows(expr: xo.Table) -> tuple[tuple[str, ...], tuple[tuple, ...]]:
    # the column names, then the rows; nulls compare unequal to themselves, so
    # spell them, and sort by repr so a spelled null sorts beside numbers. No
    # case below produces a null, so neither of those two is exercised.
    df = expr.execute()
    return tuple(df.columns), tuple(
        sorted(
            (
                tuple("null" if pd.isna(value) else value for value in row)
                for row in df.to_numpy().tolist()
            ),
            key=repr,
        )
    )


def _one_remote_table(tmp_path) -> tuple[xo.Table, xo.Table]:
    # one RemoteTable used on both sides: one node, told apart only by its
    # JoinReference
    source, into = xo.connect(), xo.connect()
    table = source.create_table("t", pd.DataFrame({"a": (1, 2, 3), "b": (2, 3, 1)}))
    remote = table.into_backend(into)
    return remote, remote


def _two_reads_of_one_file(tmp_path) -> tuple[xo.Table, xo.Table]:
    # two reads of one file canonicalize to one node in a build
    path = tmp_path / "t.parquet"
    pd.DataFrame({"a": (1, 2, 3), "b": (2, 3, 1)}).to_parquet(path)
    con = xo.connect()
    left, right = (
        xo.deferred_read_parquet(str(path), con, table_name="t") for _ in range(2)
    )
    return left, right


def _a_view(tmp_path) -> tuple[xo.Table, xo.Table]:
    # a control: a view is a node of its own, so the two-sided joins load on
    # main too (the three-way cross reuses the left node, so it does not)
    remote, _ = _one_remote_table(tmp_path)
    return remote, remote.view()


def _filter_then_join_back(left: xo.Table, right: xo.Table) -> xo.Table:
    # a join back onto a node already inside a filtered join: the replayed
    # chain's default rname collided with the left's own `_right` columns
    joined = left.join(right, [("a", "b")])
    return joined.filter(joined.a > 1).join(
        right, [("b_right", "a")], rname="{name}_r3"
    )


def _cross_then_filter(left, right):
    joined = left.cross_join(right)
    return joined.filter(joined.a < joined.a_right).select("a", "a_right")


@pytest.mark.parametrize(
    "sides",
    (
        pytest.param(_one_remote_table, id="one-remote-table"),
        pytest.param(_two_reads_of_one_file, id="two-reads-of-one-file"),
        pytest.param(_a_view, id="view-control"),
    ),
)
@pytest.mark.parametrize(
    "join",
    (
        pytest.param(lambda left, right: left.join(right, "a"), id="inner"),
        # a key on two different columns: each right row is not its left row,
        # so a right column read from the left table changes the rows
        pytest.param(
            lambda left, right: left.join(right, [("a", "b")]),
            id="inner-on-a-and-b",
        ),
        pytest.param(_filter_then_join_back, id="filter-then-join-back"),
        pytest.param(lambda left, right: left.left_join(right, "a"), id="left"),
        pytest.param(lambda left, right: left.semi_join(right, "a"), id="semi"),
        pytest.param(lambda left, right: left.asof_join(right, "a"), id="asof"),
        # on main a cross join loaded without raising, with every right
        # column read from the left table: wrong rows, silently
        pytest.param(lambda left, right: left.cross_join(right), id="cross"),
        pytest.param(_cross_then_filter, id="cross-then-filter"),
        pytest.param(
            lambda left, right: left.cross_join(right).cross_join(
                left, rname="{name}_r2"
            ),
            id="three-way-cross",
        ),
    ),
)
def test_a_join_of_one_relation_to_itself_round_trips(tmp_path, sides, join) -> None:
    expr = join(*sides(tmp_path))
    build_path = build_expr(expr, builds_dir=tmp_path / "first")
    loaded = load_expr(build_path)
    assert _rows(loaded) == _rows(expr)
    # a rebuild of the loaded join writes the same expr.yaml
    rebuilt_path = build_expr(loaded, builds_dir=tmp_path / "second")
    assert (rebuilt_path / "expr.yaml").read_text() == (
        build_path / "expr.yaml"
    ).read_text()
