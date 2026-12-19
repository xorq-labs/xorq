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


def _rows(expr) -> list[tuple]:
    return sorted(map(tuple, expr.execute().to_numpy().tolist()))


@pytest.mark.parametrize(
    "right",
    [
        pytest.param(lambda table, into: table.into_backend(into), id="same-node"),
        pytest.param(
            lambda table, into: table.into_backend(into).view(), id="view-control"
        ),
    ],
)
def test_a_join_of_one_relation_to_itself_round_trips(tmp_path, right) -> None:
    # two into_backend calls on one table make two RemoteTables live, but a
    # build names each by its content: the join's two sides become one node,
    # told apart only by their JoinReference
    source, into = xo.connect(), xo.connect()
    table = source.create_table("t", pd.DataFrame({"a": [1, 2, 3], "b": [2, 3, 1]}))
    left = table.into_backend(into)
    other = right(table, into)
    expr = left.join(other, left.b == other.a)
    build_path = build_expr(expr, builds_dir=tmp_path / "first")
    loaded = load_expr(build_path)
    assert _rows(loaded) == _rows(expr) == [(1, 2, 2, 3), (2, 3, 3, 1), (3, 1, 1, 2)]
    # a rebuild of the loaded join writes the same expr.yaml
    rebuilt_path = build_expr(loaded, builds_dir=tmp_path / "second")
    assert (rebuilt_path / "expr.yaml").read_text() == (
        build_path / "expr.yaml"
    ).read_text()
