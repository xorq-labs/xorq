from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import xorq.api as xo
import xorq.vendor.ibis as ibis
import xorq.vendor.ibis.expr.operations as ops
import xorq.vendor.ibis.expr.types as ir
from xorq.caching.strategy import SnapshotStrategy
from xorq.common.utils.node_utils import find_by_expr_hash
from xorq.ibis_yaml.compiler import (
    YamlExpressionTranslator,
    build_expr,
    load_build,
    load_expr,
)
from xorq.ibis_yaml.enums import RefEnum, RegistryEnum


def test_window_function_roundtrip(
    compiler: YamlExpressionTranslator, t: ir.Table
) -> None:
    expr = t.select(
        [
            t.c.mean()
            .over(ibis.window(preceding=5, following=0, group_by=t.a))
            .name("mean_c")
        ]
    )

    yaml_dict = compiler.to_yaml(expr)

    reconstructed_expr = compiler.from_yaml(yaml_dict)

    assert expr.equals(reconstructed_expr)


def test_aggregation_window(compiler, t):
    cases = [
        (None, None),
        (5, 0),
        (0, 5),
        (5, 5),
    ]

    for preceding, following in cases:
        expr = t.select(
            [
                t.c.mean()
                .over(
                    ibis.window(preceding=preceding, following=following, group_by=t.a)
                )
                .name("mean_c")
            ]
        )

        yaml_dict = compiler.to_yaml(expr)
        node_ref = yaml_dict["expression"][RefEnum.node_ref]

        expression = yaml_dict["definitions"][RegistryEnum.nodes][node_ref]
        assert expression["op"] == "Project"
        window_func = expression["values"]["mean_c"]
        assert window_func["op"] == "WindowFunction"
        assert window_func["args"][0]["op"] == "Mean"

        if preceding is None:
            assert "start" not in window_func
        else:
            assert window_func["start"]["value"]["value"] == preceding

        if following is None:
            assert "end" not in window_func
        else:
            assert window_func["end"]["value"]["value"] == following


def test_row_number_simple_roundtrip(compiler, t):
    expr = t.select([ibis.row_number().name("row_num")])
    yaml_dict = compiler.to_yaml(expr)
    reconstructed_expr = compiler.from_yaml(yaml_dict)
    assert expr.equals(reconstructed_expr)


def test_row_number_window_roundtrip(compiler, t):
    expr = t.select(
        [
            ibis.row_number()
            .over(
                ibis.window(
                    group_by=[t.a, t.b],
                    order_by=[t.c.desc(), t.d],
                    preceding=5,
                    following=0,
                )
            )
            .name("row_num")
        ]
    )
    yaml_dict = compiler.to_yaml(expr)
    reconstructed_expr = compiler.from_yaml(yaml_dict)
    assert expr.equals(reconstructed_expr)


def test_multiple_rank_expressions_roundtrip(compiler, t):
    expr = t.select(
        [
            ibis.row_number().over(ibis.window(group_by=t.a)).name("simple_row_num"),
            ibis.row_number()
            .over(ibis.window(group_by=[t.a, t.b], order_by=t.c.desc()))
            .name("ordered_row_num"),
            t.c.mean()
            .over(ibis.window(preceding=3, following=0, group_by=t.a))
            .name("mean_c"),
        ]
    )
    yaml_dict = compiler.to_yaml(expr)
    reconstructed_expr = compiler.from_yaml(yaml_dict)
    assert expr.equals(reconstructed_expr)


@pytest.mark.parametrize(
    "make_expr",
    [
        pytest.param(lambda t: t.mutate(p=xo.row_number()), id="row_number()"),
        pytest.param(lambda t: t.mutate(p=xo.row_number() + 1), id="row_number() + 1"),
        pytest.param(
            lambda t: t.order_by("a").mutate(p=xo.rank() + 1), id="rank() + 1"
        ),
        pytest.param(
            lambda t: t.mutate(p=xo.row_number().over(order_by="a") + 1),
            id="row_number().over(order_by='a') + 1",
        ),
        pytest.param(
            lambda t: t.mutate(p=xo.row_number().over(group_by="b") + 1),
            id="row_number().over(group_by='b') + 1",
        ),
    ],
)
def test_unordered_window_inside_op_roundtrip(compiler, t, make_expr):
    # gh-2395: an unordered window function nested in another op used to
    # come back from yaml as an unbound Deferred and fail with InputTypeError
    expr = make_expr(t)
    assert expr.equals(compiler.from_yaml(compiler.to_yaml(expr)))


@pytest.mark.parametrize(
    ("how", "bounds"),
    [
        ("rows", (-3, 0)),
        ("range", (-3, 0)),
        ("range", (-4, -2)),
        ("range", (1, 3)),
        ("range", (None, 0)),
        ("range", (0, None)),
        ("range", (None, None)),
        ("range", (-2.5, 0.5)),
    ],
)
def test_window_frame_roundtrip(compiler, t, how, bounds):
    win = ibis.window(group_by=t.b, order_by=t.a.desc(), **{how: bounds})
    expr = t.mutate(total=t.c.sum().over(win))
    assert compiler.from_yaml(compiler.to_yaml(expr)).equals(expr)


def test_interval_window_frame_roundtrip(compiler, t):
    win = ibis.range_window(preceding=ibis.interval(days=3), following=0, order_by=t.d)
    expr = t.mutate(total=t.c.sum().over(win))
    assert compiler.from_yaml(compiler.to_yaml(expr)).equals(expr)


def test_legacy_scalar_window_bounds(compiler, t):
    win = ibis.rows_window(preceding=3, following=0, order_by=t.a, group_by=t.b)
    expr = t.select(total=t.c.sum().over(win))
    doc = compiler.to_yaml(expr)
    root = doc["definitions"][RegistryEnum.nodes][doc["expression"][RefEnum.node_ref]]
    window = root["values"]["total"]
    window.pop("how")
    window.update(start=3, end=0)
    assert compiler.from_yaml(doc).equals(expr)


def test_legacy_float_window_bounds_reload_as_range(compiler, t):
    # a build made before the frame kind was recorded: float offsets could
    # only have come from a RANGE frame, so they reload as one
    win = ibis.range_window(preceding=2.5, following=0.5, order_by=t.a, group_by=t.b)
    expr = t.select(total=t.c.sum().over(win))
    doc = compiler.to_yaml(expr)
    root = doc["definitions"][RegistryEnum.nodes][doc["expression"][RefEnum.node_ref]]
    window = root["values"]["total"]
    window.pop("how")
    window.update(start=2.5, end=0.5)
    reloaded = compiler.from_yaml(doc)
    assert reloaded.op().values["total"].how == "range"
    assert reloaded.equals(expr)


def test_sparse_range_window_after_build(tmp_path):
    t = xo.memtable({"period": [1, 2, 3, 5, 6, 7, 8]})
    bounds = {"preceding": 3, "following": 0, "order_by": t.period}
    expr = t.mutate(
        by_value=t.count().over(xo.range_window(**bounds)),
        by_row=t.count().over(xo.rows_window(**bounds)),
    ).order_by("period")
    loaded = load_expr(build_expr(expr, builds_dir=tmp_path))
    for result in (expr.execute(), loaded.execute()):
        assert result.by_value.tolist() == [1, 2, 3, 3, 3, 3, 4]
        assert result.by_row.tolist() == [1, 2, 3, 4, 4, 4, 4]


@pytest.mark.parametrize(
    ("how", "op_type", "node_hash"),
    [
        # the node_hash values build format 1 (before the frame kind was
        # recorded) wrote for these nodes, read from such a build's expr.yaml;
        # a format 2 build (pickles stored once) writes the same values
        pytest.param(
            "rows", ops.Project, "d5c406a5106bedabed46830b9b22f5bb", id="rows-Project"
        ),
        pytest.param(
            "rows", ops.Filter, "5d0669f343e86fa0ca788aea854e32ef", id="rows-Filter"
        ),
        pytest.param(
            "range", ops.Project, "d5c406a5106bedabed46830b9b22f5bb", id="range-Project"
        ),
        pytest.param(
            "range", ops.Filter, "5d0669f343e86fa0ca788aea854e32ef", id="range-Filter"
        ),
        # the hashes origin/main gives these nodes as built, over the memtable
        # (SnapshotStrategy): what a version 4 sidecar recorded
        pytest.param(
            "rows",
            ops.Project,
            "44eedf5be82a8be604cccbcb260e897a",
            id="as-built-rows-Project",
        ),
        pytest.param(
            "rows",
            ops.Filter,
            "a20b7b4b4274f3ee199972a77464df57",
            id="as-built-rows-Filter",
        ),
        pytest.param(
            "range",
            ops.Project,
            "44eedf5be82a8be604cccbcb260e897a",
            id="as-built-range-Project",
        ),
        pytest.param(
            "range",
            ops.Filter,
            "a20b7b4b4274f3ee199972a77464df57",
            id="as-built-range-Filter",
        ),
    ],
)
def test_format_1_node_hash_finds_window_node(
    tmp_path: Path, how: str, op_type: type, node_hash: str
) -> None:
    t = xo.memtable(
        pd.DataFrame({"a": [1, 2, 3, 5, 6], "c": [1.0, 2.0, 3.0, 4.0, 5.0]}), name="t"
    )
    win = ibis.window(order_by=t.a, **{how: (-3, 0)})
    expr = t.mutate(x=t.c.sum().over(win)).filter(xo._.x > 2)
    loaded = load_build(build_expr(expr, builds_dir=tmp_path))
    found = find_by_expr_hash(
        loaded.expr,
        node_hash,
        typs=(ops.Relation,),
        strategy=SnapshotStrategy(),
        as_stored=loaded.stored_nodes,
    )
    assert isinstance(found, op_type)


def test_a_missed_hash_over_an_interval_window_finds_no_node(tmp_path: Path) -> None:
    # no older build could serialize an interval bound, so the format 1 retry
    # skips the window rather than failing the lookup
    t = xo.memtable(
        pd.DataFrame(
            {"d": pd.to_datetime(["2024-01-01", "2024-01-03"]), "c": [1.0, 2.0]}
        ),
        name="t",
    )
    win = ibis.range_window(preceding=ibis.interval(days=3), following=0, order_by=t.d)
    expr = t.mutate(x=t.c.sum().over(win)).filter(xo._.x > 0)
    loaded = load_build(build_expr(expr, builds_dir=tmp_path))
    with pytest.raises(ValueError, match="found no node with hash"):
        find_by_expr_hash(
            loaded.expr,
            "0" * 32,
            typs=(ops.Relation,),
            strategy=SnapshotStrategy(),
            as_stored=loaded.stored_nodes,
        )


def test_a_format_1_node_hash_is_no_strategy_token() -> None:
    # without SnapshotStrategy the finder matches the strategy's own token:
    # the format 1 spelling of this Filter, a20b7b..., names no node under it
    t = xo.memtable(
        pd.DataFrame({"a": [1, 2, 3, 5, 6], "c": [1.0, 2.0, 3.0, 4.0, 5.0]}), name="t"
    )
    win = ibis.window(order_by=t.a, rows=(-3, 0))
    expr = t.mutate(x=t.c.sum().over(win)).filter(xo._.x > 2)
    with pytest.raises(ValueError, match="found no node with hash"):
        find_by_expr_hash(
            expr, "a20b7b4b4274f3ee199972a77464df57", typs=(ops.Relation,)
        )
