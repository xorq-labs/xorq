import pandas as pd
import pytest
import toolz

import xorq.api as xo
import xorq.expr.datatypes as dt
import xorq.vendor.ibis.expr.operations as ops
from xorq.caching import (
    SourceCache,
)
from xorq.caching.strategy import SnapshotStrategy
from xorq.common.utils.dasher import tokenize
from xorq.common.utils.graph_utils import (
    walk_nodes,
)
from xorq.common.utils.node_utils import (
    _tokenize_untagged,
    compute_expr_hash,
    expr_to_unbound,
    find_by_expr_hash,
    find_node,
    replace_by_expr_hash,
)
from xorq.expr import udf
from xorq.ibis_yaml.compiler import YamlExpressionTranslator


try_find_by_expr_hash = toolz.excepts(Exception, find_by_expr_hash)


def make_exprs():
    on = ("playerID", "yearID", "lgID")
    batting = xo.examples.batting.fetch()
    batting_tagged = batting.tag("batting")
    batting_cached = batting_tagged.cache(cache=SourceCache.from_kwargs())
    awards_players = xo.examples.awards_players.fetch()
    expr = batting_cached[list(on) + ["G"]].join(
        awards_players[list(on) + ["awardID"]],
        predicates=on,
    )
    expr_tagged = expr.tag("join_expr")
    expr_cached = expr_tagged.cache(cache=SourceCache.from_kwargs())
    return {
        "batting": batting,
        "batting_cached": batting_cached,
        "awards_players": awards_players,
        "expr": expr,
        "expr_cached": expr_cached,
    }


@pytest.mark.parametrize(
    "to_find_name",
    (
        "batting",
        "batting_cached",
        "awards_players",
        "expr",
        "expr_cached",
    ),
)
def test_find_by_expr_hash(to_find_name):
    dct = make_exprs()
    (expr_cached, to_find) = (dct[k] for k in ("expr_cached", to_find_name))
    to_find_hash = tokenize(to_find)
    typs = (type(to_find.op()),)
    result = find_by_expr_hash(expr_cached, to_find_hash, typs=typs)
    assert result


@pytest.mark.parametrize(
    "to_replace_name",
    (
        "batting",
        "batting_cached",
        "awards_players",
        # "expr",
        "expr_cached",
    ),
)
def test_replace_by_expr_hash(to_replace_name):
    dct = make_exprs()
    (expr_cached, to_replace) = (dct[k] for k in ("expr_cached", to_replace_name))
    to_replace_hash = tokenize(to_replace)
    typs = (type(to_replace.op()),)
    schema = to_replace.schema()
    replace_with = xo.memtable(
        pd.DataFrame(columns=tuple(schema)).astype(dict(schema.to_pandas())),
        schema=schema,
        name=to_replace_name,
    ).op()
    replace_with_typs = (type(replace_with),)

    found = walk_nodes(replace_with_typs, expr_cached)
    assert not found
    found = walk_nodes(typs, expr_cached)
    assert found

    to_replace_hash = tokenize(to_replace)
    replaced = replace_by_expr_hash(
        expr_cached, to_replace_hash, replace_with, typs=typs
    )
    found = walk_nodes(replace_with_typs, replaced)
    assert found
    found = try_find_by_expr_hash(replaced, to_replace_hash, typs=typs)
    assert not found


@pytest.mark.parametrize(
    "to_replace_name",
    (
        "batting",
        "batting_cached",
        "awards_players",
        # "expr",
        "expr_cached",
    ),
)
def test_unbind_expr_hash(to_replace_name):
    dct = make_exprs()
    (expr_cached, to_replace) = (dct[k] for k in ("expr_cached", to_replace_name))

    typs = (type(to_replace.op()),)
    replace_with = ops.UnboundTable(name="unbound", schema=to_replace.schema())
    replace_with_typs = (type(replace_with),)

    found = walk_nodes(replace_with_typs, expr_cached)
    assert not found
    found = walk_nodes(typs, expr_cached)
    assert found

    to_replace_hash = tokenize(to_replace)
    replaced = replace_by_expr_hash(
        expr_cached, to_replace_hash, replace_with, typs=typs
    )

    found = walk_nodes(replace_with_typs, replaced)
    assert found
    found = try_find_by_expr_hash(replaced, to_replace_hash, typs=typs)
    assert not found


@pytest.mark.parametrize(
    "expr_to_hash,tag_value",
    (
        ("batting", None),
        ("batting_cached", None),
        ("awards_players", None),
        ("expr_cached", None),
        (None, "batting"),
        (None, "join_expr"),
    ),
)
def test_expr_to_unbound(expr_to_hash, tag_value):
    dct = make_exprs()

    expr_cached = dct["expr_cached"]
    (to_replace_hash, to_replace_tag) = (
        (tokenize(dct[expr_to_hash]), None) if expr_to_hash else (None, tag_value)
    )

    unbound = expr_to_unbound(expr_cached, to_replace_hash, to_replace_tag, None)
    assert unbound is not None
    assert tuple(walk_nodes(ops.UnboundTable, unbound))


@pytest.mark.parametrize(
    "to_find_name",
    (
        "batting",
        "batting_cached",
        "awards_players",
        "expr_cached",
    ),
)
def test_node_hash_alignment_with_ibis_yaml(to_find_name):
    """A node_hash copied from expr.yaml finds its node"""
    dct = make_exprs()
    (expr_cached, to_find) = (dct[k] for k in ("expr_cached", to_find_name))

    node = to_find.op()
    to_find_yaml = YamlExpressionTranslator.to_yaml(to_find)
    root = to_find_yaml["definitions"]["nodes"][to_find_yaml["expression"]["node_ref"]]
    node_hash = root["node_hash"]
    expr_yaml = YamlExpressionTranslator.to_yaml(expr_cached)
    assert node_hash in {
        definition["node_hash"]
        for definition in expr_yaml["definitions"]["nodes"].values()
    }

    typs = (type(node),)
    found = find_by_expr_hash(
        expr_cached, node_hash, typs=typs, strategy=SnapshotStrategy()
    )

    assert found == node


def test_find_by_expr_hash_unmatched_names_hash():
    expr = xo.memtable({"a": [1]})
    with pytest.raises(ValueError, match="no node with hash 'stale-hash'"):
        find_by_expr_hash(expr, "stale-hash")


def test_find_node_unmatched_tag_names_tag():
    expr = xo.memtable({"a": [1]}).tag("present")
    with pytest.raises(ValueError, match="no node with tag 'absent'"):
        find_node(expr, None, "absent")


def test_find_node_multiple_tags_names_tag():
    expr = xo.memtable({"a": [1]}).tag("dup")
    with pytest.raises(ValueError, match="multiple nodes with tag 'dup'"):
        find_node(expr.union(xo.memtable({"a": [2]}).tag("dup")), None, "dup")


def test_find_node_rejects_tag_typ_given_by_name():
    expr = xo.memtable({"a": [1]}).tag("present")
    with pytest.raises(ValueError, match="typs must not include Tag"):
        find_node(expr, "any-hash", None, typs="xorq.expr.relations.Tag")


@pytest.mark.parametrize("tag", ("inner", "outer"))
def test_expr_to_unbound_stacked_tags(tag):
    con = xo.connect()
    t = con.create_table("t", pd.DataFrame({"a": [1]}))
    expr = t.tag("inner").tag("outer")
    unbound = expr_to_unbound(expr.filter(expr.a > 0), None, tag, None)
    assert len(walk_nodes(ops.UnboundTable, unbound)) == 1


def test_expr_to_unbound_keeps_existing_unbound_table():
    con = xo.connect()
    t = con.create_table("t", pd.DataFrame({"a": [1]}))
    other = xo.table({"a": "int64"}, name="other").into_backend(con)
    unbound = expr_to_unbound(t.tag("x").join(other, "a"), None, "x", None)
    assert len(walk_nodes(ops.UnboundTable, unbound)) == 2


def test_node_hash_of_an_expression_yaml_cannot_serialize() -> None:
    # a builtin aggregate UDF has no yaml rule, so no build stores its hash;
    # it still hashes, and two such expressions stay apart
    @udf.agg.builtin
    def median(x: dt.float64) -> dt.float64: ...

    t = xo.memtable({"a": [1.0, 2.0]}, name="t")
    first, second = (t.aggregate(m=median(t.a + i)) for i in range(2))
    assert compute_expr_hash(first, SnapshotStrategy()) != compute_expr_hash(
        second, SnapshotStrategy()
    )


def test_a_hash_from_before_node_hash_still_finds_its_node() -> None:
    # serve hashes pinned from older builds are the strategy's own token,
    # which expr.yaml stored before node_hash
    t = xo.connect().create_table("t", pd.DataFrame({"a": [1, 2]}))
    expr = t.filter(t.a > 1)
    strategy = SnapshotStrategy()
    legacy = _tokenize_untagged(t, strategy)
    assert legacy != compute_expr_hash(t.op(), strategy)
    assert find_by_expr_hash(expr, legacy, strategy=strategy) == t.op()


def test_a_legacy_hash_is_not_tried_without_the_snapshot_strategy() -> None:
    t = xo.connect().create_table("t", pd.DataFrame({"a": [1, 2]}))
    legacy = _tokenize_untagged(t, SnapshotStrategy())
    with pytest.raises(ValueError, match="found no node"):
        find_by_expr_hash(t.filter(t.a > 1), legacy)
