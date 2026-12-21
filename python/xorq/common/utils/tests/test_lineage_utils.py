from __future__ import annotations

import json
import operator
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from attrs import evolve as attr_evolve

import xorq.api as xo
import xorq.common.utils.session_utils as session_utils
import xorq.expr.datatypes as dt
import xorq.expr.relations as xrel
import xorq.vendor.ibis.expr.operations as ops
import xorq.vendor.ibis.util as ibis_util
from xorq.caching import ParquetCache, SourceCache
from xorq.caching.strategy import SnapshotStrategy
from xorq.common.utils.graph_utils import gen_children_of, opaque_ops, to_node
from xorq.common.utils.lineage_utils import (
    COLUMN_KIND,
    LINEAGE_VERSION,
    ROOT_SCOPE,
    GenericNode,
    LineageDAG,
    TextTree,
    _boundary_kind,
    _build_column_tree,
    _mermaid_id,
    _mermaid_text,
    _redact,
    base_kind,
    build_column_trees,
    build_tree,
    compact_lineage_rows,
    compact_node_label,
    extract_lineage_dag,
    format_compact_lineage,
    format_mermaid_lineage,
    make_node_hasher,
    node_columns,
    schema_diff,
)
from xorq.common.utils.name_utils import is_generated_name
from xorq.common.utils.session_utils import is_in_memory_sqlite
from xorq.expr.udf import make_pandas_expr_udf
from xorq.flight.exchanger import UnboundExprExchanger
from xorq.ibis_yaml.compiler import (
    YamlExpressionTranslator,
    build_expr,
    load_expr,
)
from xorq.vendor.ibis.expr.operations.core import Node
from xorq.vendor.ibis.expr.operations.reductions import Sum
from xorq.vendor.ibis.expr.types.core import Expr, ExprMetadata


@xo.udf.make_pandas_udf(
    schema=xo.schema({"price": float, "discount": float}),
    return_type=dt.float,
    name="calculate_discount_value",
)
def calculate_discount_value(df):
    return df["price"] * df["discount"]


@pytest.fixture
def sample_expression():
    sales_table = xo.memtable(
        {
            "order_id": [1, 2, 1, 2],
            "price": [100.0, 150.0, 200.0, 250.0],
            "discount": [0.1, 0.2, 0.15, 0.1],
        },
        name="sales",
    )

    sales_with_discount = sales_table.mutate(
        discount_value=calculate_discount_value.on_expr(sales_table)
    )

    expr = sales_with_discount.group_by("order_id").agg(
        total_discount=xo._.discount_value.sum(),
        total_price=xo._.price.sum(),
    )

    return expr


def test__build_column_tree_basic(sample_expression):
    node = to_node(sample_expression)

    lineage_tree = _build_column_tree(node)

    assert isinstance(lineage_tree, GenericNode)
    assert lineage_tree.op is not None
    assert isinstance(lineage_tree.children, tuple)

    assert len(lineage_tree.children) > 0

    for child in lineage_tree.children:
        assert isinstance(child, GenericNode)


def test_build_column_trees_and_display(sample_expression):
    column_trees = build_column_trees(sample_expression)

    assert "total_discount" in column_trees
    assert "total_price" in column_trees

    total_discount_tree = column_trees["total_discount"]
    total_price_tree = column_trees["total_price"]

    assert isinstance(total_discount_tree, GenericNode)
    assert isinstance(total_price_tree, GenericNode)

    display_tree = build_tree(total_discount_tree, dedup=True, max_depth=5)

    assert isinstance(display_tree, TextTree)

    display_tree_no_dedup = build_tree(total_discount_tree, dedup=False)
    assert isinstance(display_tree_no_dedup, TextTree)


def test_complete_lineage_for_total_discount_column(sample_expression):
    column_trees = build_column_trees(sample_expression)
    total_discount_tree = column_trees["total_discount"]

    def gen_lineage_nodes(node):
        yield node.op
        for child in node.children:
            yield from gen_lineage_nodes(child)

    lineage_nodes = list(gen_lineage_nodes(total_discount_tree))

    # Expected lineage based on actual structure:
    # Sum -> Field(discount_value) -> UDF(calculate_discount_value) -> Field(price/discount) -> InMemoryTable

    node_types = [type(node).__name__ for node in lineage_nodes]

    sum_nodes = [node for node in lineage_nodes if isinstance(node, Sum)]
    assert len(sum_nodes) > 0, (
        f"Should contain Sum operation, found types: {node_types}"
    )

    udf_nodes = [
        node
        for node in lineage_nodes
        if type(node).__name__ == "calculate_discount_value"
    ]
    assert len(udf_nodes) > 0, (
        f"Should contain calculate_discount_value UDF in lineage, found types: {node_types}"
    )

    field_nodes = [node for node in lineage_nodes if isinstance(node, ops.Field)]
    field_names = [node.name for node in field_nodes]

    assert "discount_value" in field_names, (
        f"Should find discount_value field, found: {field_names}"
    )

    source_fields = {"price", "discount"}
    found_source_fields = source_fields.intersection(set(field_names))
    assert len(found_source_fields) > 0, (
        f"Should find at least one source field {source_fields}, found: {field_names}"
    )

    table_nodes = [
        node
        for node in lineage_nodes
        if isinstance(node, (ops.InMemoryTable, ops.UnboundTable, ops.DatabaseTable))
    ]
    assert len(table_nodes) > 0, "Should trace back to original table"


@pytest.fixture
def multi_join_expression():
    """Build a 4-table join expression that creates nested JoinChains.

    Simulates the real-world pattern where sub-expressions are loaded from the
    catalog (YAML round-trip) then joined via ``into_backend``.  The resulting
    expression has 3 nested JoinChains whose shared sub-graphs are traversed
    exponentially by ``_build_column_tree`` (which lacks memoization).
    """
    batting = xo.memtable(
        {
            "playerID": ["a", "b"],
            "yearID": [2007, 1975],
            "teamID": ["CHA", "MIL"],
            "G": [25, 137],
            "AB": [0, 465],
            "H": [0, 109],
        },
        name="batting",
    )
    people_mem = xo.memtable(
        {
            "playerID": ["a", "b"],
            "nameFirst": ["David", "Hank"],
            "nameLast": ["Aardsma", "Aaron"],
        },
        name="people",
    )
    salaries_mem = xo.memtable(
        {
            "playerID": ["a", "b"],
            "yearID": [2007, 1975],
            "teamID": ["CHA", "MIL"],
            "salary": [387500, 240000],
        },
        name="salaries",
    )
    fielding_mem = xo.memtable(
        {
            "playerID": ["a", "b"],
            "yearID": [2007, 1975],
            "teamID": ["CHA", "MIL"],
            "POS": ["P", "LF"],
        },
        name="fielding",
    )

    # YAML round-trip each table (simulates loading from the catalog)
    with tempfile.TemporaryDirectory() as td:
        p_dir = build_expr(people_mem, builds_dir=Path(td) / "p")
        s_dir = build_expr(salaries_mem, builds_dir=Path(td) / "s")
        f_dir = build_expr(fielding_mem, builds_dir=Path(td) / "f")
        people = load_expr(p_dir)
        salaries = load_expr(s_dir)
        fielding = load_expr(f_dir)

    backend = batting._find_backend()
    people_slim = people[["playerID", "nameFirst", "nameLast"]].into_backend(backend)
    salaries_slim = salaries[["playerID", "yearID", "teamID", "salary"]].into_backend(
        backend
    )
    fielding_slim = fielding[["playerID", "yearID", "teamID", "POS"]].into_backend(
        backend
    )

    with_names = (
        batting.filter(batting.AB > 100)
        .join(people_slim, predicates="playerID", how="left")
        .drop("playerID_right")
    )
    with_salary = with_names.join(
        salaries_slim,
        predicates=["playerID", "yearID", "teamID"],
        how="left",
    ).drop("playerID_right", "yearID_right", "teamID_right")
    return with_salary.join(
        fielding_slim,
        predicates=["playerID", "yearID", "teamID"],
        how="left",
    ).drop("playerID_right", "yearID_right", "teamID_right")


def _count_unique_dag_nodes(expr):
    """Count unique nodes reachable via gen_children_of."""
    visited = set()
    stack = [to_node(expr)]
    while stack:
        n = stack.pop()
        if id(n) not in visited:
            visited.add(id(n))
            stack.extend(gen_children_of(n))
    return len(visited)


def _count_unique_generic_nodes(root: GenericNode) -> int:
    seen, stack = set(), [root]
    while stack:
        n = stack.pop()
        if id(n) not in seen:
            seen.add(id(n))
            stack.extend(n.children)
    return len(seen)


def _build_column_tree_memoized(node: Node, _memo: dict | None = None) -> GenericNode:
    """Gold-standard recursive implementation with id-keyed memoization."""
    if _memo is None:
        _memo = {}
    key = id(node)
    if key in _memo:
        return _memo[key]

    match node:
        case ops.Field(rel=ops.Project(values=values)) as field_node:
            # include the field and recurse into its mapped expression
            mapped = values[field_node.name]
            child = _build_column_tree_memoized(to_node(mapped), _memo)
            result = GenericNode(op=field_node, children=(child,))

        case ops.Field() as field_node:
            children = tuple(
                _build_column_tree_memoized(to_node(child), _memo)
                for child in gen_children_of(field_node)
            )
            result = GenericNode(op=field_node, children=children)

        case ops.Project() as proj:
            result = _build_column_tree_memoized(to_node(proj.parent), _memo)

        case _:
            children = tuple(
                _build_column_tree_memoized(to_node(child), _memo)
                for child in gen_children_of(node)
            )
            result = GenericNode(op=node, children=children)

    _memo[key] = result
    return result


def _assert_matches_gold(expr):
    op = to_node(expr)
    cols = getattr(op, "values", None) or getattr(op, "fields", {})
    gold_memo = {}
    assert len(cols) > 0, (
        f"Expression has no columns to compare; got {type(to_node(expr)).__name__}"
    )
    for name, v in cols.items():
        node = to_node(v)
        assert _build_column_tree(node) == _build_column_tree_memoized(
            node, gold_memo
        ), f"Column '{name}': graph-based result differs from memoized gold standard"
    assert _build_column_tree(op) == _build_column_tree_memoized(op, gold_memo), (
        "graph-based result for the full expression root differs from memoized gold standard"
    )


def test_build_column_tree_matches_memoized_on_sample(sample_expression):
    _assert_matches_gold(sample_expression)


@pytest.mark.benchmark
def test_build_column_tree_matches_memoized_on_multi_join(multi_join_expression):
    _assert_matches_gold(multi_join_expression)


def test_build_column_tree_output_size_bounded(multi_join_expression):
    node = to_node(multi_join_expression)
    result = _build_column_tree(node)
    unique_input = _count_unique_dag_nodes(multi_join_expression)
    unique_output = _count_unique_generic_nodes(result)
    assert unique_output <= unique_input, (
        f"Output DAG has {unique_output} unique GenericNodes for {unique_input} "
        f"unique input nodes — suggests repeated construction"
    )


# ── TextTree._lines tests ─────────────────────────────────────────────


def test_text_tree_lines_leaf_root():
    tree = TextTree("root")
    assert tree._lines() == ("root",)


def test_text_tree_lines_root_single_child():
    tree = TextTree("root", children=(TextTree("child"),))
    assert tree._lines() == ("root", "└── child")


def test_text_tree_lines_root_two_children():
    tree = TextTree("root", children=(TextTree("a"), TextTree("b")))
    assert tree._lines() == ("root", "├── a", "└── b")


def test_text_tree_lines_nested_last_child_uses_space_prefix():
    # last child uses └──; its grandchildren get "    " (4 spaces) prefix
    grandchild = TextTree("gc")
    child = TextTree("c", children=(grandchild,))
    tree = TextTree("root", children=(child,))
    assert tree._lines() == ("root", "└── c", "    └── gc")


def test_text_tree_lines_nested_non_last_child_uses_pipe_prefix():
    # non-last child uses ├──; its grandchildren get "│   " prefix
    grandchild = TextTree("gc")
    child1 = TextTree("c1", children=(grandchild,))
    child2 = TextTree("c2")
    tree = TextTree("root", children=(child1, child2))
    assert tree._lines() == ("root", "├── c1", "│   └── gc", "└── c2")


def test_text_tree_str_joins_lines_with_newlines():
    tree = TextTree("root", children=(TextTree("a"), TextTree("b")))
    assert str(tree) == "root\n├── a\n└── b"


# ── extract_lineage_dag tests ──────────────────────────────────────────


def test_lineage_dag_basic_structure(sample_expression):
    """DAG must have nodes, edges, and root keys with correct types."""
    dag = extract_lineage_dag(sample_expression)

    assert isinstance(dag, LineageDAG)

    assert isinstance(dag.nodes, tuple)
    assert isinstance(dag.edges, tuple)
    assert isinstance(dag.root, str)

    assert len(dag.nodes) > 0
    assert len(dag.edges) > 0


def test_lineage_dag_node_fields(sample_expression):
    """Every node must have id, type, and label fields."""
    dag = extract_lineage_dag(sample_expression)

    for node in dag.nodes:
        assert "id" in node, f"Node missing 'id': {node}"
        assert "type" in node, f"Node missing 'type': {node}"
        assert "label" in node, f"Node missing 'label': {node}"
        assert isinstance(node["id"], str)
        assert isinstance(node["type"], str)
        assert isinstance(node["label"], str)


def test_lineage_dag_relation_schema(sample_expression):
    """Relation nodes (tables) should carry a schema dict."""
    dag = extract_lineage_dag(sample_expression)

    nodes_with_schema = [n for n in dag.nodes if "schema" in n]
    assert len(nodes_with_schema) > 0, "Expected at least one node with schema"

    for node in nodes_with_schema:
        assert isinstance(node["schema"], dict)
        for col_name, col_type in node["schema"].items():
            assert isinstance(col_name, str)
            assert isinstance(col_type, str)


def test_lineage_dag_edge_validity(sample_expression):
    """Every {from, to, scope} edge must reference existing node ids."""
    dag = extract_lineage_dag(sample_expression)

    node_ids = {n["id"] for n in dag.nodes}
    for edge in dag.edges:
        assert edge["from"] in node_ids, f"Edge source {edge['from']} not in node ids"
        assert edge["to"] in node_ids, f"Edge target {edge['to']} not in node ids"
        assert isinstance(edge["scope"], str)


def test_lineage_dag_root_validity(sample_expression):
    """Root must be a valid node id, and no edge should target the root."""
    dag = extract_lineage_dag(sample_expression)

    node_ids = {n["id"] for n in dag.nodes}
    assert dag.root in node_ids, "Root id not found in nodes"

    target_ids = {edge["to"] for edge in dag.edges}
    assert dag.root not in target_ids, "Root node should not be targeted by any edge"


def test_lineage_dag_multi_join(multi_join_expression):
    """Multi-join DAG should have multiple nodes and no duplicate node ids."""
    dag = extract_lineage_dag(multi_join_expression)

    assert len(dag.nodes) > 5, "Multi-join should produce many nodes"

    node_ids = [n["id"] for n in dag.nodes]
    assert len(node_ids) == len(set(node_ids)), "Node ids must be unique"

    # Should contain RemoteTable nodes (from into_backend)
    type_set = {n["type"] for n in dag.nodes}
    assert "RemoteTable" in type_set, (
        f"Multi-join should include RemoteTable nodes, found types: {type_set}"
    )


def test_lineage_dag_round_trip_via_expr_metadata(sample_expression):
    """Lineage DAG should survive ExprMetadata.to_dict() → from_dict() round-trip."""
    dag = extract_lineage_dag(sample_expression)
    metadata = ExprMetadata.from_expr(sample_expression)
    metadata = attr_evolve(metadata, lineage=dag)

    serialized = metadata.to_dict()
    assert "lineage" in serialized
    assert isinstance(serialized["lineage"], dict)
    assert serialized["lineage"]["version"] == LINEAGE_VERSION
    # Serialized edges should be JSON-safe {from, to, scope} dicts
    assert isinstance(serialized["lineage"]["edges"], list)
    assert set(serialized["lineage"]["edges"][0]) == {"from", "to", "scope"}

    restored = ExprMetadata.from_dict(serialized)
    assert isinstance(restored.lineage, LineageDAG)
    assert restored.lineage.to_dict() == dag.to_dict()
    # Restored collections should be tuples again
    assert isinstance(restored.lineage.nodes, tuple)
    assert isinstance(restored.lineage.edges, tuple)


def test_lineage_dag_backward_compat_from_dict():
    """A legacy sidecar (integer ids, 2-tuple edges, no version) still loads."""
    json_lineage = {
        "nodes": [{"id": "0", "type": "Filter", "label": "Filter"}, {"id": "1"}],
        "edges": [["0", "1"]],
        "root": "0",
    }
    result = LineageDAG.from_dict(json_lineage)

    assert isinstance(result, LineageDAG)
    assert isinstance(result.nodes, tuple)
    assert isinstance(result.edges, tuple)
    assert result.version == 1
    assert result.overlays == {}
    # 2-tuples are normalised to root-scoped structured edges
    assert result.edges[0] == {"from": "0", "to": "1", "scope": ROOT_SCOPE}


def test_legacy_lineage_compacts_and_renders():
    """Legacy sidecars have no boundary annotation: they degrade to the root
    node alone rather than raising."""
    legacy = LineageDAG.from_dict(
        {
            "nodes": [
                {"id": "0", "type": "Filter", "label": "Filter"},
                {"id": "1", "type": "InMemoryTable", "label": "InMemoryTable"},
            ],
            "edges": [["0", "1"]],
            "root": "0",
        }
    )

    view = legacy.compact()
    assert view["root"] == "0"
    assert {n["id"] for n in view["nodes"]} == {"0"}
    assert view["edges"] == ()
    assert format_compact_lineage(legacy) == "Filter"
    assert legacy.boundaries() == ()


def test_lineage_dag_tag_metadata_preserves_structure():
    """Tag metadata with frozen mappings/sequences should round-trip as JSON,
    not be flattened into Python repr strings."""
    sales = xo.memtable({"x": [1]}, name="sales")
    tagged = sales.tag(
        tag="bsl",
        name="flights",
        dimensions=(
            ("origin", (("description", None), ("is_entity", False))),
            ("carrier", (("description", None), ("is_entity", False))),
        ),
        measures=(("flight_count", (("requires_unnest", ()),)),),
    )

    dag = extract_lineage_dag(tagged)
    [tag_node] = [n for n in dag.nodes if n["type"] == "Tag"]
    tm = tag_node["tag_metadata"]

    assert tm["tag"] == "bsl"
    assert tm["name"] == "flights"

    # Top-level dimensions should be a list of [name, attrs] pairs, not a
    # serialized "(('origin', (...)), ...)" string.
    assert isinstance(tm["dimensions"], list)
    assert [d[0] for d in tm["dimensions"]] == ["origin", "carrier"]
    assert isinstance(tm["dimensions"][0][1], list)
    assert tm["dimensions"][0][1][0] == ["description", None]

    assert isinstance(tm["measures"], list)
    assert [m[0] for m in tm["measures"]] == ["flight_count"]


# ── boundary taxonomy / compact view (XOR-363) ─────────────────────────


def _add_column(name, value=1):
    return operator.methodcaller("assign", **{name: value})


def _udxf(input_expr, con, name, extra_col="c"):
    """A FlightUDXF over *input_expr* that appends one column.

    Construction only -- no server is started, so this is safe in unit tests.
    """
    return xo.expr.relations.flight_udxf(
        input_expr,
        process_df=_add_column(extra_col),
        maybe_schema_in=input_expr.schema(),
        maybe_schema_out=xo.schema(input_expr.schema() | {extra_col: "int64"}),
        con=con,
        make_udxf_kwargs={"name": name},
    )


@pytest.fixture
def udxf_expression():
    """memtable -> into_backend -> filter -> FlightUDXF -> order_by."""
    con = xo.connect()
    t = xo.memtable({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0]}, name="t")
    inner = t.into_backend(con, "inner").filter(xo._.a > 1)
    return _udxf(inner, con, "add_c").order_by("a")


@pytest.fixture
def flight_expr_expression():
    """A FlightExpr running a filter+aggregate remotely over a joined input."""
    con = xo.connect()
    left = xo.memtable({"a": [1, 2], "b": [1.0, 2.0]}, name="left")
    right = xo.memtable({"a": [1, 2], "c": ["x", "y"]}, name="right")
    joined = left.join(right.into_backend(con, "right_in"), "a")
    unbound = xo.table(joined.schema()).filter(xo._.a > 0)
    return xo.expr.relations.flight_expr(joined, unbound, con=con)


def test_boundary_kind_registered_for_every_opaque_op():
    """Every opaque (descent-boundary) op type must map to a taxonomy kind, else
    compact() would collapse a real boundary into a via run."""
    registered = tuple(t for t in _boundary_kind.registry if t is not object)
    for op_type in opaque_ops:
        assert any(issubclass(op_type, t) for t in registered), (
            f"{op_type.__name__} has no _boundary_kind registration"
        )


def test_boundaries_annotated_by_kind(udxf_expression):
    dag = extract_lineage_dag(udxf_expression)

    kinds = {n["boundary_kind"] for n in dag.boundaries()}
    assert {"table", "engine_crossing", "flight_udxf"} <= kinds

    for node in dag.nodes:
        assert node["is_boundary"] == (node.get("boundary_kind") is not None)
    for node in dag.boundaries():
        assert dag.capabilities(node), f"no capabilities for {node['boundary_kind']}"


def test_flight_udxf_node_carries_schema_transition(udxf_expression):
    dag = extract_lineage_dag(udxf_expression)

    [udxf] = dag.boundaries(kind="flight_udxf")
    assert udxf["process_boundary"] is True
    assert udxf["udxf_class"] == "add_c"
    assert udxf["udxf_command"]
    assert set(udxf["schema_in_observed"]) == {"a", "b"}
    assert set(udxf["schema_out"]) == {"a", "b", "c"}


def test_flight_input_expr_is_leaf_of_outer_walk(udxf_expression):
    """The outer walk must NOT flatten input_expr: its nodes belong to the
    Flight node's own scope only, or they would be double-counted."""
    dag = extract_lineage_dag(udxf_expression)
    [udxf] = dag.boundaries(kind="flight_udxf")

    root_ids = {e["from"] for e in dag.edges if e["scope"] == ROOT_SCOPE} | {
        e["to"] for e in dag.edges if e["scope"] == ROOT_SCOPE
    }
    nested = dag.scope(udxf["id"])
    nested_ids = {n["id"] for n in nested["nodes"]}

    assert nested_ids, "nested lineage should be populated"
    assert udxf["id"] in root_ids
    assert udxf["id"] not in nested_ids
    # the Flight node is a leaf of the outer graph
    assert not [
        e for e in dag.edges if e["scope"] == ROOT_SCOPE and e["from"] == udxf["id"]
    ]
    # input_expr's own nodes live only under the nested scope
    assert nested_ids.isdisjoint(root_ids)
    assert nested["root"] == udxf["nested_root"]
    assert nested["root"] in nested_ids


def test_nested_lineage_nodes_share_the_one_node_table(udxf_expression):
    """Storage model (a): nested nodes live in the shared table, deduped by
    node_hash -- scope() is a view, not a sub-document."""
    dag = extract_lineage_dag(udxf_expression)
    [udxf] = dag.boundaries(kind="flight_udxf")

    ids = [n["id"] for n in dag.nodes]
    hashes = [n["node_hash"] for n in dag.nodes]
    assert len(ids) == len(set(ids))
    assert len(hashes) == len(set(hashes))
    assert {n["id"] for n in dag.scope(udxf["id"])["nodes"]} <= set(ids)


def test_nested_of_nested_terminates():
    con = xo.connect()
    t = xo.memtable({"a": [1, 2, 3]}, name="t")
    inner = _udxf(t.into_backend(con, "inner"), con, "add_c", extra_col="c")
    outer = _udxf(inner, con, "add_d", extra_col="d")

    dag = extract_lineage_dag(outer)
    udxfs = dag.boundaries(kind="flight_udxf")

    assert len(udxfs) == 2
    scopes = {e["scope"] for e in dag.edges}
    assert scopes == {ROOT_SCOPE} | {u["id"] for u in udxfs}
    for u in udxfs:
        assert dag.scope(u["id"])["nodes"]


def test_compact_keeps_boundaries_and_collects_via(udxf_expression):
    dag = extract_lineage_dag(udxf_expression)
    view = dag.compact()

    kept = {n["id"] for n in view["nodes"]}
    assert view["root"] == dag.root
    assert view["root"] in kept
    assert all(n["is_boundary"] or n["id"] == dag.root for n in view["nodes"]), (
        "compact() must keep only boundaries (plus the root)"
    )

    # every compacted edge joins two kept nodes and records what it collapsed
    for edge in view["edges"]:
        assert edge["from"] in kept and edge["to"] in kept
        assert isinstance(edge["via"], list)
        assert all(isinstance(t, str) for t in edge["via"])

    # a boundary reachable only through non-boundary ops is still connected
    [udxf] = dag.boundaries(kind="flight_udxf")
    assert any(e["to"] == udxf["id"] for e in view["edges"])


def test_compact_of_flight_scope_is_rooted_in_the_nested_input(udxf_expression):
    dag = extract_lineage_dag(udxf_expression)
    [udxf] = dag.boundaries(kind="flight_udxf")

    nested = dag.compact(scope=udxf["id"])

    assert nested["scope"] == udxf["id"]
    assert nested["root"] == udxf["nested_root"]
    # the outer graph must not leak into the nested view
    outer_only = {n["id"] for n in dag.compact()["nodes"]}
    assert not ({n["id"] for n in nested["nodes"]} & outer_only)


def test_format_compact_lineage_renders_udxf_and_nested_tree(udxf_expression):
    dag = extract_lineage_dag(udxf_expression)
    text = format_compact_lineage(dag)

    assert "UDXF[add_c] : 2→3 cols" in text
    # the nested input lineage hangs off the Flight node, marked with ↳
    udxf_line = next(i for i, line in enumerate(text.splitlines()) if "UDXF[" in line)
    nested_lines = text.splitlines()[udxf_line + 1 :]
    assert nested_lines and any("↳" in line for line in nested_lines)
    assert "InMemoryTable" in text


def test_resolve_accepts_hash_label_kind_and_predicate(udxf_expression):
    dag = extract_lineage_dag(udxf_expression)
    [udxf] = dag.boundaries(kind="flight_udxf")

    assert dag.resolve(udxf["id"]) == (udxf,)
    assert dag.resolve(udxf["node_hash"]) == (udxf,)
    assert dag.resolve("flight_udxf") == (udxf,)
    assert dag.resolve(lambda n: n["id"] == udxf["id"]) == (udxf,)
    assert dag.resolve("nope") == ()


def test_overlays_scaffold_is_empty_but_queryable(udxf_expression):
    dag = extract_lineage_dag(udxf_expression)
    [udxf] = dag.boundaries(kind="flight_udxf")

    assert dag.overlays == {}
    assert dag.available(udxf) == ()
    assert dag.expand(udxf["id"]) == {}

    with_overlay = attr_evolve(
        dag, overlays={"columns": {udxf["id"]: ["a"], "other": ["z"]}}
    )
    assert with_overlay.available(udxf) == ("columns",)
    assert with_overlay.expand(udxf["id"], "columns") == {
        "columns": {udxf["id"]: ["a"]}
    }


def test_lineage_round_trip_preserves_nested_scopes(udxf_expression):
    dag = extract_lineage_dag(udxf_expression)

    restored = LineageDAG.from_dict(dag.to_dict())

    assert restored.to_dict() == dag.to_dict()
    assert restored.version == LINEAGE_VERSION == 5
    [udxf] = restored.boundaries(kind="flight_udxf")
    assert restored.scope(udxf["id"])["nodes"]
    assert format_compact_lineage(restored) == format_compact_lineage(dag)


def test_lineage_is_stable_across_extractions(udxf_expression):
    first = extract_lineage_dag(udxf_expression)
    second = extract_lineage_dag(udxf_expression)
    assert first.to_dict() == second.to_dict()


def test_flight_expr_nested_lineage_over_multi_source_join(flight_expr_expression):
    """A Flight boundary whose input is a multi-source join: the outer view keeps
    the Flight node, the join lives in the nested scope."""
    dag = extract_lineage_dag(flight_expr_expression)

    [flight] = dag.boundaries(kind="flight_expr")
    assert flight["process_boundary"] is True
    assert set(flight["input_schema"]) == {"a", "b", "c"}
    assert set(flight["output_schema"]) == {"a", "b", "c"}
    assert flight["server_factory"]

    nested = dag.compact(scope=flight["id"])
    nested_kinds = {
        n["boundary_kind"] for n in nested["nodes"] if n.get("boundary_kind")
    }
    assert "join" in nested_kinds
    assert "engine_crossing" in nested_kinds
    assert {n["id"] for n in dag.compact()["nodes"]} == {dag.root, flight["id"]}

    text = format_compact_lineage(dag)
    assert "FlightExpr : 3→3 cols" in text
    assert "Join(" in text


def test_cache_and_pin_boundaries(tmp_path, parquet_dir):
    con = xo.connect()
    cache = ParquetCache.from_kwargs(source=con, relative_path=tmp_path)
    cached = (
        xo.deferred_read_parquet(parquet_dir / "awards_players.parquet", con=con)
        .filter(xo._.playerID == "bondto01")
        .cache(cache=cache)
    )

    dag = extract_lineage_dag(cached)
    assert dag.boundaries(kind="ingestion")
    [cache_node] = dag.boundaries(kind="cache")
    assert cache_node["cache_kind"] == "ParquetCache"
    assert "Cache[" in format_compact_lineage(dag)

    pinned_dag = extract_lineage_dag(cached.ls.pin(ensure_materialized=True))
    [pin_node] = pinned_dag.boundaries(kind="pin")

    assert pin_node["cache_key"]
    assert pin_node["cache_kind"] == "ParquetCache"
    assert not pinned_dag.boundaries(kind="cache")
    assert "Pin[" in format_compact_lineage(pinned_dag)


# ── per-kind boundary facts (XOR-363 ticket field table) ───────────────


def test_hashing_tag_kind_is_qualified_by_tag_value() -> None:
    """``tag:<value>`` per the taxonomy; ``base_kind`` strips the qualifier so
    registry lookups and kind queries keep working."""
    tagged = xo.memtable({"x": [1]}, name="sales").hashing_tag(tag="catalog-source")

    dag = extract_lineage_dag(tagged)
    [tag_node] = [n for n in dag.nodes if n["type"] == "HashingTag"]

    assert tag_node["boundary_kind"] == "tag:catalog-source"
    assert base_kind(tag_node["boundary_kind"]) == "tag"
    assert dag.capabilities(tag_node) == ("tag_metadata",)
    # both the qualified and the base form select it
    assert dag.boundaries(kind="tag:catalog-source") == (tag_node,)
    assert tag_node in dag.boundaries(kind="tag")
    assert dag.resolve("tag") == (tag_node,)
    assert "Tag[catalog-source]" in format_compact_lineage(dag)


def test_plain_tag_kind_is_unqualified() -> None:
    tagged = xo.memtable({"x": [1]}, name="sales").tag(tag="bsl")

    dag = extract_lineage_dag(tagged)
    [tag_node] = [n for n in dag.nodes if n["type"] == "Tag"]

    assert tag_node["boundary_kind"] == "tag"
    assert base_kind("tag") == "tag"
    assert base_kind(None) is None


def test_ingestion_carries_format_and_path(parquet_dir: Path) -> None:
    con = xo.connect()
    path = parquet_dir / "awards_players.parquet"
    expr = xo.deferred_read_parquet(path, con=con)

    dag = extract_lineage_dag(expr)
    [read] = dag.boundaries(kind="ingestion")

    assert read["format"] == "parquet"
    assert read["read_kind"] == "read_parquet"
    assert str(path) in str(read["path_or_uri"])
    assert read["backend"]


def test_read_kwargs_are_redacted() -> None:
    """The sidecar is committed next to the build: credentials must not travel."""
    assert _redact("password", "hunter2") == "***"
    assert _redact("aws_secret_key", "abc") == "***"
    assert _redact("API_KEY", "abc") == "***"
    assert _redact("uri", "postgres://user:pw@host:5432/db") == (
        "postgres://***@host:5432/db"
    )
    # non-credential values pass through untouched
    assert _redact("path", "/data/x.parquet") == "/data/x.parquet"
    assert _redact("uri", "s3://bucket/key.parquet") == "s3://bucket/key.parquet"
    assert _redact("n_rows", 10) == 10


def test_table_boundary_carries_namespace() -> None:
    """A namespaced backend (duckdb) fills database/catalog; a backend whose
    Namespace is empty (xorq) simply omits them."""
    con = xo.duckdb.connect()
    table = con.create_table("t_ns", xo.memtable({"a": [1]}, name="src").to_pyarrow())

    dag = extract_lineage_dag(table)
    [node] = dag.boundaries(kind="table")

    assert node["table_name"] == "t_ns"
    assert node["database"] == table.op().namespace.database
    assert node["catalog"] == table.op().namespace.catalog
    assert f"{node['backend']}:t_ns" in format_compact_lineage(dag)

    xorq_table = xo.connect().create_table(
        "t_no_ns", xo.memtable({"a": [1]}, name="src").to_pyarrow()
    )
    [plain] = extract_lineage_dag(xorq_table).boundaries(kind="table")
    assert plain["table_name"] == "t_no_ns"
    assert "database" not in plain and "catalog" not in plain


def test_udf_boundary_carries_name_and_signature() -> None:
    base = xo.memtable({"a": [1.0, 2.0]}, name="base")
    scaled = make_pandas_expr_udf(
        computed_kwargs_expr=base.a.sum(),
        fn=lambda computed, df: df.a * computed,
        schema=xo.schema({"a": "float64"}),
        return_type=dt.float64,
        name="scaled",
        post_process_fn=lambda x: x,
    )

    dag = extract_lineage_dag(base.mutate(out=scaled.on_expr(base)))
    [udf_node] = dag.boundaries(kind="udf")

    assert udf_node["udf_name"] == "scaled"
    assert udf_node["udf_signature"] == "inputs: [float64] -> output: float64"
    assert "UDF[scaled]" in format_compact_lineage(dag)


def test_join_boundary_summarises_predicates(multi_join_expression: Expr) -> None:
    dag = extract_lineage_dag(multi_join_expression)
    joins = dag.boundaries(kind="join")

    assert joins
    for join in joins:
        assert join["n_inputs"] >= 2
        summary = join["predicates_summary"]
        assert summary
        # column refs and operators only -- never a literal's value
        assert "==" in summary
        assert "Literal" not in summary


def test_engine_crossing_carries_both_ends() -> None:
    """The hop needs both ends: source is where the data lands, source_backend
    where it came from."""
    duck = xo.duckdb.connect()
    con = xo.connect()
    remote = duck.create_table("t_x", xo.memtable({"a": [1]}, name="src").to_pyarrow())

    dag = extract_lineage_dag(remote.into_backend(con, "crossed"))
    [crossing] = dag.boundaries(kind="engine_crossing")

    assert crossing["remote_name"] == "crossed"
    assert crossing["source_backend"] == duck.name
    assert crossing["backend"] == con.name
    assert f"RemoteTable[{duck.name} → {con.name}]" in format_compact_lineage(dag)


def test_engine_crossing_without_a_resolvable_origin_omits_it(
    multi_join_expression: Expr,
) -> None:
    """A crossing whose input bottoms out in a memtable has no origin backend to
    name; the field is omitted rather than guessed."""
    dag = extract_lineage_dag(multi_join_expression)
    crossings = dag.boundaries(kind="engine_crossing")

    assert crossings
    for crossing in crossings:
        assert crossing["remote_name"]
        assert crossing["backend"]
        assert "source_backend" not in crossing
    assert "RemoteTable[" not in format_compact_lineage(dag)


def test_engine_crossing_label_omits_a_same_backend_hop() -> None:
    """into_backend onto the expression's own backend has no hop to render."""
    con = xo.connect()
    t = con.create_table("t_same", xo.memtable({"a": [1]}, name="src").to_pyarrow())
    dag = extract_lineage_dag(t.into_backend(con, "same"))
    [crossing] = dag.boundaries(kind="engine_crossing")

    assert crossing["source_backend"] == crossing["backend"]
    text = format_compact_lineage(dag)
    assert "RemoteTable[" not in text
    assert f"→ {crossing['backend']}" in text


def test_flight_udxf_carries_required_schema_and_server_factory(
    udxf_expression: Expr,
) -> None:
    dag = extract_lineage_dag(udxf_expression)
    [node] = dag.boundaries(kind="flight_udxf")

    assert set(node["schema_in_required"]) == {"a", "b"}
    assert node["server_factory"]
    assert node["udxf_command"]
    assert "schema_in_required" in dag.capabilities(node)


def test_flight_udxf_stores_the_schema_diff(udxf_expression: Expr) -> None:
    """Open question #3 resolved in favour of the sidecar: the transition is
    stored, so external readers do not recompute it."""
    dag = extract_lineage_dag(udxf_expression)
    [node] = dag.boundaries(kind="flight_udxf")

    assert node["schema_diff"] == {
        "added": {"c": "int64"},
        "removed": [],
        "retyped": {},
        "renamed": {},
    }
    assert "(+c)" in format_compact_lineage(dag)


def test_schema_diff_reports_adds_drops_retypes_and_renames() -> None:
    assert schema_diff({"a": "int64"}, {"a": "int64", "b": "int64"}) == {
        "added": {"b": "int64"},
        "removed": [],
        "retyped": {},
        "renamed": {},
    }
    assert schema_diff({"a": "int64", "b": "int64"}, {"a": "int64"}) == {
        "added": {},
        "removed": ["b"],
        "retyped": {},
        "renamed": {},
    }
    assert schema_diff({"a": "int64"}, {"a": "float64"}) == {
        "added": {},
        "removed": [],
        "retyped": {"a": ["int64", "float64"]},
        "renamed": {},
    }
    # one drop + one add of the same dtype is the only rename we infer
    assert schema_diff({"a": "int64"}, {"b": "int64"}) == {
        "added": {},
        "removed": [],
        "retyped": {},
        "renamed": {"a": "b"},
    }
    # ambiguous (two drops, two adds) stays reported as adds plus drops
    ambiguous = schema_diff({"a": "int64", "b": "int64"}, {"c": "int64", "d": "int64"})
    assert ambiguous["renamed"] == {}
    assert set(ambiguous["added"]) == {"c", "d"}
    assert ambiguous["removed"] == ["a", "b"]
    # no delta, or nothing to compare against
    assert schema_diff({"a": "int64"}, {"a": "int64"}) is None
    assert schema_diff(None, {"a": "int64"}) is None
    assert schema_diff({"a": "int64"}, None) is None


def test_flight_expr_carries_the_wire_command(flight_expr_expression: Expr) -> None:
    """``flight_command`` must be the command the client actually exchanges on:
    the ``UnboundExprExchanger``'s, not a locally invented string."""
    dag = extract_lineage_dag(flight_expr_expression)
    [flight] = dag.boundaries(kind="flight_expr")

    node = to_node(flight_expr_expression)
    (flight_op,) = [
        n for n in (node, *gen_children_of(node)) if type(n).__name__ == "FlightExpr"
    ] or [None]
    expected = UnboundExprExchanger(flight_op.unbound_expr).command

    assert flight["flight_command"] == expected
    assert flight["flight_command"].startswith("execute-unbound-expr-")
    assert "flight_command" in dag.capabilities(flight)


def test_cache_boundary_carries_portable_path_and_key_prefix(
    tmp_path: Path, parquet_dir: Path
) -> None:
    """``cache_path`` is the storage's *relative* path: an absolute
    ``base_path``-resolved path would leak the developer's home dir into a
    committed sidecar and differ per machine."""
    con = xo.connect()
    cache = ParquetCache.from_kwargs(source=con, relative_path="xorq-cache")
    cached = (
        xo.deferred_read_parquet(parquet_dir / "awards_players.parquet", con=con)
        .filter(xo._.playerID == "bondto01")
        .cache(cache=cache)
    )

    dag = extract_lineage_dag(cached)
    [cache_node] = dag.boundaries(kind="cache")

    assert cache_node["cache_path"] == "xorq-cache"
    assert cache_node["cache_key_prefix"] == cache.strategy.key_prefix
    assert "cache_path" in dag.capabilities(cache_node)
    # the resolved cache dir (base_path / relative_path) must not travel
    assert str(cache.storage.path) not in str(cache_node)
    assert str(Path.home()) not in str(cache_node)


def test_source_cache_has_no_path() -> None:
    """A SourceCache lives in a backend, not on a path: its location is already
    the ``backend`` field."""
    con = xo.connect()
    cache = SourceCache.from_kwargs(source=con)
    cached = xo.memtable({"a": [1, 2]}, name="t_src").into_backend(con).cache(cache)

    dag = extract_lineage_dag(cached)
    [cache_node] = dag.boundaries(kind="cache")

    assert "cache_path" not in cache_node
    assert cache_node["cache_kind"] == "SourceCache"
    assert cache_node["cache_key_prefix"] == cache.strategy.key_prefix
    assert cache_node["backend"]


def test_new_boundary_fields_round_trip(
    udxf_expression: Expr, flight_expr_expression: Expr
) -> None:
    for expr, kind, fields in (
        (
            udxf_expression,
            "flight_udxf",
            ("schema_in_required", "schema_diff", "server_factory"),
        ),
        (flight_expr_expression, "flight_expr", ("flight_command", "server_factory")),
    ):
        dag = extract_lineage_dag(expr)
        restored = LineageDAG.from_dict(dag.to_dict())
        [before] = dag.boundaries(kind=kind)
        [after] = restored.boundaries(kind=kind)
        for name in fields:
            assert after[name] == before[name]
            assert after[name] is not None


def test_labels_carry_column_counts_and_a_backend_tag() -> None:
    """`<what> (<n> cols) [<backend>]`, per the ticket's target render. Kinds that
    already name the backend (`duckdb:orders`, `Read[..]`, `RemoteTable[a → b]`)
    do not repeat it; Flight kinds show their transition instead of one width."""
    duck = xo.duckdb.connect()
    con = xo.connect()
    customers = duck.create_table(
        "raw_customers",
        xo.memtable({"id": [1], "name": ["a"]}, name="c_src").to_pyarrow(),
    )
    orders = con.create_table(
        "raw_orders",
        xo.memtable({"id": [1], "amount": [1.0]}, name="o_src").to_pyarrow(),
    )
    enriched = _udxf(orders, con, "OrderEnricher", extra_col="score")
    expr = customers.into_backend(con, "customers_in").join(enriched, "id")

    text = format_compact_lineage(extract_lineage_dag(expr))

    # 4 cols: the join keeps both `id` columns plus name and amount
    assert f"Join(2 inputs) (4 cols) [{con.name}]" in text
    assert f"UDXF[OrderEnricher] : 2→3 cols [{con.name}]   (+score)" in text
    assert f"RemoteTable[{duck.name} → {con.name}] (2 cols)" in text
    assert f"{duck.name}:raw_customers (2 cols)" in text
    # the backend is named once per label, never twice
    for line in text.splitlines():
        assert line.count(con.name) <= 1 or "RemoteTable[" in line


def test_join_backend_is_its_left_input_not_the_remote_source() -> None:
    """Walking to the leaves would reach the *remote* side of an into_backend and
    make a single-backend join look multi-backend."""
    duck = xo.duckdb.connect()
    con = xo.connect()
    left = con.create_table(
        "left_t", xo.memtable({"id": [1]}, name="l_src").to_pyarrow()
    )
    right = duck.create_table(
        "right_t", xo.memtable({"id": [1]}, name="r_src").to_pyarrow()
    )
    expr = left.join(right.into_backend(con, "right_in"), "id")

    dag = extract_lineage_dag(expr)
    [join] = dag.boundaries(kind="join")

    assert join["backend"] == con.name
    assert {c["source_backend"] for c in dag.boundaries(kind="engine_crossing")} == {
        duck.name
    }


def test_cache_and_pin_labels_carry_no_column_count_when_schema_is_absent() -> None:
    """A node with no schema recorded (legacy sidecar) renders bare."""
    legacy = LineageDAG.from_dict(
        {
            "nodes": [
                {
                    "id": "0",
                    "type": "CachedNode",
                    "label": "CachedNode",
                    "is_boundary": True,
                    "boundary_kind": "cache",
                    "cache_kind": "ParquetCache",
                }
            ],
            "edges": [],
            "root": "0",
        }
    )

    assert format_compact_lineage(legacy) == "Cache[ParquetCache]"


def test_scope_of_a_single_node_nested_lineage_keeps_its_root() -> None:
    """A Flight whose input is a bare table has a nested lineage of one node and
    zero edges: deriving the scope's ids from edges alone dropped that node while
    `root` still pointed at it."""
    con = xo.connect()
    table = con.create_table(
        "t_bare", xo.memtable({"a": [1, 2]}, name="src").to_pyarrow()
    )

    dag = extract_lineage_dag(_udxf(table, con, "add_c"))
    [udxf] = dag.boundaries(kind="flight_udxf")
    nested = dag.scope(udxf["id"])

    assert nested["edges"] == ()
    assert nested["root"] == udxf["nested_root"]
    assert [n["id"] for n in nested["nodes"]] == [nested["root"]]
    # and the derived compact view agrees with the raw scope view
    assert {n["id"] for n in dag.compact(scope=udxf["id"])["nodes"]} == {nested["root"]}


def test_compact_lineage_rows_split_glyphs_label_kind_and_via(
    udxf_expression: Expr,
) -> None:
    """The rows carry each piece separately so a renderer can style them; their
    concatenation is exactly the plain-text tree."""
    dag = extract_lineage_dag(udxf_expression)
    rows = compact_lineage_rows(dag)

    assert "\n".join(row.text for row in rows) == format_compact_lineage(dag)
    assert rows[0].prefix == "" and rows[0].via == ()
    assert all(set(row.prefix) <= set("│├└─ ") for row in rows)
    assert all("via [" not in row.label for row in rows)

    [udxf_row] = [r for r in rows if r.kind == "flight_udxf"]
    assert udxf_row.label.startswith("UDXF[add_c]")
    # every kind on a row is a base kind, ready for a style lookup; a
    # non-boundary root (Sort here) carries None
    assert all(row.kind == base_kind(row.kind) for row in rows)
    assert rows[0].kind is None


def test_compact_lineage_rows_carry_via_off_the_label(
    multi_join_expression: Expr,
) -> None:
    """A collapsed run is a row field, not text baked into the label, so a
    renderer can dim it separately."""
    rows = compact_lineage_rows(extract_lineage_dag(multi_join_expression))

    via_rows = [r for r in rows if r.via]
    assert via_rows
    for row in via_rows:
        assert all(isinstance(t, str) for t in row.via)
        assert row.via_suffix.startswith("   via [")
        assert row.text == row.prefix + row.label + row.via_suffix


def test_compact_lineage_rooted_at_a_node_is_the_subtree_feeding_it(
    udxf_expression: Expr,
) -> None:
    """`root=` renders one node's upstream instead of the whole expression, and
    reaches a node that lives only inside a Flight's nested scope."""
    dag = extract_lineage_dag(udxf_expression)
    [udxf] = dag.boundaries(kind="flight_udxf")

    subtree = format_compact_lineage(dag, root=udxf["id"])

    assert subtree.splitlines()[0].startswith("UDXF[add_c]")
    assert "↳ " in subtree
    # the outer graph above the UDXF is excluded
    full = format_compact_lineage(dag)
    assert subtree != full
    assert len(subtree.splitlines()) < len(full.splitlines())

    # a node that lives only in the nested scope roots its own subtree, rendered
    # from that scope's view rather than the root graph's
    nested_root = udxf["nested_root"]
    nested = format_compact_lineage(dag, root=nested_root)
    assert nested.splitlines()[0] == compact_node_label(dag.by_id[nested_root])
    assert "InMemoryTable" in nested
    assert all(line.lstrip("│└├─ ↳") in subtree for line in nested.splitlines())

    assert compact_lineage_rows(dag, root=udxf["id"])[0].kind == "flight_udxf"


def test_compact_lineage_rows_carry_the_node_they_render(
    udxf_expression: Expr,
) -> None:
    """A row names its graph node, so a caller that lets the user point at a line
    can address the node behind it (the TUI's fold keys)."""
    dag = extract_lineage_dag(udxf_expression)
    rows = compact_lineage_rows(dag)

    assert rows[0].node_id == dag.root
    assert all(row.node_id in dag.by_id for row in rows)
    [udxf_row] = [r for r in rows if r.kind == "flight_udxf"]
    assert udxf_row.node_id == dag.boundaries(kind="flight_udxf")[0]["id"]
    # a column tree has no lineage node to name
    assert all(
        row.node_id is None
        for column_tree in build_column_trees(udxf_expression).values()
        for row in build_tree(column_tree).rows()
    )


def test_expand_columns_lists_a_nodes_fields_under_it(
    multi_join_expression: Expr,
) -> None:
    """Expanding a node means showing what flows through it: one row per column,
    tagged so a renderer can style them apart, and only under that node."""
    dag = extract_lineage_dag(multi_join_expression)
    compact = compact_lineage_rows(dag)
    target = compact[0].node_id
    schema = dag.by_id[target]["schema"]
    assert schema

    expanded = compact_lineage_rows(dag, expand_columns=target)

    columns = [r for r in expanded if r.kind == COLUMN_KIND]
    assert len(columns) == len(schema)
    # every column reads as `name  dtype`, and belongs to the node it expanded
    for (name, dtype), row in zip(schema.items(), columns):
        assert row.label.split() == [name, str(dtype)]
        assert row.node_id == target
    # the graph itself is untouched: same nodes, same collapsed runs
    assert [r.node_id for r in expanded if r.kind != COLUMN_KIND] == [
        r.node_id for r in compact
    ]
    assert [r.via for r in expanded if r.kind != COLUMN_KIND] == [
        r.via for r in compact
    ]
    # a string and a set of ids are the same request
    assert compact_lineage_rows(dag, expand_columns={target}) == expanded


def test_expand_columns_of_a_flight_boundary_shows_both_sides(
    udxf_expression: Expr,
) -> None:
    """A Flight boundary is the one kind whose schema changes across it, so its
    columns are drawn per side and the stored diff marks what it added."""
    dag = extract_lineage_dag(udxf_expression)
    [udxf] = dag.boundaries(kind="flight_udxf")

    rows = compact_lineage_rows(dag, expand_columns=udxf["id"])

    columns = [r.label for r in rows if r.kind == COLUMN_KIND]
    assert columns
    assert any(label.startswith("in ") for label in columns)
    assert any(label.startswith("out ") for label in columns)
    # the udxf appends one column, which the stored schema_diff calls added
    added = tuple(udxf["schema_diff"]["added"])
    assert added
    assert any(label.startswith(f"out + {added[0]}") for label in columns)


def test_expand_columns_of_a_node_without_a_schema_adds_nothing(
    multi_join_expression: Expr,
) -> None:
    """Not every stored node carries a schema (a Field, a Literal): there is
    nothing to expand there, and asking is not an error."""
    dag = extract_lineage_dag(multi_join_expression)
    schemaless = [nid for nid, node in dag.by_id.items() if not node_columns(node)]
    assert schemaless

    assert compact_lineage_rows(
        dag, expand_columns=frozenset(schemaless)
    ) == compact_lineage_rows(dag)


def test_compact_lineage_rooted_at_an_unknown_node_is_empty(
    udxf_expression: Expr,
) -> None:
    assert format_compact_lineage(
        extract_lineage_dag(udxf_expression), root="@nope"
    ) == ("(empty)")


def test_mermaid_lineage_is_a_flowchart_of_the_compact_graph(
    udxf_expression: Expr,
) -> None:
    """Same views as the text tree, emitted as mermaid: downstream edges, a
    subgraph per Flight scope, one classDef per boundary kind."""
    dag = extract_lineage_dag(udxf_expression)
    [udxf] = dag.boundaries(kind="flight_udxf")

    diagram = format_mermaid_lineage(dag)
    lines = diagram.splitlines()

    assert lines[0] == "flowchart TD"
    # ids are mermaid-safe: no '@'
    assert "@" not in diagram
    assert f'{_mermaid_id(udxf["id"])}["UDXF[add_c]' in diagram
    # the nested input lineage is a subgraph, per its stored scope
    stripped = [line.strip() for line in lines]
    assert (
        f'subgraph {_mermaid_id(udxf["id"])}_scope["input of UDXF[add_c]"]' in stripped
    )
    assert "end" in stripped
    # kinds carry a class, and every classed node was declared
    assert any(line.startswith("  classDef flight_udxf ") for line in lines)
    for line in lines:
        if line.startswith("  class "):
            for member in line.split()[1].split(","):
                assert f"{member}[" in diagram


def test_mermaid_lineage_edges_point_downstream(udxf_expression: Expr) -> None:
    """The stored edges are depends-on; the diagram reverses them so `TD` reads
    sources-to-output."""
    dag = extract_lineage_dag(udxf_expression)
    diagram = format_mermaid_lineage(dag)

    root = _mermaid_id(dag.root)
    arrows = [line.strip() for line in diagram.splitlines() if "-->" in line]
    assert arrows
    # nothing flows out of the final expression; something flows into it
    assert not any(line.startswith(f"{root} -->") for line in arrows)
    assert any(line.endswith(f"> {root}") for line in arrows)
    # a collapsed run keeps its `via` as the edge label
    if any(e["via"] for e in dag.compact()["edges"]):
        assert any("|via " in line for line in arrows)


_STABILITY_SCRIPT = """
import hashlib, json, sys
from xorq.common.utils.lineage_utils import LineageDAG, format_mermaid_lineage

dag = LineageDAG.from_dict(json.load(sys.stdin))
for kwargs in ({}, {"raw": True}, {"expand_columns": "@cache"}):
    print(hashlib.md5(format_mermaid_lineage(dag, **kwargs).encode()).hexdigest())
"""


def _stability_dag() -> dict:
    """A graph with a run of non-boundary ops between two boundaries, so the
    compact, raw and expand_columns renders all differ."""
    nodes = [
        {
            "id": "@join",
            "type": "JoinChain",
            "is_boundary": True,
            "boundary_kind": "join",
            "n_inputs": 2,
        },
        {
            "id": "@cache",
            "type": "CachedNode",
            "is_boundary": True,
            "boundary_kind": "cache",
            "cache_kind": "ParquetCache",
        },
        {
            "id": "@table",
            "type": "DatabaseTable",
            "is_boundary": True,
            "boundary_kind": "table",
            "table_name": "t",
        },
    ] + [
        {"id": f"@field_{i}", "type": "Field", "label": f"Field:c{i}"} for i in range(8)
    ]
    edges = [
        {"from": "@join", "to": f"@field_{i}", "scope": ROOT_SCOPE} for i in range(8)
    ]
    edges += [
        {"from": f"@field_{i}", "to": "@cache", "scope": ROOT_SCOPE} for i in range(8)
    ]
    edges += [{"from": "@cache", "to": "@table", "scope": ROOT_SCOPE}]
    return {"version": 2, "root": "@join", "nodes": nodes, "edges": edges}


@pytest.mark.parametrize(
    "index",
    (
        pytest.param(0, id="compact"),
        pytest.param(1, id="raw"),
        pytest.param(2, id="expand_columns"),
    ),
)
def test_mermaid_lineage_is_byte_stable_across_processes(
    index: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A diagram pasted into docs must not churn between runs. Set iteration order
    is only stable *within* a process, so this has to fork rather than render
    twice in-process."""
    payload = json.dumps(_stability_dag())
    digests = set()
    for seed in (1, 2, 3, 4):
        monkeypatch.setenv("PYTHONHASHSEED", str(seed))
        result = subprocess.run(
            [sys.executable, "-c", _STABILITY_SCRIPT],
            input=payload,
            capture_output=True,
            text=True,
            check=True,
        )
        digests.add(result.stdout.splitlines()[index])
    assert len(digests) == 1, digests


def test_mermaid_lineage_is_byte_stable(udxf_expression: Expr) -> None:
    """Node order comes from a BFS, not set iteration: a diagram pasted into docs
    must not churn between processes."""
    dag = extract_lineage_dag(udxf_expression)
    assert format_mermaid_lineage(dag) == format_mermaid_lineage(
        LineageDAG.from_dict(dag.to_dict())
    )


def test_mermaid_lineage_rooted_at_a_node_and_of_nothing(
    udxf_expression: Expr,
) -> None:
    dag = extract_lineage_dag(udxf_expression)
    [udxf] = dag.boundaries(kind="flight_udxf")

    subtree = format_mermaid_lineage(dag, root=udxf["id"])

    assert subtree.splitlines()[0] == "flowchart TD"
    assert _mermaid_id(udxf["id"]) in subtree
    assert _mermaid_id(dag.root) not in subtree
    assert "(empty)" in format_mermaid_lineage(dag, root="@nope")


def test_mermaid_raw_draws_the_stored_graph(udxf_expression: Expr) -> None:
    """`raw=True` renders `dag.scope()` -- the stored graph -- instead of the
    compact one, so the runs folded into `via` become real nodes."""
    dag = extract_lineage_dag(udxf_expression)

    compact = format_mermaid_lineage(dag)
    expanded = format_mermaid_lineage(dag, raw=True)

    def declared(diagram: str) -> set[str]:
        return {
            line.strip().split("[", 1)[0]
            for line in diagram.splitlines()
            if "[" in line and not line.strip().startswith(("subgraph", "class"))
        }

    assert declared(compact) < declared(expanded)
    assert len(declared(expanded)) == len(dag.nodes)
    # nothing is collapsed any more, so no edge carries a `via` label
    assert "|via " not in expanded
    assert "classDef unknown " in expanded
    # nested Flight scopes are expanded too, not just the outer graph
    [udxf] = dag.boundaries(kind="flight_udxf")
    nested_ids = {n["id"] for n in dag.scope(udxf["id"])["nodes"]}
    assert len(nested_ids) > 1
    for nid in nested_ids:
        assert _mermaid_id(nid) in expanded


def test_mermaid_expand_columns_lists_them_inside_the_node(
    multi_join_expression: Expr,
) -> None:
    """Expanding in a diagram puts the columns inside the node, so the graph keeps
    its shape: same nodes, same edges, one label grown."""
    dag = extract_lineage_dag(multi_join_expression)
    [crossing, *_] = dag.boundaries(kind="engine_crossing")

    compact = format_mermaid_lineage(dag)
    expanded = format_mermaid_lineage(dag, expand_columns=crossing["id"])

    def structure(diagram: str) -> list[str]:
        return [
            line.strip().split("[", 1)[0] if "[" in line else line.strip()
            for line in diagram.splitlines()
        ]

    assert structure(compact) == structure(expanded)
    [label] = [
        line
        for line in expanded.splitlines()
        if _mermaid_id(crossing["id"]) + "[" in line
    ]
    for name in dag.by_id[crossing["id"]]["schema"]:
        assert name in label
    assert "<br/>" in label


def test_mermaid_expand_columns_accepts_several_nodes(
    multi_join_expression: Expr,
) -> None:
    dag = extract_lineage_dag(multi_join_expression)
    crossings = tuple(n["id"] for n in dag.boundaries(kind="engine_crossing"))
    assert len(crossings) > 1

    one = format_mermaid_lineage(dag, expand_columns=crossings[:1])
    several = format_mermaid_lineage(dag, expand_columns=crossings)

    assert several != one
    for nid in crossings:
        [label] = [
            line for line in several.splitlines() if _mermaid_id(nid) + "[" in line
        ]
        assert "<br/>" in label


def test_mermaid_label_escaping() -> None:
    """A label reaching mermaid must not break out of its quoted node."""
    assert _mermaid_text('a "b" <c> & d') == "a &quot;b&quot; &lt;c&gt; &amp; d"


def test_compact_lineage_rows_of_an_empty_dag() -> None:
    assert compact_lineage_rows(LineageDAG(nodes=(), edges=(), root="")) == ()


def test_compact_of_unknown_scope_is_empty() -> None:
    """A scope with no recorded nested_root degrades to an empty view."""
    dag = LineageDAG.from_dict(
        {"nodes": [{"id": "0", "type": "Filter"}], "edges": [], "root": "0"}
    )
    view = dag.compact(scope="@no_such_flight")
    assert view == {"nodes": (), "edges": (), "root": None, "scope": "@no_such_flight"}


def test_deep_value_chain_extracts_lineage() -> None:
    # lineage only: compiling this chain to SQL recurses inside sqlglot 23.x,
    # which renders nested binary ops recursively, whatever lineage does
    t = xo.memtable({"a": [1, 2]}, name="t")
    x = t.a
    for _ in range(300):
        x = x + 1
    e = t.select(b=x)

    dag = extract_lineage_dag(e)

    assert dag.by_id[dag.root]["type"] == "Project"
    assert sum(n["type"] == "Add" for n in dag.nodes) == 300


def test_lineage_survives_a_node_yaml_cannot_serialize() -> None:
    # con.sql's result carries a backend with no yaml rule; the structural
    # fallback keeps lineage extraction working, as it must never break a build
    con = xo.connect()
    con.create_table("t", pd.DataFrame({"a": [1]}))
    assert extract_lineage_dag(con.sql("select a from t")).nodes


def test_lineage_hashes_a_chain_past_the_recursion_limit_as_expr_yaml_does() -> None:
    # 250 ops: hashing the root before its inputs recursed past the limit
    # and the uncached retry made it exponential
    t = xo.memtable({"a": [1]}, name="t")
    for i in range(250):
        t = t.filter(t.a > -i)
    yaml_dict = YamlExpressionTranslator.to_yaml(t)
    root_ref = yaml_dict["expression"]["node_ref"]
    expected = yaml_dict["definitions"]["nodes"][root_ref]["node_hash"]
    with SnapshotStrategy().normalization_context(t):
        assert make_node_hasher()(t.op()) == expected


def test_lineage_falls_back_on_a_chain_past_the_recursion_limit() -> None:
    # con.sql's backend has no yaml rule, so every relation above it takes
    # the structural fallback, which must not recurse once per op either
    con = xo.connect()
    con.create_table("t", pd.DataFrame({"a": [1]}))
    expr = con.sql("select a from t")
    for i in range(250):
        expr = expr.filter(expr.a > -i)
    assert extract_lineage_dag(expr).nodes


def test_lineage_of_a_node_yaml_cannot_serialize_is_the_same_on_two_connections() -> (
    None
):
    # the structural fallback keys a backend on its profile, not its address
    first, second = (
        extract_lineage_dag(xo.connect().sql("select 1 as a")) for _ in range(2)
    )
    assert first.nodes == second.nodes


def test_lineage_keeps_apart_queries_on_two_sqlite_connections() -> None:
    # two sqlite sessions share a config but not their tables
    con = xo.connect()
    first, second = (
        xo.sqlite.connect().sql("select 1 as a").into_backend(con, name)
        for name in ("x", "y")
    )
    dag = extract_lineage_dag(first.union(second))
    assert sum(n["type"] == "SQLQueryResult" for n in dag.nodes) == 2


@pytest.mark.parametrize(
    "database,kwargs",
    [
        (None, {}),
        ("", {}),
        (":memory:", {}),
        (Path(":memory:"), {}),
        ("t.db", {}),
        ("file::memory:", {}),
        ("file::memory:", {"uri": True}),
        ("file:m?mode=memory", {}),
        ("file:m?mode=memory", {"uri": True}),
        ("file:", {"uri": True}),
        ("file:t.db", {"uri": True}),
        ("file:t.db?mode=rwc", {"uri": True}),
    ],
)
def test_in_memory_sqlite_is_read_from_the_profile_as_the_backend_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, database, kwargs
) -> None:
    # a relative file must land in tmp_path, not the checkout
    monkeypatch.chdir(tmp_path)
    con = xo.sqlite.connect(*(() if database is None else (database,)), **kwargs)
    assert is_in_memory_sqlite(con._profile) == con.is_in_memory()


@pytest.mark.parametrize("reads_uris", [True, False])
def test_in_memory_sqlite_follows_whether_the_library_reads_uris_unasked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads_uris: bool
) -> None:
    # both kinds of sqlite build, whichever one this machine has; a build that
    # reads no URI opens "file::memory:" as a file, so in tmp_path
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        session_utils, "_sqlite_reads_uris_by_default", lambda: reads_uris
    )
    unasked, asked = (
        xo.sqlite.connect("file::memory:", **kwargs)._profile
        for kwargs in ({}, {"uri": True})
    )
    assert is_in_memory_sqlite(unasked) is reads_uris
    assert is_in_memory_sqlite(asked)


def test_in_memory_sqlite_check_leaves_a_lazy_backend_unconnected() -> None:
    lazy = xo.sqlite.connect()._profile.get_con(lazy=True)
    assert is_in_memory_sqlite(lazy._profile)
    assert not lazy.is_connected


def test_lineage_of_a_query_on_one_sqlite_file_is_the_same_on_two_connections(
    tmp_path: Path,
) -> None:
    # a node_hash leaves out the process-local profile idx, so the structural
    # fallback must too
    path = tmp_path / "t.db"
    xo.sqlite.connect(str(path)).create_table("t", pd.DataFrame({"a": [1]}))
    first, second = (
        extract_lineage_dag(xo.sqlite.connect(str(path)).sql("select a from t"))
        for _ in range(2)
    )
    assert first.nodes[-1]["node_hash"] == second.nodes[-1]["node_hash"]


def test_lineage_keeps_apart_one_query_on_two_sqlite_files(tmp_path: Path) -> None:
    # the profile's content names the file, so two files stay two sources
    first, second = (
        extract_lineage_dag(
            xo.sqlite.connect(str(tmp_path / name)).sql("select 1 as a")
        )
        for name in ("x.db", "y.db")
    )
    assert first.nodes[-1]["node_hash"] != second.nodes[-1]["node_hash"]


def test_a_sidecar_written_before_node_hash_resolves_by_its_old_key() -> None:
    t = xo.table({"a": "int64"}, name="t")
    raw = extract_lineage_dag(t.filter(t.a > 1)).to_dict()
    old_nodes = [
        {
            ("snapshot_hash" if key == "node_hash" else key): value
            for key, value in n.items()
        }
        for n in raw["nodes"]
    ]
    old = LineageDAG.from_dict(raw | {"nodes": old_nodes, "version": 2})
    handle = old_nodes[0]["snapshot_hash"]
    assert [n["id"] for n in old.resolve(handle)] == [old_nodes[0]["id"]]


# ── generated table names: left out of an ingestion leaf's label ─────────────


@pytest.mark.parametrize(
    ("name", "generated"),
    [
        # ibis' gen_name: ibis_<namespace>_<26-char base32 uid>
        # (fresh per process, so the id is fixed: xdist workers must collect the
        # same test ids)
        pytest.param(ibis_util.gen_name("pandas_memtable"), True, id="ibis-gen-name"),
        # xorq's rbr placeholder name, truncated to a 14-char uid
        pytest.param(xrel.gen_name(), True, id="rbr-placeholder-gen-name"),
        # as a build stores one: the uid swapped for a 32-hex content token
        ("ibis_pandas_memtable_4f36471d3ca47215d5d127d922268234", True),
        # names a user gave, even under the ibis_ prefix
        ("ibis_orders", False),
        ("ibis_orders_2024", False),
        ("ibis_raw_customer_orders_2024", False),
        ("ibis_x_customer_transactions", False),
        # 35 characters and a lowercase tail, like a truncated placeholder
        pytest.param(
            "ibis_customer_transactions_by_month", False, id="user-name-35-chars"
        ),
        ("people", False),
        (None, False),
    ],
)
def test_is_generated_name(name, generated) -> None:
    assert is_generated_name(name) is generated


@pytest.mark.parametrize(
    ("table_name", "label"),
    [
        ("ibis_orders", "Read[duckdb] ibis_orders"),
        ("raw_customers", "Read[duckdb] raw_customers"),
        (
            "ibis_pandas_memtable_4f36471d3ca47215d5d127d922268234",
            "Read[duckdb]",
        ),
    ],
)
def test_ingestion_label_keeps_a_given_name_and_drops_a_generated_one(
    table_name, label
) -> None:
    node = {"boundary_kind": "ingestion", "backend": "duckdb", "table_name": table_name}
    assert compact_node_label(node) == label
