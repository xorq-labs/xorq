from __future__ import annotations

import copy
import pickle
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import yaml12
from toolz import identity

import xorq.api as xo
import xorq.common.utils.graph_utils as graph_utils
import xorq.expr.datatypes as dt
import xorq.ibis_yaml.common as ibis_yaml_common
import xorq.ibis_yaml.translate as ibis_yaml_translate
import xorq.ibis_yaml.udf as ibis_yaml_udf
import xorq.vendor.ibis.expr.operations as ops
from xorq.caching import ParquetCache
from xorq.caching.strategy import SnapshotStrategy
from xorq.common.utils.content_hash import content_hash
from xorq.common.utils.lineage_utils import extract_lineage_dag
from xorq.common.utils.node_utils import compute_expr_hash, walk_nodes
from xorq.expr import api, udf
from xorq.expr.relations import (
    CacheTag,
    FlightExpr,
    FlightUDXF,
    HashingTag,
    Read,
    RemoteTable,
    Tag,
    flight_expr,
)
from xorq.flight.exchanger import AbstractExchanger
from xorq.ibis_yaml.common import TranslationContext, node_token, tuplify
from xorq.ibis_yaml.compiler import (
    YamlExpressionTranslator,
    build_expr,
    load_expr,
    normalize_profiles,
)
from xorq.ibis_yaml.utils import (
    GeneratedName,
    LocalCounter,
    OrdinalName,
    Pickled,
    ProfileName,
)
from xorq.vendor import ibis
from xorq.vendor.ibis.backends.profiles import Profile
from xorq.vendor.ibis.expr.schema import Schema


def _yaml_node_hashes(expr: ibis.Expr) -> set[str]:
    """The set of ``node_hash`` values ibis_yaml writes into expr.yaml."""
    yaml_dict = YamlExpressionTranslator().to_yaml(expr)
    return {
        node["node_hash"]
        for node in yaml_dict["definitions"]["nodes"].values()
        if "node_hash" in node
    }


@pytest.fixture
def t() -> ibis.Expr:
    return ibis.table({"a": "int64", "b": "string"}, name="test_table")


# --- golden identity + ibis_yaml wiring --------------------------------------
#
# Golden byte values, NOT `content_hash(node) in yaml_hashes`: the latter is
# tautological, since content_hash reads back the node_hash register_node
# writes (both sides are the same computation, so it passes for any
# implementation). Hardcoding the expected hash pins the actual bytes -- a
# change to the identity fails here even if lineage changes in lockstep -- and
# asserting the same value appears in expr.yaml proves the two still agree.
# Nodes here are filesystem-independent so the golden values are stable across
# machines (Read embeds an absolute path; it is covered structurally below).


@pytest.mark.parametrize(
    ("build", "node_type", "expected"),
    [
        pytest.param(
            lambda t: t.tag("v1", extra="x"),
            Tag,
            {"28d970d6998ff0f2e0160ccb9717fda1"},
            id="tag",
        ),
        pytest.param(
            lambda t: t.hashing_tag("v1"),
            HashingTag,
            {"a997a7755cec40a2d41537944d4de3c7"},
            id="hashing_tag",
        ),
        pytest.param(
            lambda t: t.filter(t.a > 1),
            ops.Filter,
            {"3e9f748c1927df6b8049082eae74e618"},
            id="filter-default",
        ),
        pytest.param(
            # unnamed: the generated uid name is left out of the hash
            lambda t: xo.memtable(pd.DataFrame({"a": [1, 2]})),
            ops.InMemoryTable,
            {"eda699ab2ecdceb288800cf13f52524d"},
            id="unnamed-memtable",
        ),
    ],
)
def test_golden_hash_matches_and_is_serialized(
    t: ibis.Expr, build: Any, node_type: Any, expected: set[str]
) -> None:
    expr = build(t)
    nodes = list(walk_nodes(node_type, expr))
    assert nodes
    assert {content_hash(node) for node in nodes} == expected
    # ibis_yaml must emit the same bytes (proves the serializer is wired here).
    assert expected <= _yaml_node_hashes(expr)


def test_golden_join_reference_hash_and_is_serialized() -> None:
    t1 = ibis.table({"a": "int64", "k": "int64"}, name="t1")
    t2 = ibis.table({"b": "int64", "k": "int64"}, name="t2")
    expr = t1.join(t2, [("k", "k")])
    expected = {
        "8d9b6bf7a7c9e19197a4da1c2595614c",
        "fe28c676e1d7f1051f32de123215e185",
    }
    nodes = list(walk_nodes(ops.JoinReference, expr))
    assert {content_hash(node) for node in nodes} == expected
    assert expected <= _yaml_node_hashes(expr)


def test_read_hash_is_serialized(tmp_path: Path) -> None:
    """Read hash embeds an absolute path, so pin it structurally, not by value."""
    path = tmp_path / "x.parquet"
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(path)
    con = xo.connect()
    expr = xo.deferred_read_parquet(path, con, table_name="x").filter(lambda t: t.a > 1)
    (read,) = walk_nodes(Read, expr)
    assert content_hash(read) in _yaml_node_hashes(expr)


# --- per-branch contract -----------------------------------------------------


def test_schema_hashes_directly(t: ibis.Expr) -> None:
    schema = t.op().schema
    assert isinstance(schema, Schema)
    # Schema has no to_expr(); it is hashed directly to a stable golden value.
    assert content_hash(schema) == "91bef2a71ad5c557d2712bfe058463c9"
    # A different schema must hash differently (guards against a constant hash).
    other = ibis.table({"a": "int64", "b": "float64"}, name="test_table").op().schema
    assert content_hash(schema) != content_hash(other)


def test_plain_tag_and_hashing_tag_hash_differently(t: ibis.Expr) -> None:
    """A plain Tag and a HashingTag over the same parent are distinct nodes."""
    plain = t.tag("v1").op()
    hashing = t.hashing_tag("v1").op()
    assert content_hash(plain) != content_hash(hashing)


def test_tag_metadata_changes_hash(t: ibis.Expr) -> None:
    assert content_hash(t.tag("v1").op()) != content_hash(t.tag("v2").op())


def test_read_name_distinguishes_identical_content(tmp_path: Path) -> None:
    """Two Reads with identical content but different names hash differently."""
    path = tmp_path / "x.parquet"
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(path)
    con = xo.connect()
    (r1,) = walk_nodes(Read, xo.deferred_read_parquet(path, con, table_name="one"))
    (r2,) = walk_nodes(Read, xo.deferred_read_parquet(path, con, table_name="two"))
    assert content_hash(r1) != content_hash(r2)


def test_content_hash_is_deterministic(t: ibis.Expr) -> None:
    expr = t.filter(t.a > 1)
    node = expr.op()
    assert content_hash(node) == content_hash(node)


def _filter_chain(n: int) -> ibis.Expr:
    t = ibis.table({"a": "int64", "k": "int64"}, name="t")
    for i in range(n):
        t = t.filter(t.a > i)
    return t


def test_a_plain_tag_does_not_change_its_parents_hash(t: ibis.Expr) -> None:
    tagged = t.tag("v1")
    assert content_hash(tagged.filter(tagged.a > 1).op()) == content_hash(
        t.filter(t.a > 1).op()
    )
    hashing = t.hashing_tag("v1")
    assert content_hash(hashing.filter(hashing.a > 1).op()) != content_hash(
        t.filter(t.a > 1).op()
    )


def test_a_union_of_tagged_and_untagged_twins_keeps_its_tag(t: ibis.Expr) -> None:
    # sharing one ref, the first-registered twin won and the Tag was lost
    tagged = t.tag("v1")
    expr = t.filter(t.a > 1).union(tagged.filter(tagged.a > 1))
    loaded = YamlExpressionTranslator.from_yaml(YamlExpressionTranslator.to_yaml(expr))
    assert len(list(walk_nodes(Tag, loaded))) == 1


def test_an_inline_relation_over_a_deep_value_expression_hashes(t: ibis.Expr) -> None:
    # Sort is serialized inline, not registered
    x = t.a
    for _ in range(400):
        x = x + 1
    assert content_hash(t.order_by(x).op()) != content_hash(t.order_by(x + 1).op())


def test_content_hash_compiles_no_sql(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("content_hash must not compile SQL")

    monkeypatch.setattr(api, "to_sql", refuse)
    expr = _filter_chain(20)
    assert all(content_hash(node) for node in walk_nodes(ops.Relation, expr))


def test_shared_context_agrees_with_standalone_calls() -> None:
    expr = _filter_chain(12)
    context = TranslationContext()
    with SnapshotStrategy().normalization_context(expr):
        assert all(
            content_hash(node, context) == content_hash(node)
            for node in walk_nodes(ops.Relation, expr)
        )


def test_a_remote_table_hashes_the_same_alone_and_in_a_shared_context() -> None:
    source = xo.connect().create_table("s", pd.DataFrame({"a": [1, 2]}), temp=True)
    remote = source.filter(source.a > 0).into_backend(xo.connect())
    expr = remote.filter(remote.a > 1)
    context = TranslationContext()
    with SnapshotStrategy().normalization_context(expr):
        shared = {
            node: content_hash(node, context) for node in walk_nodes(ops.Relation, expr)
        }
    (remote_node,) = walk_nodes(RemoteTable, expr)
    assert content_hash(remote_node) == shared[remote_node]


def test_any_node_can_be_hashed_first() -> None:
    # a JoinLink is serialized inline, not registered; it hashes like any node
    con = xo.connect()
    t = con.create_table("t", pd.DataFrame({"x": [1.0]}))
    u = con.create_table("u", pd.DataFrame({"x": [1.0]}))
    link = next(iter(t.join(u, "x").op().rest))
    assert content_hash(link) == content_hash(link)


def test_cache_tag_hashes_the_same_for_expr_and_node_payloads(tmp_path: Path) -> None:
    con = xo.connect()
    t = con.create_table("t", pd.DataFrame({"a": [1]}))
    cache = ParquetCache.from_kwargs(relative_path=tmp_path, source=con)
    as_expr = CacheTag(schema=t.schema(), parent=t.op(), uncached=t, cache=cache)
    as_node = CacheTag(schema=t.schema(), parent=t.op(), uncached=t.op(), cache=cache)
    assert content_hash(as_expr) == content_hash(as_node)


def test_scalars_without_a_dasher_rule_hash(t: ibis.Expr) -> None:
    dated = ibis.table({"d": "date"}, name="d")
    march = dated.filter(dated.d > ibis.date(2020, 3, 1)).op()
    april = dated.filter(dated.d > ibis.date(2020, 4, 1)).op()
    assert content_hash(march) != content_hash(april)
    by_day = dated.mutate(w=dated.d.truncate("D")).op()
    by_month = dated.mutate(w=dated.d.truncate("M")).op()
    assert content_hash(by_day) != content_hash(by_month)


def test_expr_scalar_udf_hashes_its_computed_input() -> None:
    base = xo.memtable(pd.DataFrame({"x": [1.0, 2.0]}), name="base")

    def pipeline(values: list[float]) -> ibis.Expr:
        other = xo.memtable(pd.DataFrame({"x": values}), name="other")

        @udf.agg.pandas_df(schema=other.schema(), return_type=dt.float64, name="my_sum")
        def my_sum(frame):
            return frame["x"].astype(float).sum()

        predict = udf.make_pandas_expr_udf(
            computed_kwargs_expr=my_sum.on_expr(other).name("my_sum").as_table(),
            fn=lambda value, frame, **kw: frame["x"] + float(value),
            schema=base.schema(),
            name="add_sum",
            return_type=dt.float64,
            post_process_fn=identity,
        )
        return base.mutate(out=predict.on_expr(base)).as_table()

    assert content_hash(pipeline([1.0, 2.0]).op()) != content_hash(
        pipeline([10.0, 20.0]).op()
    )


def test_builtin_udfs_hash_the_sql_function_name() -> None:
    t = ibis.table({"x": "float64"}, name="t")

    def stub(x: float) -> float: ...

    as_sqrt = t.mutate(y=udf.scalar.builtin(stub, name="sqrt")(t.x)).op()
    as_abs = t.mutate(y=udf.scalar.builtin(stub, name="abs")(t.x)).op()
    assert content_hash(as_sqrt) != content_hash(as_abs)


def test_column_order_is_part_of_a_projections_hash(t: ibis.Expr) -> None:
    # dasher sorts mapping items; tuplify keeps them in order
    assert content_hash(t.select(x=t.a, y=t.b).op()) != content_hash(
        t.select(y=t.b, x=t.a).op()
    )


def test_lineage_discovers_backends_once_per_extraction(monkeypatch) -> None:
    calls: list[int] = []
    original = graph_utils.find_all_sources
    monkeypatch.setattr(
        graph_utils,
        "find_all_sources",
        lambda *args, **kwargs: (calls.append(1), original(*args, **kwargs))[1],
    )

    def walks(n: int) -> int:
        calls.clear()
        extract_lineage_dag(_filter_chain(n))
        return len(calls)

    assert walks(10) == walks(40)


def test_a_raw_memtable_yaml_refuses_to_load() -> None:
    # the handler exists so lineage can hash an unprepared memtable; the
    # yaml it writes carries a data token, not the data
    expr = xo.memtable(pd.DataFrame({"a": [1]}), name="t")
    yaml_dict = YamlExpressionTranslator.to_yaml(expr)
    with pytest.raises(NotImplementedError, match="build the expression"):
        YamlExpressionTranslator.from_yaml(yaml_dict)


def test_a_table_hashes_the_same_on_two_connections() -> None:
    # each connection's profile carries its own process-local idx
    df = pd.DataFrame({"a": [1, 2]})
    first, second = (xo.connect().create_table("t", df) for _ in range(2))
    assert content_hash(first.op()) == content_hash(second.op())
    assert content_hash(first.filter(first.a > 1).op()) == content_hash(
        second.filter(second.a > 1).op()
    )


def test_flight_exprs_with_generated_names_hash_the_same() -> None:
    t = xo.connect().create_table("t", pd.DataFrame({"a": [1, 2]}))

    def build() -> ibis.Expr:
        unbound = xo.table(t.schema(), name="u")
        return flight_expr(t.filter(t.a > 0), unbound).filter(xo._.a > 1)

    assert content_hash(build().op()) == content_hash(build().op())


MARKERS = (ProfileName, LocalCounter, OrdinalName, Pickled, GeneratedName)


def _leaves(obj: Any) -> list[Any]:
    match obj:
        case dict():
            return [leaf for value in obj.values() for leaf in _leaves(value)]
        case tuple() | list():
            return [leaf for value in obj for leaf in _leaves(value)]
        case _:
            return [obj]


def _copy_each_leaf(obj: Any) -> Any:
    # copy.copy of the dict shares its leaves, so it can never lose a field
    match obj:
        case dict():
            return {key: _copy_each_leaf(value) for key, value in obj.items()}
        case tuple() | list():
            return type(obj)(_copy_each_leaf(value) for value in obj)
        case _:
            return copy.copy(obj)


@xo.udf.scalar.pyarrow
def _add_two(x: dt.int64) -> dt.int64:
    return pc.add(x, 2)


@pytest.mark.parametrize(
    "copier",
    [
        pytest.param(_copy_each_leaf, id="copy-each-leaf"),
        pytest.param(copy.deepcopy, id="deepcopy"),
        *(
            pytest.param(
                lambda obj, protocol=protocol: pickle.loads(
                    pickle.dumps(obj, protocol=protocol)
                ),
                id=f"pickle-{protocol}",
            )
            for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
        ),
    ],
)
def test_a_yaml_with_every_marker_survives_copy_and_pickle(copier: Any) -> None:
    # == ignores a marker's fields and its type: compare the hashed views
    t = xo.connect().create_table("t", pd.DataFrame({"a": [1, 2]}))
    view = t.view()
    into = xo.connect()
    # two RemoteTables of one token: the second is named by an OrdinalName
    twins = (t.into_backend(into) for _ in range(2))
    expr = (
        view.union(xo.memtable(pd.DataFrame({"a": [3]})))
        .union(*twins)
        .mutate(b=_add_two(xo._.a))
    )
    yaml_dict = YamlExpressionTranslator.to_yaml(expr)
    marked = [leaf for leaf in _leaves(yaml_dict) if isinstance(leaf, MARKERS)]
    assert {type(leaf) for leaf in marked} == set(MARKERS)

    copied = copier(yaml_dict)
    for snapshot in (True, False):
        assert tuplify(copied, snapshot) == tuplify(yaml_dict, snapshot)
    assert [type(leaf) for leaf in _leaves(copied)] == [
        type(leaf) for leaf in _leaves(yaml_dict)
    ]


def test_same_named_tables_on_two_sqlite_connections_keep_their_data() -> None:
    # two in-memory sqlite sessions share a config but not their tables
    con = xo.connect()
    first, second = (
        xo.sqlite.connect().create_table("t", pd.DataFrame({"a": values}))
        for values in ([1, 2], [5, 6])
    )
    expr = first.into_backend(con, "x").union(second.into_backend(con, "y"))
    yaml_dict = YamlExpressionTranslator.to_yaml(expr)
    tables = [
        definition
        for definition in yaml_dict["definitions"]["nodes"].values()
        if definition["op"] == "DatabaseTable"
    ]
    assert len(tables) == 2


def test_joining_a_second_backend_leaves_a_tables_ref_unchanged() -> None:
    # a build renumbers profiles over the whole expression, so a table's idx
    # moves when another backend joins it
    df = pd.DataFrame({"a": [1, 2]})
    t = xo.connect().create_table("t", df)
    u = xo.duckdb.connect().create_table("u", df)
    joined = t.join(u.into_backend(t.op().source), "a")

    def table_refs(expr: ibis.Expr) -> set[tuple[str, str]]:
        return {
            (ref, node["node_hash"])
            for ref, node in YamlExpressionTranslator()
            .to_yaml(normalize_profiles(expr))["definitions"]["nodes"]
            .items()
            if node["op"] == "DatabaseTable"
        }

    assert table_refs(t) | table_refs(u) == table_refs(joined)


def test_a_mapping_with_a_ref_key_and_more_is_no_reference() -> None:
    # only a lone {"node_ref": ...} stands for a child
    node = {"op": "X", "v": {"node_ref": "@r", "k": 1}}
    assert node_token(node, lambda ref: "one") == node_token(node, lambda ref: "two")


def test_identical_unnamed_memtables_hash_the_same() -> None:
    # each xo.memtable gets a generated uid name
    df = pd.DataFrame({"a": [1, 2]})
    first, second = xo.memtable(df), xo.memtable(df)
    assert first.op().name != second.op().name
    assert content_hash(first.filter(first.a > 1).op()) == content_hash(
        second.filter(second.a > 1).op()
    )
    other = xo.memtable(pd.DataFrame({"a": [3]}))
    assert content_hash(first.op()) != content_hash(other.op())


def test_a_views_counter_stays_out_of_the_serve_hash(t: ibis.Expr) -> None:
    # SelfReference.identifier counts view() calls in the process
    def tagged(identifier: int) -> ibis.Expr:
        view = ops.SelfReference(t.op(), identifier=identifier).to_expr()
        return view.filter(view.a > 1).hashing_tag("x")

    first, second = tagged(5), tagged(6)
    assert compute_expr_hash(first, SnapshotStrategy()) == compute_expr_hash(
        second, SnapshotStrategy()
    )


def test_a_views_counter_keeps_two_views_apart_in_the_ref(tmp_path: Path) -> None:
    # the ref keeps the counter: without it two filtered views of one table
    # share a ref, and the loaded self-join reads one field twice
    t = xo.connect().create_table("t", pd.DataFrame({"a": [1, 2, 3]}))
    first, second = t.view(), t.view()
    left, right = first.filter(first.a > 1), second.filter(second.a > 1)
    loaded = load_expr(
        build_expr(left.join(right, left.a == right.a), builds_dir=tmp_path)
    )
    assert len({op.identifier for op in loaded.op().find(ops.SelfReference)}) == 2


def test_a_tags_keyword_order_stays_out_of_the_serve_hash(t: ibis.Expr) -> None:
    # the serve hash reads tag metadata as a mapping; expr.yaml and the ref
    # keep the call order
    first, second = t.hashing_tag("v", x=1, y=2), t.hashing_tag("v", y=2, x=1)
    changed = t.hashing_tag("v", y=3, x=1)
    assert compute_expr_hash(first, SnapshotStrategy()) == compute_expr_hash(
        second, SnapshotStrategy()
    )
    assert compute_expr_hash(first, SnapshotStrategy()) != compute_expr_hash(
        changed, SnapshotStrategy()
    )
    first_yaml = YamlExpressionTranslator.to_yaml(first)
    second_yaml = YamlExpressionTranslator.to_yaml(second)
    assert first_yaml["expression"] != second_yaml["expression"]
    for expr, yaml_dict in ((first, first_yaml), (second, second_yaml)):
        loaded = YamlExpressionTranslator.from_yaml(yaml_dict)
        assert loaded.equals(expr)
        assert tuple(loaded.op().metadata) == tuple(expr.op().metadata)


def test_a_literal_spelling_a_profile_name_keeps_its_value() -> None:
    # only profile fields lose the idx; user data is hashed as written
    con = xo.connect()
    t = con.create_table("s", pd.DataFrame({"s": ["x"]}))
    profile = con._profile
    assert content_hash(t.filter(t.s == profile.hash_name).op()) != content_hash(
        t.filter(t.s == profile.content_hash).op()
    )


def test_a_map_literal_keyed_source_keeps_its_value() -> None:
    con = xo.connect()
    t = con.create_table("s", pd.DataFrame({"s": ["x"]}))
    profile = con._profile
    assert content_hash(
        t.mutate(m=ibis.literal({"source": profile.hash_name})).op()
    ) != content_hash(t.mutate(m=ibis.literal({"source": profile.content_hash})).op())


def test_a_literal_spelling_a_generated_name_keeps_its_value(t: ibis.Expr) -> None:
    def literal(name: str) -> ibis.Expr:
        return t.mutate(m=ibis.literal({"op": "FlightExpr", "name": name}))

    assert content_hash(literal("ibis_flight_aaaaaaaaaaaaaa").op()) != content_hash(
        literal("ibis_flight_bbbbbbbbbbbbbb").op()
    )


def test_a_generated_name_and_an_explicit_name_hash_apart() -> None:
    t = xo.connect().create_table("t", pd.DataFrame({"a": [1, 2]}))

    def flight_hash(**kwargs: str) -> str:
        unbound = xo.table(t.schema(), name="u")
        expr = flight_expr(t.filter(t.a > 0), unbound, **kwargs)
        (node,) = walk_nodes(FlightExpr, expr)
        return content_hash(node)

    assert flight_hash() != flight_hash(inner_name="GeneratedName")


def test_a_table_on_a_lazy_connection_serializes_without_connecting() -> None:
    pytest.importorskip("psycopg")
    # nothing listens on port 1, so connecting would fail
    profile = Profile(
        con_name="postgres",
        kwargs_tuple=(("host", "127.0.0.1"), ("port", 1), ("database", "d")),
    )
    table = ops.DatabaseTable(
        name="t",
        schema=ibis.schema({"a": "int64"}),
        source=profile.get_con(lazy=True),
    ).to_expr()
    assert content_hash(table.filter(table.a > 1).op())


def test_a_mapping_spelling_a_reference_is_data(t: ibis.Expr) -> None:
    literal = t.mutate(m=ibis.literal({"node_ref": "value"}))
    column = t.select(node_ref=t.a)
    assert content_hash(literal.op()) != content_hash(column.op())


def test_a_literal_spelling_a_tags_ref_keeps_the_serve_hash(t: ibis.Expr) -> None:
    tagged = t.tag("v1")
    tag_ref = YamlExpressionTranslator.to_yaml(tagged)["expression"]["node_ref"]
    expr = tagged.mutate(m=ibis.literal({"node_ref": tag_ref}))
    yaml_dict = YamlExpressionTranslator.to_yaml(expr)
    root = yaml_dict["definitions"]["nodes"][yaml_dict["expression"]["node_ref"]]
    assert root["node_hash"] == compute_expr_hash(expr, strategy=SnapshotStrategy())


def _udf_over_a_read(tmp_path: Path) -> ibis.Expr:
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3]}), path)
    t = xo.deferred_read_parquet(path, xo.duckdb.connect(), table_name="t")

    # defined here, so cloudpickle pickles it by value, as a UDF in a script
    @xo.udf.scalar.pyarrow
    def add_one(x: dt.int64) -> dt.int64:
        return pc.add(x, 1)

    return t.mutate(b=add_one(t.a)).filter(xo._.b > 1)


# a UDF defined in the building script's __main__: cloudpickle pickles it by
# value, and the process that loads it re-pickles it to other bytes
BUILD_A_UDF_SCRIPT = """
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import xorq.api as xo
import xorq.expr.datatypes as dt
from xorq.ibis_yaml.compiler import build_expr

tmp_path = Path(sys.argv[1])
path = tmp_path / "data.parquet"
pq.write_table(pa.table({"a": [1, 2, 3]}), path)
t = xo.deferred_read_parquet(path, xo.duckdb.connect(), table_name="t")


@xo.udf.scalar.pyarrow
def add_one(x: dt.int64) -> dt.int64:
    return pc.add(x, 1)


expr = t.mutate(b=add_one(t.a)).filter(xo._.b > 1)
sys.stdout.write(str(build_expr(expr, builds_dir=tmp_path / "builds", cache_dir=tmp_path)))
"""


def _assert_stored_hashes_find_their_nodes(build_path: Path, cache_dir: Path) -> None:
    # serve-unbound --to-unbind-hash takes a node_hash copied from
    # expr.yaml and looks for it on the loaded expression
    nodes = yaml12.read_yaml(build_path / "expr.yaml")["definitions"]["nodes"]
    stored = {node["node_hash"] for node in nodes.values()}
    loaded = load_expr(build_path, cache_dir=cache_dir)
    found = {
        compute_expr_hash(node, SnapshotStrategy())
        for node in walk_nodes(ops.Relation, loaded)
    }
    assert stored <= found


def test_a_built_sqlite_hash_finds_its_node_after_load(tmp_path: Path) -> None:
    # the loaded connection gets a fresh profile idx
    db = tmp_path / "db.sqlite"
    with closing(sqlite3.connect(db)) as con:
        con.execute("create table t (a integer)")
        con.execute("insert into t values (1), (2)")
        con.commit()
    t = xo.sqlite.connect(str(db)).table("t")
    build_path = build_expr(
        t.filter(t.a > 1), builds_dir=tmp_path / "builds", cache_dir=tmp_path
    )
    _assert_stored_hashes_find_their_nodes(build_path, tmp_path)


def test_a_hash_built_in_another_process_finds_a_udf_node(tmp_path: Path) -> None:
    script = tmp_path / "build.py"
    script.write_text(BUILD_A_UDF_SCRIPT)
    completed = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    _assert_stored_hashes_find_their_nodes(Path(completed.stdout), tmp_path)


def test_pickle_bytes_do_not_reach_the_hash(monkeypatch, tmp_path: Path) -> None:
    # a function's pickle differs with the bytecode cache's state
    expr = _udf_over_a_read(tmp_path)
    expected = content_hash(expr.op())

    def other_bytes(fn: Any) -> str:
        return "other"

    for module in (ibis_yaml_common, ibis_yaml_udf, ibis_yaml_translate):
        monkeypatch.setattr(module, "serialize_callable", other_bytes, raising=False)
    assert content_hash(expr.op()) == expected


def test_a_new_node_method_leaves_a_udfs_hash_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = ibis.table({"a": "int64"}, name="t")

    @xo.udf.scalar.pyarrow
    def add_one(x: dt.int64) -> dt.int64:
        return pc.add(x, 1)

    expr = t.mutate(b=add_one(t.a))
    expected_hash = content_hash(expr.op())
    expected_ref = YamlExpressionTranslator.to_yaml(expr)["expression"]["node_ref"]

    monkeypatch.setattr(ops.Node, "zz_new_method", lambda self: None, raising=False)
    assert content_hash(expr.op()) == expected_hash
    assert (
        YamlExpressionTranslator.to_yaml(expr)["expression"]["node_ref"] == expected_ref
    )


def test_flight_udxfs_whose_exchangers_inherit_exchange_f_hash_apart() -> None:
    class ExchangerA(AbstractExchanger):
        pass

    class ExchangerB(AbstractExchanger):
        pass

    t = xo.connect().create_table("t", pd.DataFrame({"a": [1, 2]}))
    udxf = xo.expr.relations.flight_udxf(
        process_df=identity,
        maybe_schema_in=lambda schema: True,
        maybe_schema_out=identity,
    )
    (node,) = walk_nodes(FlightUDXF, t.pipe(udxf, name="echo", inner_name="inner"))
    assert content_hash(node.copy(udxf=ExchangerA)) != content_hash(
        node.copy(udxf=ExchangerB)
    )


def test_same_config_sqlite_sessions_share_a_node_hash() -> None:
    # the ref keeps the idx (two definitions), the node_hash drops it,
    # as SnapshotStrategy does
    first, second = (
        xo.sqlite.connect().create_table("t", pd.DataFrame({"a": [1]}))
        for _ in range(2)
    )
    yaml_dicts = [YamlExpressionTranslator.to_yaml(t) for t in (first, second)]
    refs = {yaml_dict["expression"]["node_ref"] for yaml_dict in yaml_dicts}
    assert len(refs) == 2
    assert content_hash(first.op()) == content_hash(second.op())


def test_a_string_spelling_a_childs_token_hashes_apart_from_the_child() -> None:
    child = ("x", 1)
    assert node_token({"a": child}) != node_token({"a": node_token(child)})


def test_an_empty_dict_and_an_empty_tuple_hash_apart() -> None:
    assert node_token({}) != node_token(())


def test_dtype_and_schema_refs_are_pinned(t: ibis.Expr) -> None:
    # refs name tuplify's output, which node_token's tagging leaves alone:
    # these values are expr.yaml bytes
    expr = t.select(c=t.a + 1, s=t.b.cast("string"))
    definitions = YamlExpressionTranslator.to_yaml(expr)["definitions"]
    assert sorted(definitions["dtypes"]) == [
        "dtype_497334fd3e1a",
        "dtype_b3064a1fc237",
        "dtype_c0182ef7d96d",
    ]
    assert sorted(definitions["schemas"]) == [
        "schema_cac1a37a6320",
        "schema_e14435594ed7",
    ]


def test_a_context_and_a_build_format_version_are_refused_together() -> None:
    # the context carries its own build_format_version; one passed beside it
    # would otherwise be ignored
    t = xo.memtable({"a": [1]})
    with pytest.raises(ValueError, match="only without a context"):
        content_hash(
            t.op(),
            context=TranslationContext(),
            build_format_version=1,
        )
