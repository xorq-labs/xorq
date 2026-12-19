"""The metadata a composed catalog entry's sidecar carries.

The catalog is ``sidecar_fixture.build_composed_catalog``'s.
"""

from __future__ import annotations

import zipfile

import pytest
import yaml12

import xorq.api as xo
import xorq.common.utils.lineage_utils as lineage_utils
import xorq.expr.relations as xrel
import xorq.vendor.ibis.expr.operations as ops
from xorq.catalog.catalog import Catalog, CatalogEntry
from xorq.catalog.enums import CatalogTag
from xorq.catalog.tests.sidecar_fixture import (
    COMPOSED,
    DIRECT_SOURCES,
    TRANSFORM,
    ComposedCatalog,
    build_composed_catalog,
)
from xorq.common.utils.graph_utils import walk_nodes
from xorq.expr.relations import HashingTag
from xorq.ibis_yaml.enums import DumpFiles, NodeKey


@pytest.fixture(scope="module")
def composed(tmp_path_factory):
    return build_composed_catalog(tmp_path_factory.mktemp("sidecar-size") / "catalog")


def _tag_entry_names(expr, tag):
    return frozenset(
        node.metadata["entry_name"]
        for node in walk_nodes(HashingTag, expr)
        if node.metadata.get("tag") == tag
    )


def test_expression_tags_each_direct_source(composed):
    names = _tag_entry_names(composed.expr, CatalogTag.SOURCE)
    # the expression carries every source, events (behind event-totals) too
    assert names == {composed.entry_name(a) for a in DIRECT_SOURCES + ("events",)}


def test_expression_tags_the_bound_transform(composed):
    names = _tag_entry_names(composed.expr, CatalogTag.TRANSFORM)
    assert names == {composed.entry_name(TRANSFORM)}


def test_composed_from_names_sources_and_transform(composed):
    listed = {item["entry_name"] for item in composed.entry.composed_from}
    expected = {composed.entry_name(a) for a in DIRECT_SOURCES + (TRANSFORM,)}
    # direct only: events, behind event-totals, is in event-totals' own sidecar
    assert listed == expected


def test_composed_entry_has_sql_queries(composed):
    assert not composed.sql_failed
    assert composed.entry.sidecar_metadata["expr_metadata"]["sql_queries"]


# The cut: an entry's lineage and SQL stop at its catalog
# sources. Each source's own sidecar carries what lies beneath it.


def _lineage(composed):
    return composed.entry.sidecar_metadata["expr_metadata"]["lineage"]


def _children(lineage):
    return {
        node["id"]: tuple(e["to"] for e in lineage["edges"] if e["from"] == node["id"])
        for node in lineage["nodes"]
    }


def _tag_nodes(lineage, tag):
    return tuple(
        node
        for node in lineage["nodes"]
        if node.get("tag_metadata", {}).get("tag") == tag
    )


def _source_remote_names(lineage):
    by_id = {node["id"]: node for node in lineage["nodes"]}
    children = _children(lineage)
    return frozenset(
        by_id[child]["remote_name"]
        for tag in _tag_nodes(lineage, CatalogTag.SOURCE)
        for child in children[tag["id"]]
    )


def test_lineage_version_is_5(composed):
    assert _lineage(composed)["version"] == 5


def test_each_direct_source_is_a_tag_over_a_leaf_remote_table(composed):
    lineage = _lineage(composed)
    by_id = {node["id"]: node for node in lineage["nodes"]}
    children = _children(lineage)
    tags = _tag_nodes(lineage, CatalogTag.SOURCE)
    assert sorted(tag["tag_metadata"]["alias"] for tag in tags) == sorted(
        DIRECT_SOURCES
    )
    for tag in tags:
        (child,) = children[tag["id"]]
        assert by_id[child]["type"] == "RemoteTable"
        assert children[child] == ()


def test_no_node_from_inside_an_upstream(composed):
    lineage = _lineage(composed)
    # Every table this fixture creates is an in-memory table inside some
    # upstream entry; none is this entry's own.
    assert not {n["type"] for n in lineage["nodes"]} & {"InMemoryTable"}
    upstream_events = composed.entry_name("events")
    assert all(
        node["tag_metadata"].get("entry_name") != upstream_events
        for node in lineage["nodes"]
        if "tag_metadata" in node
    )


def test_bound_transform_keeps_its_own_nodes(composed):
    lineage = _lineage(composed)
    (transform,) = _tag_nodes(lineage, CatalogTag.TRANSFORM)
    assert transform["tag_metadata"]["entry_name"] == composed.entry_name(TRANSFORM)
    assert "Filter" in {n["type"] for n in lineage["nodes"]}


def test_sql_stops_at_sources(composed):
    metadata = composed.entry.sidecar_metadata["expr_metadata"]
    names = tuple(name for name, _, _ in metadata["sql_queries"])
    sources = _source_remote_names(_lineage(composed))
    # main, plus the bound transform's own two stages; no query per source
    assert len(names) == 3 and names[0] == "main"
    assert not sources & set(names)
    relations = metadata["sql_relations"]
    assert set(relations) <= set(names)
    assert {r for rs in relations.values() for r in rs} <= set(names)


def test_composed_from_lists_an_entry_loaded_twice_once(tmp_path):
    catalog = Catalog.from_kwargs(path=str(tmp_path / "catalog"), init=True)
    accounts = catalog.add(
        xo.memtable({"k": [1, 2]}, name="accounts_data"), aliases=("accounts",)
    )
    con = xo.connect()
    by_alias = catalog.load("accounts", con=con)
    by_name = catalog.load(accounts.name, con=con)
    entry = catalog.add(by_alias.union(by_name), aliases=("doubled",))

    assert [item["entry_name"] for item in entry.composed_from] == [accounts.name]


def test_version_3_sidecar_reads_and_renders_as_written(tmp_path, monkeypatch):
    """A sidecar shaped as xorq 0.5.2 wrote it: version 3, its upstream's
    nodes inline. Today's writer makes it, so its leaves are today's (a
    bundled table is a ``Read``), not 0.5.2's ``InMemoryTable``."""
    catalog = Catalog.from_kwargs(path=str(tmp_path / "catalog"), init=True)
    catalog.add(xo.memtable({"k": [1, 2]}, name="base_data"), aliases=("base",))
    with monkeypatch.context() as patched:
        # the writer as it was: version 3, and no cut at catalog sources
        patched.setattr(lineage_utils, "LINEAGE_VERSION", 3)
        patched.setattr(
            lineage_utils, "catalog_source_remote_tables", lambda expr: frozenset()
        )
        base = catalog.load("base")
        old = catalog.add(base.filter(base.k > 1), aliases=("old",))

    lineage = catalog.get_catalog_entry(old.name).metadata.lineage

    assert lineage.version == 3
    # base's table, inline: stored as a Read of base's parquet
    assert "Read" in {n["type"] for n in lineage.nodes}
    assert "Read[" in lineage_utils.format_compact_lineage(lineage)


def _expr_yaml_node_hashes(entry: CatalogEntry) -> frozenset[str]:
    with zipfile.ZipFile(entry.catalog_path) as archive:
        (member,) = (
            name for name in archive.namelist() if name.endswith(f"/{DumpFiles.expr}")
        )
        doc = yaml12.parse_yaml(archive.read(member).decode())
    return frozenset(
        node[NodeKey.node_hash] for node in doc["definitions"]["nodes"].values()
    )


def _is_relation(type_name: str) -> bool:
    cls = getattr(ops, type_name, None) or getattr(xrel, type_name, None)
    return isinstance(cls, type) and issubclass(cls, ops.Relation)


@pytest.mark.parametrize(
    "alias",
    [pytest.param(alias, id=alias) for alias in ("events", *DIRECT_SOURCES, COMPOSED)],
)
def test_each_entrys_lineage_relation_hashes_are_its_expr_yaml_hashes(
    composed: ComposedCatalog, alias: str
) -> None:
    # the sidecar node_hash == expr.yaml node_hash contract, on every entry of
    # the composed catalog: a bundled memtable, a composed entry over catalog
    # sources, and the entry binding a catalog transform
    entry = composed.catalog.get_catalog_entry(alias, maybe_alias=True)
    relations = tuple(
        n for n in entry.metadata.lineage.nodes if _is_relation(n["type"])
    )
    assert relations
    assert {n["node_hash"] for n in relations} <= _expr_yaml_node_hashes(entry)
