"""The metadata a composed catalog entry's sidecar carries.

The catalog is ``sidecar_fixture.build_composed_catalog``'s.
"""

from __future__ import annotations

import pytest

from xorq.catalog.enums import CatalogTag
from xorq.catalog.tests.sidecar_fixture import (
    DIRECT_SOURCES,
    TRANSFORM,
    build_composed_catalog,
)
from xorq.common.utils.graph_utils import walk_nodes
from xorq.expr.relations import HashingTag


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
    # today: every catalog tag in the expression, events (behind event-totals) too
    assert listed == expected | {composed.entry_name("events")}


def test_composed_entry_has_sql_queries(composed):
    assert not composed.sql_failed
    assert composed.entry.sidecar_metadata["expr_metadata"]["sql_queries"]
