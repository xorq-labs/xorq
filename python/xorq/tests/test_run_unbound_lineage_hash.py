"""Every relation hash a build's lineage shows finds its node on the loaded build.

A build stores each in-memory table, in-memory backend table and local
duckdb table as a ``Read`` of a bundled parquet, and its lineage hashes that
stored graph. Loading rehydrates the reads (a memtable, or a table on the
read's backend), so the loaded nodes hash differently; ``--to-unbind-hash``
must still find them, and every node above them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.ipc
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

import xorq.api as xo
import xorq.expr.relations as xrel
import xorq.flight.metrics as flight_metrics
import xorq.vendor.ibis.expr.operations as ops
from xorq.caching import ParquetCache
from xorq.caching.strategy import SnapshotStrategy
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli as catalog_cli
from xorq.cli import unbind_and_serve_command
from xorq.common.utils.graph_utils import walk_nodes
from xorq.common.utils.node_utils import compute_expr_hash, find_by_expr_hash
from xorq.common.utils.process_utils import subprocess_run
from xorq.ibis_yaml.compiler import build_expr, load_build


DATA = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})


def _memtable():
    return xo.memtable(DATA, name="people")


def _datafusion_table():
    return xo.connect().create_table("let_people", DATA)


def _duckdb_table():
    pytest.importorskip("duckdb")
    return xo.duckdb.connect().create_table("duck_people", DATA)


# name -> (make the expression, the lineage node types to unbind end to end).
# A memtable leaf is found but not unbound end to end: expr_to_unbound finds
# no backend for a non-empty memtable, on main as here.
CASES = {
    "memtable": (lambda: _memtable().filter(xo._.a > 1), ()),
    "datafusion": (lambda: _datafusion_table().filter(xo._.a > 1), ("Read",)),
    "duckdb": (lambda: _duckdb_table().filter(xo._.a > 1), ("Read",)),
    "remote_table": (
        lambda: _memtable().filter(xo._.a > 1).into_backend(xo.connect()),
        ("RemoteTable",),
    ),
    "cached_node": (
        lambda: (
            _memtable()
            .cache(ParquetCache.from_kwargs(source=xo.connect()))
            .filter(xo._.a > 1)
        ),
        ("CachedNode",),
    ),
}


def _relation_class(type_name: str) -> type | None:
    cls = getattr(ops, type_name, None) or getattr(xrel, type_name, None)
    return cls if isinstance(cls, type) and issubclass(cls, ops.Relation) else None


def _lineage_relations(build: Path) -> tuple[dict, ...]:
    lineage = json.loads((build / "expr_metadata.json").read_text())["lineage"]
    return tuple(n for n in lineage["nodes"] if _relation_class(n["type"]))


@pytest.fixture(params=sorted(CASES))
def case_build(request, tmp_path: Path) -> tuple[str, Path]:
    (make, _) = CASES[request.param]
    return request.param, build_expr(make(), builds_dir=tmp_path / "builds")


def test_every_lineage_relation_hash_finds_its_loaded_node(
    case_build: tuple[str, Path], tmp_path: Path
) -> None:
    (name, build) = case_build
    # a cache dir, as the CLI always passes: parquet caches are re-pointed,
    # which changes no node_hash
    loaded = load_build(build, cache_dir=tmp_path / "cache")
    relations = _lineage_relations(build)
    leaves = tuple(n for n in relations if n["type"] == "Read")
    assert [n["boundary_kind"] for n in leaves] == ["ingestion"]

    def find(node_hash, typs):
        return find_by_expr_hash(
            loaded.expr,
            node_hash,
            typs=typs,
            strategy=SnapshotStrategy(),
            as_stored=loaded.stored_nodes,
        )

    # every relation, with the typs a caller can pass (--typ)
    found = {n["node_hash"]: find(n["node_hash"], (ops.Relation,)) for n in relations}
    # each lineage node finds a node of its own type, except the bundled
    # leaf, which loads back as what it was bundled from
    leaf_type = (
        ops.DatabaseTable if name in ("datafusion", "duckdb") else ops.InMemoryTable
    )
    assert {
        n["type"]: type(found[n["node_hash"]]).__name__
        for n in relations
        if n["type"] != "Read"
    } == {n["type"]: n["type"] for n in relations if n["type"] != "Read"}
    (leaf,) = leaves
    assert type(found[leaf["node_hash"]]) is leaf_type
    # and the leaf, RemoteTable and CachedNode with the default typs too
    for n in relations:
        if n["type"] in ("Read", "RemoteTable", "CachedNode"):
            assert find(n["node_hash"], None) is found[n["node_hash"]]


def test_without_stored_nodes_a_bundled_leaf_is_not_found(
    case_build: tuple[str, Path],
) -> None:
    # what as_stored fixes: the loaded leaf hashes as itself, not as the
    # Read expr.yaml and lineage name
    (_, build) = case_build
    loaded = load_build(build)
    (leaf,) = (n for n in _lineage_relations(build) if n["type"] == "Read")
    with pytest.raises(ValueError, match="found no node with hash"):
        find_by_expr_hash(
            loaded.expr,
            leaf["node_hash"],
            typs=(ops.Relation,),
            strategy=SnapshotStrategy(),
        )


def test_a_loaded_nodes_own_hash_still_finds_it_with_stored_nodes(
    case_build: tuple[str, Path], tmp_path: Path
) -> None:
    # a version 4 sidecar hashed the expression as built, which a loaded
    # memtable, datafusion table and every node above one hash as
    # themselves: as_stored must not stop those hashes resolving
    (_, build) = case_build
    loaded = load_build(build, cache_dir=tmp_path / "cache")
    strategy = SnapshotStrategy()
    stored = loaded.stored_nodes(loaded.expr)
    rehydrated = tuple(
        node
        for node in walk_nodes((ops.Relation,), loaded.expr)
        if stored.get(node, node) != node
    )
    assert rehydrated

    for node in rehydrated:
        assert (
            find_by_expr_hash(
                loaded.expr,
                compute_expr_hash(node, strategy),
                typs=(ops.Relation,),
                strategy=strategy,
                as_stored=loaded.stored_nodes,
            )
            is node
        )


def test_stored_nodes_hold_for_an_expression_derived_from_the_loaded_one(
    tmp_path: Path,
) -> None:
    # serve-unbound applies code, params and fuse to the loaded expression
    # before the lookup; nodes the derived expression keeps still resolve
    build = build_expr(_memtable().filter(xo._.a > 1), builds_dir=tmp_path / "builds")
    loaded = load_build(build)
    derived = loaded.expr.select("a")
    (leaf,) = (n for n in _lineage_relations(build) if n["type"] == "Read")

    node = find_by_expr_hash(
        derived,
        leaf["node_hash"],
        strategy=SnapshotStrategy(),
        as_stored=loaded.stored_nodes,
    )

    assert isinstance(node, ops.InMemoryTable)


@pytest.mark.uv_export
def test_a_catalog_entry_finds_its_lineage_hashes(tmp_path: Path) -> None:
    # serve-unbound's path: the entry's zip, extracted and loaded
    catalog = Catalog.from_kwargs(path=str(tmp_path / "catalog"), init=True)
    entry = catalog.add(_memtable().filter(xo._.a > 1))
    loaded = entry.load_build(cache_dir=tmp_path / "cache")
    relations = tuple(
        n for n in entry.metadata.lineage.nodes if _relation_class(n["type"])
    )
    assert "Read" in {n["type"] for n in relations}

    for n in relations:
        node = find_by_expr_hash(
            loaded.expr,
            n["node_hash"],
            typs=(ops.Relation,),
            strategy=SnapshotStrategy(),
            as_stored=loaded.stored_nodes,
        )
        assert isinstance(node, ops.Relation)


def _run_unbound(build: Path, node_hash: str, output_path: Path) -> pd.DataFrame:
    sink = pa.BufferOutputStream()
    table = pa.Table.from_pandas(DATA, preserve_index=False)
    with pyarrow.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    (returncode, _, stderr) = subprocess_run(
        (
            "xorq",
            "run-unbound",
            str(build),
            "--to-unbind-hash",
            node_hash,
            "--cache-dir",
            str(output_path.parent / "cache"),
            "--output-path",
            str(output_path),
            "--format",
            "parquet",
        ),
        input=sink.getvalue().to_pybytes(),
        timeout=120,
    )
    assert returncode == 0, stderr.decode()
    return pq.read_table(output_path).to_pandas()


@pytest.mark.parametrize("name", sorted(name for name in CASES if CASES[name][1]))
def test_run_unbound_takes_a_lineage_hash(name: str, tmp_path: Path) -> None:
    (make, to_unbind) = CASES[name]
    build = build_expr(make(), builds_dir=tmp_path / "builds")
    relations = _lineage_relations(build)
    for type_name in to_unbind:
        (node,) = (n for n in relations if n["type"] == type_name)
        out = tmp_path / f"{type_name}.parquet"

        df = _run_unbound(build, node["node_hash"], out)

        # DATA fed in for the unbound node; a filter above it still applies
        expected = [1, 2, 3] if type_name == "RemoteTable" else [2, 3]
        assert sorted(df["a"]) == expected, (name, type_name)


class _NoServer:
    def wait(self) -> None:
        pass


@pytest.fixture
def served(monkeypatch) -> list:
    """Unbound expressions serve-unbound would serve; no server starts.

    The console metrics reader is stubbed too: it is process-global and
    prints every 2 s, which breaks later exact-output CLI tests.
    """
    served = []
    monkeypatch.setattr(
        flight_metrics, "setup_console_metrics", lambda prometheus_port=None: None
    )

    def record(unbound_expr, make_server):
        served.append(unbound_expr)
        return _NoServer(), None

    monkeypatch.setattr(xrel, "flight_serve_unbound", record)
    return served


def _unbound_tables(unbound) -> tuple:
    # under the RemoteTable expr_to_unbound puts in the leaf's place
    return walk_nodes(ops.UnboundTable, unbound)


def test_serve_unbound_takes_a_lineage_hash(served, tmp_path: Path) -> None:
    build = build_expr(
        _datafusion_table().filter(xo._.a > 1), builds_dir=tmp_path / "builds"
    )
    (leaf,) = (n for n in _lineage_relations(build) if n["type"] == "Read")

    unbind_and_serve_command(
        build,
        to_unbind_hash=leaf["node_hash"],
        host="localhost",
        cache_dir=tmp_path / "cache",
    )

    [unbound_expr] = served
    assert len(_unbound_tables(unbound_expr)) == 1


@pytest.mark.uv_export
def test_catalog_serve_unbound_takes_a_lineage_hash(served, tmp_path: Path) -> None:
    catalog = Catalog.from_kwargs(path=str(tmp_path / "catalog"), init=True)
    entry = catalog.add(_datafusion_table().filter(xo._.a > 1))
    (leaf,) = (n for n in entry.metadata.lineage.nodes if n["type"] == "Read")

    result = CliRunner().invoke(
        catalog_cli,
        [
            "--path",
            str(tmp_path / "catalog"),
            "serve-unbound",
            entry.name,
            "--to-unbind-hash",
            leaf["node_hash"],
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )

    assert result.exit_code == 0, result.output
    [unbound_expr] = served
    assert len(_unbound_tables(unbound_expr)) == 1
