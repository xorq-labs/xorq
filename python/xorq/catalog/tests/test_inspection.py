"""Source-leaf extraction from a build record (xorq-labs/xorq#2294).

Every test here goes through the *record*, never through ``load_expr``: the point
of the module under test is that an entry whose expression can no longer load
still reports the sources it was built against.
"""

from __future__ import annotations

import datetime
import decimal
import json
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import cloudpickle
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml12

import xorq.api as xo
import xorq.vendor.ibis as ibis
from xorq.backends.sqlite import Backend as SqliteBackend
from xorq.caching import ParquetCache
from xorq.catalog.catalog import Catalog, CatalogEntry
from xorq.catalog.enums import LeafKind, PinOp
from xorq.catalog.inspection import (
    SOURCE_WALK_PRUNED,
    BuildRecord,
    get_source_leaves,
    iter_source_leaves,
    translation_context,
    walk_node_refs,
)
from xorq.catalog.tests.conftest import EntryWheel, entry_wheel_artifacts
from xorq.catalog.zip_utils import BuildZip
from xorq.common.exceptions import BuildFormatVersionError
from xorq.ibis_yaml.build_format import BUILD_FORMAT_VERSION
from xorq.ibis_yaml.compiler import build_expr
from xorq.ibis_yaml.enums import BundledSourceTypes, DumpFiles


EXOTIC_TABLE = pa.table(
    {
        "d": pa.array([decimal.Decimal("1.23")], pa.decimal128(10, 2)),
        "arr": pa.array([[1, 2]], pa.list_(pa.int64())),
        "ts": pa.array(
            [datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)],
            pa.timestamp("us", tz="UTC"),
        ),
    }
)


def make_world(root: Path) -> SimpleNamespace:
    """A sqlite table, a duckdb file database and two parquet files on disk."""
    root.mkdir(parents=True, exist_ok=True)
    src_path = root / "src.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]}), src_path)
    exotic_path = root / "exotic.parquet"
    pq.write_table(EXOTIC_TABLE, exotic_path)
    db_path = root / "live.sqlite"
    con = SqliteBackend().connect(str(db_path))
    con.create_table("t", pa.table({"a": [1, 2], "e": ["p", "q"]}).to_pandas())
    # duckdb is a memory_backend: its tables are materialized into the bundle at
    # build time, so this one stands in for every source that cannot drift.
    ddb_path = root / "live.ddb"
    ddb_con = xo.duckdb.connect(str(ddb_path))
    ddb_con.create_table("dt", pa.table({"a": [1, 2]}))
    return SimpleNamespace(
        root=root,
        src_path=src_path,
        exotic_path=exotic_path,
        db_path=db_path,
        con=con,
        ddb_path=ddb_path,
        ddb_con=ddb_con,
    )


def make_catalog(repo_path: Path) -> Catalog:
    return Catalog.from_repo_path(repo_path, init=True, annex=False)


def pandas_udf_expr(world: SimpleNamespace) -> xo.Expr:
    """A sqlite-sourced expression whose UDF lives as a pickled blob in a node def."""

    @xo.udf.make_pandas_udf(
        schema=xo.schema({"a": int}),
        return_type=xo.expr.datatypes.float64,
        name="dbl",
    )
    def dbl(df):
        return df["a"] * 2.0

    t = world.con.table("t")
    return t.mutate(result=dbl.on_expr(t))


def rewrite_member(
    zip_path: Path, member_name: str, rewrite: Callable[[bytes], bytes]
) -> None:
    """Rewrite one member of a build zip in place, leaving the rest byte-equal."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        contents = {info.filename: zf.read(info.filename) for info in zf.infolist()}
    (target,) = (name for name in contents if Path(name).name == member_name)
    contents[target] = rewrite(contents[target])
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in contents.items():
            zf.writestr(name, data)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    return make_world(tmp_path_factory.mktemp("inspection-world") / "world")


@pytest.fixture(scope="module")
def entries(
    tmp_path_factory: pytest.TempPathFactory,
    world: SimpleNamespace,
    _metadata_only_wheel: EntryWheel,
) -> dict[str, CatalogEntry]:
    """One catalog entry per build shape, built once for the whole module."""
    catalog = make_catalog(tmp_path_factory.mktemp("inspection-catalog") / "repo")
    t = world.con.table("t")
    con = xo.connect()
    read = xo.deferred_read_parquet(world.src_path, con, table_name="src")
    exotic = xo.deferred_read_parquet(
        world.exotic_path, xo.connect(), table_name="exotic"
    )
    cache = ParquetCache.from_kwargs(
        source=xo.connect(), base_path=tmp_path_factory.mktemp("inspection-cache")
    )
    # relocate_reads=False so the pin's frozen read keeps its absolute cache-dir
    # path: an unbundled read is exactly the shape a false external leaf takes.
    pinned = read.filter(read.a > 1).cache(cache=cache).ls.pin(ensure_materialized=True)
    with entry_wheel_artifacts(_metadata_only_wheel):
        return {
            "sqlite": catalog.add(t.filter(t.a > 1)),
            "pinned": catalog.add(pinned, relocate_reads=False),
            "read_relocated": catalog.add(read.filter(read.a > 1)),
            "read_absolute": catalog.add(read.filter(read.a > 1), relocate_reads=False),
            "exotic": catalog.add(exotic, relocate_reads=False),
            "self_join": catalog.add(t.join(world.con.table("t").view(), "a")),
            "cached": catalog.add(
                t.into_backend(xo.duckdb.connect(), "t_remote").cache()
            ),
            "mixed": catalog.add(read.join(t.into_backend(con, "t_mixed"), "a")),
            "bundled_only": catalog.add(
                world.ddb_con.table("dt")
                .select("a")
                .union(xo.memtable({"z": [1]}).select(a="z"))
            ),
        }


def test_database_table_leaf(entries: dict[str, CatalogEntry]) -> None:
    (leaf,) = get_source_leaves(entries["sqlite"])
    assert leaf.kind == LeafKind.DATABASE_TABLE
    assert leaf.name == "t"
    assert leaf.table == "t"
    assert leaf.namespace == (None, None)
    assert leaf.profile
    assert not leaf.bundled
    assert leaf.bundle_kind is None
    assert leaf.method_name is None
    assert dict(leaf.recorded) == dict(xo.schema({"a": "int64", "e": "string"}))


def test_database_table_display_name_is_dotted() -> None:
    """A DatabaseTable's name is its catalog/database/table path."""
    doc = {
        "definitions": {
            "dtypes": {},
            "nodes": {
                "@databasetable_0": {
                    "op": "DatabaseTable",
                    "table": "matches",
                    "profile": "p0",
                    "namespace": {"catalog": "warehouse", "database": "public"},
                    "schema_ref": "schema_0",
                }
            },
            "schemas": {
                "schema_0": {"x": {"op": "DataType", "type": "Int64", "nullable": True}}
            },
        },
        "expression": {"node_ref": "@databasetable_0"},
    }
    (leaf,) = iter_source_leaves(doc)
    assert leaf.name == "warehouse.public.matches"
    assert leaf.namespace == ("warehouse", "public")


def test_read_leaf_names_the_path_not_the_table(
    entries: dict[str, CatalogEntry], world: SimpleNamespace
) -> None:
    """A Read's display name is its recorded path, never the generated name."""
    (leaf,) = get_source_leaves(entries["read_absolute"])
    assert leaf.kind == LeafKind.READ
    assert leaf.name == str(world.src_path)
    assert leaf.table == "src"
    assert leaf.method_name == "read_parquet"


def test_relocation_decides_bundling(entries: dict[str, CatalogEntry]) -> None:
    """The same read is bundled when built by default, external when not."""
    (relocated,) = get_source_leaves(entries["read_relocated"])
    (absolute,) = get_source_leaves(entries["read_absolute"])
    assert relocated.bundled
    assert relocated.bundle_kind == BundledSourceTypes.read
    # a bundled read is named by its path inside the archive, not its source
    assert relocated.name == dict(relocated.read_kwargs)["read_path"]
    assert relocated.name.startswith(f"{BundledSourceTypes.read}/")
    assert not absolute.bundled
    assert absolute.bundle_kind is None
    # Same source, same recorded schema; only the location differs.
    assert dict(relocated.recorded) == dict(absolute.recorded)


def test_recorded_schema_keeps_dtype_parameters(
    entries: dict[str, CatalogEntry],
) -> None:
    """Decimal, array and tz-aware timestamp survive with their parameters."""
    (leaf,) = get_source_leaves(entries["exotic"])
    recorded = dict(leaf.recorded)
    assert (recorded["d"].precision, recorded["d"].scale) == (10, 2)
    assert recorded["arr"].value_type.is_int64()
    assert recorded["ts"].timezone == "UTC"


def test_self_join_reports_one_leaf(entries: dict[str, CatalogEntry]) -> None:
    """The registry keys on content hash, so one table read twice is one source."""
    (leaf,) = get_source_leaves(entries["self_join"])
    assert (leaf.kind, leaf.name) == (LeafKind.DATABASE_TABLE, "t")


def test_cache_and_into_backend_report_only_true_sources(
    entries: dict[str, CatalogEntry],
) -> None:
    """CachedNode and RemoteTable subclass DatabaseTable; neither is a source."""
    record = BuildRecord.from_catalog_entry(entries["cached"])
    (leaf,) = record.source_leaves
    assert (leaf.kind, leaf.name) == (LeafKind.DATABASE_TABLE, "t")
    # the nodes an isinstance check would have swallowed really are in the record
    nodes = record.expr_doc["definitions"]["nodes"]
    ops = {
        nodes[ref]["op"] for ref in walk_node_refs(record.expr_doc, SOURCE_WALK_PRUNED)
    }
    assert {"CachedNode", "RemoteTable"} <= ops


def test_pinned_cache_reports_no_external_leaf(
    entries: dict[str, CatalogEntry], world: SimpleNamespace
) -> None:
    """A pin reports neither its cache artifact nor the upstream it discarded."""
    record = BuildRecord.from_catalog_entry(entries["pinned"])
    (leaf,) = record.source_leaves
    assert (leaf.kind, leaf.pinned, leaf.bundled) == (LeafKind.READ, True, False)
    assert leaf.drift_exempt
    assert record.external_leaves == ()

    nodes = record.expr_doc["definitions"]["nodes"]
    assert PinOp.CACHE_TAG in {node["op"] for node in nodes.values()}
    # the discarded upstream read is in the record, and out of the walk's reach
    hash_paths = {
        dict(map(tuple, node.get("read_kwargs", ()))).get("hash_path")
        for node in nodes.values()
    }
    assert str(world.src_path) in hash_paths
    assert leaf.name != str(world.src_path)


def test_bundled_only_entry_has_no_external_leaves(
    entries: dict[str, CatalogEntry],
) -> None:
    record = BuildRecord.from_catalog_entry(entries["bundled_only"])
    assert record.external_leaves == ()
    assert all(leaf.bundled for leaf in record.source_leaves)
    assert dict(record.bundled_counts) == {
        BundledSourceTypes.database_table: 1,
        BundledSourceTypes.inmemory: 1,
    }


def test_mixed_entry_keeps_only_the_external_leaf(
    entries: dict[str, CatalogEntry],
) -> None:
    """One live sqlite table plus one relocated read: the filter must split them."""
    record = BuildRecord.from_catalog_entry(entries["mixed"])
    assert len(record.source_leaves) == 2
    (external,) = record.external_leaves
    assert (external.kind, external.name) == (LeafKind.DATABASE_TABLE, "t")
    assert record.bundled_counts == ((BundledSourceTypes.read, 1),)


def test_leaf_order_is_stable(entries: dict[str, CatalogEntry]) -> None:
    record = BuildRecord.from_catalog_entry(entries["bundled_only"])
    node_refs = tuple(leaf.node_ref for leaf in record.source_leaves)
    assert node_refs == tuple(sorted(node_refs))
    assert record.source_leaves == get_source_leaves(entries["bundled_only"])


def test_reads_only_three_members_and_never_extracts(
    entries: dict[str, CatalogEntry], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three members, read in place: no tempdir, no extraction, no cleanup."""
    read_members = []
    original = BuildZip.read_member_bytes

    def spy(self, member_path):
        read_members.append(Path(member_path).name)
        return original(self, member_path)

    def no_extraction(*args, **kwargs):
        raise AssertionError("build archive must not be extracted")

    monkeypatch.setattr(BuildZip, "read_member_bytes", spy)
    monkeypatch.setattr(zipfile.ZipFile, "extractall", no_extraction)
    monkeypatch.setattr(zipfile.ZipFile, "extract", no_extraction)

    assert get_source_leaves(entries["sqlite"])
    assert read_members == [
        DumpFiles.build_metadata,
        DumpFiles.expr,
        DumpFiles.profiles,
    ]


def test_profile_is_resolvable_from_the_record(
    entries: dict[str, CatalogEntry],
) -> None:
    record = BuildRecord.from_catalog_entry(entries["sqlite"])
    (leaf,) = record.source_leaves
    assert record.get_profile_dict(leaf)["con_name"] == "sqlite"


def test_unloadable_entry_still_yields_leaves(
    tmp_path_factory: pytest.TempPathFactory, world: SimpleNamespace
) -> None:
    """The ticket's core claim: a record that cannot load still reports sources."""
    catalog = make_catalog(tmp_path_factory.mktemp("inspection-corrupt") / "repo")
    entry = catalog.add(pandas_udf_expr(world))

    def corrupt(data: bytes) -> bytes:
        (line,) = (
            line for line in data.splitlines() if line.strip().startswith(b"pickle:")
        )
        return data.replace(line, line.split(b"pickle:")[0] + b"pickle: AAAA")

    rewrite_member(entry.catalog_path, DumpFiles.expr, corrupt)

    with pytest.raises(pickle.UnpicklingError):
        entry.load_expr()

    (leaf,) = get_source_leaves(entry)
    assert (leaf.kind, leaf.name) == (LeafKind.DATABASE_TABLE, "t")


def test_extraction_never_unpickles(
    tmp_path_factory: pytest.TempPathFactory,
    world: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pandas UDF lives as a pickled blob in a node def; the walk never reaches it."""
    catalog = make_catalog(tmp_path_factory.mktemp("inspection-udf") / "repo")
    entry = catalog.add(pandas_udf_expr(world))

    def refuse(*args, **kwargs):
        raise AssertionError("source extraction must not unpickle")

    monkeypatch.setattr(cloudpickle, "loads", refuse)

    (leaf,) = get_source_leaves(entry)
    assert (leaf.kind, leaf.name) == (LeafKind.DATABASE_TABLE, "t")


def test_read_kwargs_are_deep_frozen_so_leaves_hash() -> None:
    """Dict-valued read_kwargs must not make a frozen leaf unhashable."""
    doc = {
        "definitions": {
            "dtypes": {},
            "nodes": {
                "@read_0": {
                    "op": "Read",
                    "name": "src",
                    "method_name": "read_csv",
                    "profile": "p0",
                    "read_kwargs": [
                        ["hash_path", "s3://bucket/src.csv"],
                        ["columns", {"x": "int64"}],
                    ],
                    "schema_ref": "schema_0",
                }
            },
            "schemas": {
                "schema_0": {"x": {"op": "DataType", "type": "Int64", "nullable": True}}
            },
        },
        "expression": {"node_ref": "@read_0"},
    }
    (leaf,) = iter_source_leaves(doc)
    assert dict(dict(leaf.read_kwargs)["columns"]) == {"x": "int64"}
    assert len({leaf}) == 1


def test_dangling_node_ref_names_the_ref() -> None:
    """A corrupt record fails with the missing ref, not a bare KeyError."""
    doc = {"definitions": {"nodes": {}}, "expression": {"node_ref": "@filter_0"}}
    with pytest.raises(ValueError, match="@filter_0"):
        walk_node_refs(doc, SOURCE_WALK_PRUNED)


def map_keyed_node_ref() -> ibis.Expr:
    return ibis.literal({"node_ref": "value"}, type="map<string, string>")


@pytest.mark.parametrize(
    "make_expr",
    [
        pytest.param(lambda t: t.mutate(m=map_keyed_node_ref()), id="literal-value"),
        pytest.param(
            lambda t: t.mutate(
                m=xo.param(
                    "p", "map<string, string>", default=map_keyed_node_ref().op().value
                )
            ),
            id="param-default",
        ),
        pytest.param(lambda t: t.select(node_ref=t.a), id="column-named-node_ref"),
        pytest.param(lambda t: t.select(op=t.a + 1), id="column-named-op"),
    ],
)
def test_node_ref_key_that_is_not_a_ref_is_data(
    tmp_path: Path, make_expr: Callable
) -> None:
    """A ``node_ref`` or ``op`` key whose value is not translated YAML is data."""
    t = xo.memtable({"a": [1]}, name="t")
    path = build_expr(make_expr(t), builds_dir=tmp_path)
    doc = yaml12.parse_yaml((path / DumpFiles.expr).read_text())
    refs = walk_node_refs(doc, SOURCE_WALK_PRUNED)
    assert "value" not in refs
    nodes = doc["definitions"]["nodes"]
    assert {nodes[ref]["op"] for ref in refs} == {"Project", "Read"}


def test_import_does_not_load_the_yaml_translator() -> None:
    """Importing the module stays light: the translator loads on first use."""
    code = (
        "import sys, xorq.catalog.inspection; "
        "print('xorq.ibis_yaml.common' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


@pytest.mark.parametrize(
    "node_def", ["garbled", [1, 2, 3], 7], ids=["str", "list", "int"]
)
def test_non_mapping_node_def_names_the_ref(node_def: object) -> None:
    """A registry entry that is not a mapping fails by name, at the ref.

    It survives `nodes.get(ref) is not None`, is ignored by the walk's
    fall-through arm, and would otherwise crash much later as a bare
    `AttributeError` when `get_node_key` reads its `op`.
    """
    doc = {
        "definitions": {"nodes": {"@read_0": node_def}},
        "expression": {"node_ref": "@read_0"},
    }
    with pytest.raises(ValueError, match="@read_0"):
        walk_node_refs(doc, SOURCE_WALK_PRUNED)
    with pytest.raises(ValueError, match="@read_0"):
        iter_source_leaves(doc)


def test_an_unreachable_non_mapping_node_def_is_ignored() -> None:
    """A damaged entry no `node_ref` reaches is not this record's problem.

    `has_pin` scans the whole registry, so it must skip such an entry rather
    than raise: the leaves come from the walk either way.
    """
    doc = read_doc()
    doc["definitions"]["nodes"]["@garbage_0"] = "garbled"
    (leaf,) = iter_source_leaves(doc)
    assert leaf.node_ref == "@read_0"


@pytest.mark.parametrize(
    ("doc", "match"),
    [
        pytest.param(
            {"expression": {"node_ref": "@read_0"}},
            "has no definitions",
            id="no-definitions",
        ),
        pytest.param(
            {"definitions": {}, "expression": {"node_ref": "@read_0"}},
            "has no nodes",
            id="no-nodes",
        ),
        pytest.param(
            {"definitions": {"nodes": {}}}, "has no expression", id="no-expression"
        ),
    ],
)
def test_truncated_doc_never_reports_zero_sources(doc: dict, match: str) -> None:
    """A doc missing a required member must fail, not read as "no sources"."""
    with pytest.raises(ValueError, match=match):
        iter_source_leaves(doc)


def read_doc(**node_overrides: object) -> dict:
    """A minimal hand-built doc holding one reachable ``Read`` node def.

    An override of ``None`` drops that key from the node def, which is how a
    truncated node def is built.
    """
    node = {
        "op": "Read",
        "name": "src",
        "method_name": "read_parquet",
        "profile": "p0",
        "read_kwargs": [["hash_path", "s3://bucket/src.parquet"]],
        "schema_ref": "schema_0",
    } | node_overrides
    return {
        "definitions": {
            "dtypes": {},
            "nodes": {"@read_0": {k: v for k, v in node.items() if v is not None}},
            "schemas": {
                "schema_0": {"x": {"op": "DataType", "type": "Int64", "nullable": True}}
            },
        },
        "expression": {"node_ref": "@read_0"},
    }


def test_missing_schema_ref_names_the_node() -> None:
    """A leaf node def missing schema_ref fails with the ref, not a KeyError."""
    with pytest.raises(ValueError, match="@read_0"):
        iter_source_leaves(read_doc(schema_ref=None))


def test_build_record_is_deep_frozen_and_hashable() -> None:
    """Cached leaves cannot go stale under a mutated doc, and the record hashes."""
    record = BuildRecord(expr_doc=read_doc(), profiles={"p0": {"con_name": "duckdb"}})
    assert len({record}) == 1
    with pytest.raises(TypeError):
        record.expr_doc["definitions"] = {}
    with pytest.raises(TypeError):
        record.expr_doc["definitions"]["nodes"]["@read_1"] = {}


@pytest.mark.parametrize(
    "read_kwargs",
    [
        pytest.param([["hash_path", "s3://b/a", "extra"]], id="wrong-length"),
        pytest.param([5], id="scalar-entry"),
        pytest.param([None], id="null-entry"),
        pytest.param([{"a": 1, "b": 2}], id="mapping-entry"),
        pytest.param(["ab"], id="two-char-string-entry"),
        pytest.param([[["a"], "b"]], id="unhashable-key"),
        pytest.param("hash_path", id="not-a-list"),
        pytest.param({}, id="empty-mapping"),
    ],
)
def test_malformed_read_kwargs_names_the_node(read_kwargs: object) -> None:
    """A read_kwargs entry that is not a pair fails with the ref, not a dict error.

    A mapping or a two-character string would coerce into a plausible pair, so
    both must be rejected rather than read as a fabricated kwarg, and an
    unhashable key would otherwise reach `dict()` as a bare TypeError.
    """
    with pytest.raises(ValueError, match="@read_0"):
        iter_source_leaves(read_doc(read_kwargs=read_kwargs))


@pytest.mark.parametrize(
    "snapshot_id",
    [
        pytest.param("123", id="string"),
        pytest.param(1.5, id="float"),
        pytest.param(True, id="bool"),
    ],
)
def test_malformed_snapshot_id_names_the_node(snapshot_id: object) -> None:
    with pytest.raises(ValueError, match="@read_0"):
        iter_source_leaves(read_doc(snapshot_id=snapshot_id))


def test_null_read_kwargs_names_the_node() -> None:
    """A `read_kwargs:` truncated to null is corruption, not an absent key.

    `_read_to_yaml` writes `read_kwargs` for every `Read`, so a null value is a
    damaged archive. Reading it as empty would drop `read_path`, turning a
    bundled read into a plausible external leaf that a drift check then flags.
    """
    doc = read_doc()
    doc["definitions"]["nodes"]["@read_0"]["read_kwargs"] = None
    with pytest.raises(ValueError, match="@read_0"):
        iter_source_leaves(doc)


def test_absent_read_kwargs_is_legal() -> None:
    """A read node def with no read_kwargs key reads as an external, unbundled leaf."""
    (leaf,) = iter_source_leaves(read_doc(read_kwargs=None))
    assert leaf.read_kwargs == ()
    assert not leaf.bundled


def test_an_unreachable_registry_node_is_not_a_source() -> None:
    """A leaf node def no node_ref reaches is not this record's source.

    The registry accumulates node defs the final expression never reaches, such
    as pre-rewrite ones registered before `_replace_tables` substitutes them, so
    leaves come from a walk out of `expression`. A flat scan of
    `definitions.nodes` would report the stale node too.
    """
    doc = read_doc()
    doc["definitions"]["nodes"]["@read_1"] = {
        "op": "DatabaseTable",
        "name": "stale",
        "table": "stale",
        "profile": "p0",
        "schema_ref": "schema_0",
    }
    assert walk_node_refs(doc, SOURCE_WALK_PRUNED) == frozenset({"@read_0"})
    (leaf,) = iter_source_leaves(doc)
    assert leaf.node_ref == "@read_0"


def test_unknown_registry_section_is_dropped() -> None:
    """A registry section a newer xorq added must not break extraction."""
    doc = read_doc()
    doc["definitions"]["future_section"] = {"x": 1}
    (leaf,) = iter_source_leaves(doc)
    assert leaf.kind == LeafKind.READ


def test_translation_context_never_carries_node_defs() -> None:
    """The translator is handed schemas and dtypes, never `definitions.nodes`.

    `nodes` is where the UDF pickle blobs live, and `translate_from_yaml` is an
    unbounded `lru_cache` keyed on the context, so a registry handed to it is
    pinned for the life of the process, once per entry over a `check-sources`
    sweep. Schema rendering does not need them, and this asserts they are absent
    rather than leaving it to `get_schema` happening not to look.
    """
    doc = read_doc()
    registry = translation_context(doc).registry
    assert registry.nodes == {}
    assert registry.schemas == doc["definitions"]["schemas"]


def test_a_dtype_ref_schema_resolves_through_the_registry() -> None:
    """A recorded schema written as a `dtype_ref` renders, which is why `dtypes` rides along.

    `register_schema` inlines its dtypes today (`_datatype_to_yaml` does that
    whenever `context is None`), so only an archive written when it did not
    exercises the `dtypes` member of `SCHEMA_REGISTRY_KEYS`. Without a case that
    resolves a ref, dropping that key would break every such archive with a green
    suite.
    """
    doc = read_doc()
    doc["definitions"]["dtypes"] = {
        "dtype_0": {"op": "DataType", "type": "Int64", "nullable": True}
    }
    doc["definitions"]["schemas"]["schema_0"] = {"x": {"dtype_ref": "dtype_0"}}
    (leaf,) = iter_source_leaves(doc)
    assert leaf.recorded == xo.schema({"x": "int64"})


def test_unknown_bundle_prefix_stays_bundled() -> None:
    """An unrecognized bundle dir degrades the kind, it does not kill the report."""
    doc = read_doc(read_kwargs=[["read_path", "future_bundle/src.parquet"]])
    (leaf,) = iter_source_leaves(doc)
    assert leaf.bundled
    assert leaf.bundle_kind is None


def test_windows_separator_bundle_prefix_is_recognized() -> None:
    """An archive written on Windows stores `\\`, and its kind must still resolve."""
    doc = read_doc(read_kwargs=[["read_path", "reads\\src.parquet"]])
    (leaf,) = iter_source_leaves(doc)
    assert leaf.bundled
    assert leaf.bundle_kind == BundledSourceTypes.read


def test_bundled_counts_tolerates_unknown_kind() -> None:
    """A known and an unknown bundle kind sort together, they do not raise."""
    doc = read_doc(read_kwargs=[["read_path", "reads/known.parquet"]])
    node = doc["definitions"]["nodes"]["@read_0"]
    doc["definitions"]["nodes"]["@read_1"] = node | {
        "name": "other",
        "read_kwargs": [["read_path", "future_bundle/src.parquet"]],
    }
    doc["expression"] = {
        "left": {"node_ref": "@read_0"},
        "right": {"node_ref": "@read_1"},
    }
    record = BuildRecord(expr_doc=doc, profiles={})
    assert record.bundled_counts == ((BundledSourceTypes.read, 1), (None, 1))


def cache_tag_doc(live_upstream: bool) -> dict:
    """A pinned cache over one table, which a live branch optionally also reads."""
    expression = {"node_ref": "@cachetag_0"}
    if live_upstream:
        expression = {"left": expression, "right": {"node_ref": "@databasetable_0"}}
    return {
        "definitions": {
            "dtypes": {},
            "nodes": {
                "@read_0": {
                    "op": "Read",
                    "name": "cache_key",
                    "method_name": "read_parquet",
                    "profile": "p0",
                    "read_kwargs": [["hash_path", "/home/me/.cache/cache_key.parquet"]],
                    "schema_ref": "schema_0",
                },
                "@databasetable_0": {
                    "op": "DatabaseTable",
                    "table": "t",
                    "profile": "p1",
                    "schema_ref": "schema_0",
                },
                "@cachetag_0": {
                    "op": "CacheTag",
                    "parent": {"node_ref": "@read_0"},
                    "uncached": {"node_ref": "@databasetable_0"},
                    "cache": {"op": "ParquetCache"},
                    "schema_ref": "schema_0",
                },
            },
            "schemas": {
                "schema_0": {"x": {"op": "DataType", "type": "Int64", "nullable": True}}
            },
        },
        "expression": expression,
    }


def test_pin_hides_the_upstream_it_discarded() -> None:
    (leaf,) = iter_source_leaves(cache_tag_doc(live_upstream=False))
    assert (leaf.node_ref, leaf.pinned) == ("@read_0", True)


def test_a_leaf_shared_with_a_live_branch_stays_live() -> None:
    """`under_pin - live`: only a leaf reachable ONLY through the pin is pinned."""
    leaves = {leaf.node_ref: leaf for leaf in iter_source_leaves(cache_tag_doc(True))}
    assert leaves["@read_0"].pinned
    assert not leaves["@databasetable_0"].pinned
    record = BuildRecord(expr_doc=cache_tag_doc(True), profiles={})
    (external,) = record.external_leaves
    assert external.node_ref == "@databasetable_0"


def test_read_without_hash_path_falls_back_to_the_node_name() -> None:
    """The fallback is lazy: a present hash_path must not need `name` at all."""
    (leaf,) = iter_source_leaves(read_doc(read_kwargs=None))
    assert leaf.name == "src"
    # The name is a display fallback; a node name is not a recorded path.
    assert leaf.paths == ()
    (named,) = iter_source_leaves(read_doc(name=None))
    assert named.name == "s3://bucket/src.parquet"
    assert named.paths == ("s3://bucket/src.parquet",)


def test_read_table_falls_back_to_the_node_name() -> None:
    """A Read whose read_kwargs omit table_name still reports its table.

    `make_read_kwargs` fills `table_name` by binding the backend method's
    signature, so a backend naming that parameter differently omits it, while
    `_read_to_yaml` writes `name` either way.
    """
    (leaf,) = iter_source_leaves(read_doc())
    assert leaf.name == "s3://bucket/src.parquet"
    assert leaf.table == "src"


def test_read_missing_both_path_and_name_names_the_node() -> None:
    with pytest.raises(ValueError, match="@read_0"):
        iter_source_leaves(read_doc(read_kwargs=None, name=None))


def test_missing_op_names_the_node() -> None:
    with pytest.raises(ValueError, match="@read_0"):
        iter_source_leaves(read_doc(op=None))


def test_dangling_profile_ref_names_the_profile() -> None:
    """A leaf naming a profile the record does not hold is a corrupt record."""
    record = BuildRecord(expr_doc=read_doc(), profiles={})
    (leaf,) = record.source_leaves
    with pytest.raises(ValueError, match="p0"):
        record.get_profile_dict(leaf)


def test_profileless_record_still_reports_leaves(
    tmp_path_factory: pytest.TempPathFactory, world: SimpleNamespace
) -> None:
    """A record whose profiles.yaml parses to nothing is still readable.

    `empty_ok` covers the one member that is legitimately empty. Without it a
    valid, profile-less record would fail as hard as a truncated one.
    """
    catalog = make_catalog(tmp_path_factory.mktemp("inspection-noprofiles") / "repo")
    entry = catalog.add(world.con.table("t").filter(xo._.a > 1))
    rewrite_member(entry.catalog_path, DumpFiles.profiles, lambda data: b"")
    record = BuildRecord.from_catalog_entry(entry)
    assert record.profiles == {}
    (leaf,) = get_source_leaves(entry)
    assert (leaf.kind, leaf.name) == (LeafKind.DATABASE_TABLE, "t")


def test_unparsable_expr_member_names_the_file(
    tmp_path_factory: pytest.TempPathFactory, world: SimpleNamespace
) -> None:
    """An empty expr.yaml must fail naming the member, not as an attrs TypeError."""
    catalog = make_catalog(tmp_path_factory.mktemp("inspection-empty") / "repo")
    entry = catalog.add(world.con.table("t").filter(xo._.a > 1))
    rewrite_member(entry.catalog_path, DumpFiles.expr, lambda data: b"")
    with pytest.raises(ValueError, match=DumpFiles.expr):
        get_source_leaves(entry)


@pytest.mark.parametrize(
    "text",
    [pytest.param("", id="empty"), pytest.param("- a\n- b\n", id="list")],
)
def test_a_build_dir_expr_that_is_not_a_mapping_names_the_file(
    tmp_path: Path, world: SimpleNamespace, text: str
) -> None:
    """`from_build_dir` shares `from_reader`'s check, not just the zip path."""
    build_dir = build_expr(
        world.con.table("t").filter(xo._.a > 1), builds_dir=tmp_path / "builds"
    )
    (build_dir / DumpFiles.expr).write_text(text)
    with pytest.raises(ValueError, match=DumpFiles.expr):
        BuildRecord.from_build_dir(build_dir)


def test_a_build_dir_with_empty_profiles_still_loads(
    tmp_path: Path, world: SimpleNamespace
) -> None:
    build_dir = build_expr(
        world.con.table("t").filter(xo._.a > 1), builds_dir=tmp_path / "builds"
    )
    (build_dir / DumpFiles.profiles).write_text("")
    record = BuildRecord.from_build_dir(build_dir)
    assert record.profiles == {}
    (leaf,) = record.source_leaves
    assert (leaf.kind, leaf.name) == (LeafKind.DATABASE_TABLE, "t")


def with_format_version(version: object) -> Callable[[bytes], bytes]:
    """A ``rewrite_member`` rewrite setting build_metadata.json's version."""
    return lambda data: json.dumps(
        json.loads(data) | {"metadata_version": version}
    ).encode()


def test_a_catalog_entry_with_a_newer_build_format_is_refused(
    tmp_path_factory: pytest.TempPathFactory, world: SimpleNamespace
) -> None:
    """Drift, refresh and rebase read entries through the record, not load_expr."""
    catalog = make_catalog(tmp_path_factory.mktemp("inspection-newer") / "repo")
    entry = catalog.add(world.con.table("t").filter(xo._.a > 1))
    newer = BUILD_FORMAT_VERSION + 1
    rewrite_member(
        entry.catalog_path, DumpFiles.build_metadata, with_format_version(newer)
    )
    with pytest.raises(
        BuildFormatVersionError,
        match=f"build format version {newer} is newer than {BUILD_FORMAT_VERSION}",
    ):
        BuildRecord.from_catalog_entry(entry)


def test_a_catalog_entry_with_an_unreadable_build_format_is_refused(
    tmp_path_factory: pytest.TempPathFactory, world: SimpleNamespace
) -> None:
    catalog = make_catalog(tmp_path_factory.mktemp("inspection-unreadable") / "repo")
    entry = catalog.add(world.con.table("t").filter(xo._.a > 1))
    rewrite_member(
        entry.catalog_path, DumpFiles.build_metadata, with_format_version("2")
    )
    with pytest.raises(BuildFormatVersionError, match="is not an integer"):
        BuildRecord.from_catalog_entry(entry)


NOT_UTF8_BUILD_METADATA = b'{"metadata_version": 1, "x": "\xff\xfe"}'


def test_a_catalog_entry_with_non_utf8_build_metadata_is_refused(
    tmp_path_factory: pytest.TempPathFactory, world: SimpleNamespace
) -> None:
    catalog = make_catalog(tmp_path_factory.mktemp("inspection-not-utf8") / "repo")
    entry = catalog.add(world.con.table("t").filter(xo._.a > 1))
    rewrite_member(
        entry.catalog_path,
        DumpFiles.build_metadata,
        lambda _: NOT_UTF8_BUILD_METADATA,
    )
    with pytest.raises(BuildFormatVersionError, match="is not valid JSON"):
        BuildRecord.from_catalog_entry(entry)


def test_a_build_dir_with_non_utf8_build_metadata_is_refused(
    tmp_path: Path, world: SimpleNamespace
) -> None:
    build_dir = build_expr(
        world.con.table("t").filter(xo._.a > 1), builds_dir=tmp_path / "builds"
    )
    (build_dir / DumpFiles.build_metadata).write_bytes(NOT_UTF8_BUILD_METADATA)
    with pytest.raises(BuildFormatVersionError, match="is not valid JSON"):
        BuildRecord.from_build_dir(build_dir)


def test_a_build_dir_with_a_newer_build_format_is_refused(
    tmp_path: Path, world: SimpleNamespace
) -> None:
    """Refused before expr.yaml is read: a newer format may not parse at all."""
    build_dir = build_expr(
        world.con.table("t").filter(xo._.a > 1), builds_dir=tmp_path / "builds"
    )
    metadata_path = build_dir / DumpFiles.build_metadata
    metadata_path.write_bytes(
        with_format_version(BUILD_FORMAT_VERSION + 1)(metadata_path.read_bytes())
    )
    (build_dir / DumpFiles.expr).write_text("")
    with pytest.raises(BuildFormatVersionError, match="is newer than"):
        BuildRecord.from_build_dir(build_dir)


def test_a_build_dir_without_build_metadata_reads_as_legacy(
    tmp_path: Path, world: SimpleNamespace
) -> None:
    build_dir = build_expr(
        world.con.table("t").filter(xo._.a > 1), builds_dir=tmp_path / "builds"
    )
    (build_dir / DumpFiles.build_metadata).unlink()
    (leaf,) = BuildRecord.from_build_dir(build_dir).source_leaves
    assert (leaf.kind, leaf.name) == (LeafKind.DATABASE_TABLE, "t")
