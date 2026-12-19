"""`xorq catalog lineage` -- the three detail levels over a stored sidecar.

The command never re-walks the expression: every level is read or derived from
the `LineageDAG` in `expr_metadata.json`, so these tests build entries once and
assert on what the sidecar carries.
"""

from __future__ import annotations

import json
import shutil

import pytest
import yaml12
from click.testing import CliRunner

import xorq.api as xo
import xorq.common.utils.lineage_utils as lineage_utils
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli
from xorq.catalog.tests.sidecar_fixture import build_composed_catalog
from xorq.common.utils.lineage_utils import LineageDAG, _mermaid_id


@pytest.fixture
def backend_type() -> str:
    """Every level reads the stored sidecar, which no storage backend changes."""
    return "git"


@pytest.fixture
def catalog_with_udxf(catalog_path: str) -> tuple[str, str]:
    """A catalog holding one duckdb -> xorq join over a FlightUDXF.

    Construction and build only -- no Flight server is started.
    """
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    duck = xo.duckdb.connect()
    con = xo.connect()

    customers = duck.create_table(
        "raw_customers",
        xo.memtable({"id": [1, 2], "name": ["a", "b"]}, name="c_src").to_pyarrow(),
    )
    orders = con.create_table(
        "raw_orders",
        xo.memtable({"id": [1, 2], "amount": [1.0, 2.0]}, name="o_src").to_pyarrow(),
    )
    enriched = xo.expr.relations.flight_udxf(
        orders,
        process_df=lambda df: df.assign(score=df.amount * 2),
        maybe_schema_in=orders.schema(),
        maybe_schema_out=xo.schema(orders.schema() | {"score": "float64"}),
        con=con,
        make_udxf_kwargs={"name": "OrderEnricher"},
    )
    expr = customers.into_backend(con, "customers_in").join(enriched, "id")

    entry = catalog.add(expr, aliases=("udxf-demo",))
    return catalog_path, entry.name


def test_lineage_compact_is_the_default_level(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(cli, ["--path", catalog_path, "lineage", name])

    assert result.exit_code == 0, result.output
    assert "UDXF[OrderEnricher] : 2→3 cols" in result.output
    assert "(+score)" in result.output
    # a tree, not a flat chain, with the nested input under the UDXF
    assert "└── " in result.output
    assert "↳ " in result.output
    # and the same output as asking for it explicitly
    explicit = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "--level", "compact"]
    )
    assert explicit.output == result.output


def test_lineage_accepts_an_alias(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    by_alias = runner.invoke(cli, ["--path", catalog_path, "lineage", "udxf-demo"])
    by_name = runner.invoke(cli, ["--path", catalog_path, "lineage", name])

    assert by_alias.exit_code == 0, by_alias.output
    assert by_alias.output == by_name.output


def test_lineage_boundaries_is_one_tab_separated_line_per_boundary(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "-l", "boundaries"]
    )

    assert result.exit_code == 0, result.output
    rows = [
        line.split("\t")
        for line in result.output.splitlines()
        if line and not line.startswith("#")
    ]
    assert rows
    assert all(len(row) == 3 for row in rows), rows

    kinds = {kind for _, kind, _ in rows}
    assert {"join", "engine_crossing", "ingestion", "flight_udxf"} <= kinds
    assert all(node_id.startswith("@") for node_id, _, _ in rows)
    # no tree glyphs: this level is for grep and cut
    assert "└──" not in result.output

    # the Flight boundary reports its nested scope on a comment line
    [nested] = [
        line for line in result.output.splitlines() if line.startswith("# nested")
    ]
    assert "root=@" in nested
    assert "node" in nested


def test_lineage_raw_is_the_stored_dag_as_json(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(cli, ["--path", catalog_path, "lineage", name, "-l", "raw"])

    assert result.exit_code == 0, result.output
    raw = json.loads(result.output)

    assert raw["version"] == lineage_utils.LINEAGE_VERSION == 5
    assert raw["root"].startswith("@")
    # every node, not just the boundaries the compact view keeps
    assert len(raw["nodes"]) > len([n for n in raw["nodes"] if n.get("is_boundary")])
    assert set(raw["edges"][0]) == {"from", "to", "scope"}

    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    stored = catalog.get_catalog_entry(name).metadata.lineage
    assert raw == json.loads(json.dumps(stored.to_dict(), default=str))


def _lineage_dag(catalog_path: str, name: str) -> LineageDAG:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    return catalog.get_catalog_entry(name).metadata.lineage


def test_lineage_node_by_kind_prints_the_subtree_feeding_it(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    """`--node` scopes the compact tree to what feeds that node -- including the
    UDXF's nested input lineage, which lives in its own scope."""
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "--node", "flight_udxf"]
    )

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith("UDXF[OrderEnricher] : 2→3 cols")
    assert "↳ " in lines[1]
    # scoped: the join and the duckdb side of the graph are not in this subtree
    assert "Join(" not in result.output
    assert "raw_customers" not in result.output


def test_lineage_node_by_hash_and_by_label_agree(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    """The content hash is the durable handle; the @label is the doc-local one."""
    catalog_path, name = catalog_with_udxf
    dag = _lineage_dag(catalog_path, name)
    [udxf] = dag.boundaries(kind="flight_udxf")

    by_hash = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "--node", udxf["node_hash"]]
    )
    by_label = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "--node", udxf["id"]]
    )

    assert by_hash.exit_code == 0, by_hash.output
    assert by_hash.output == by_label.output
    assert "UDXF[OrderEnricher]" in by_hash.output


def test_lineage_node_by_tag_value(runner: CliRunner, catalog_path: str) -> None:
    """A tag resolves by its *value*, not just by the `tag:<value>` kind."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    tagged = xo.memtable({"x": [1, 2]}, name="sales").tag(tag="bsl", name="flights")
    entry = catalog.add(tagged)

    by_value = runner.invoke(
        cli, ["--path", catalog_path, "lineage", entry.name, "--node", "bsl"]
    )
    by_kind = runner.invoke(
        cli, ["--path", catalog_path, "lineage", entry.name, "--node", "tag"]
    )

    assert by_value.exit_code == 0, by_value.output
    assert "Tag[bsl]" in by_value.output
    assert by_value.output == by_kind.output


def test_lineage_node_prints_every_match(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    """A kind handle resolves to several nodes; each gets its own subtree."""
    catalog_path, name = catalog_with_udxf
    dag = _lineage_dag(catalog_path, name)
    # each in-memory table is stored, and so shown, as a Read of its parquet
    tables = dag.boundaries(kind="ingestion")
    assert len(tables) > 1

    result = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "--node", "ingestion"]
    )

    assert result.exit_code == 0, result.output
    blocks = [b for b in result.output.split("\n\n") if b.strip()]
    assert len(blocks) == len(tables)
    assert "raw_customers" in result.output
    assert "raw_orders" in result.output


def test_lineage_node_with_raw_prints_only_the_matched_nodes(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(
        cli,
        ["--path", catalog_path, "lineage", name, "--node", "flight_udxf", "-l", "raw"],
    )

    assert result.exit_code == 0, result.output
    [node] = json.loads(result.output)
    assert node["boundary_kind"] == "flight_udxf"
    assert node["udxf_class"] == "OrderEnricher"
    # the whole DAG's keys are absent: this is a node list, not the document
    assert "nodes" not in node and "edges" not in node


def test_lineage_node_with_boundaries_reports_capabilities_and_scope(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "lineage",
            name,
            "--node",
            "flight_udxf",
            "-l",
            "boundaries",
        ],
    )

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].split("\t")[1] == "flight_udxf"
    assert any(line.startswith("# capabilities\t") for line in lines)
    assert any(line.startswith("# nested\t") for line in lines)
    # capability lines are for the expansion case only
    listing = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "-l", "boundaries"]
    )
    assert "# capabilities" not in listing.output


def test_lineage_node_of_an_unknown_handle_points_at_boundaries(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "--node", "no-such-node"]
    )

    assert result.exit_code != 0
    assert "No lineage node matches 'no-such-node'" in result.output
    assert "--level boundaries" in result.output


def test_lineage_format_defaults_to_text(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    default = runner.invoke(cli, ["--path", catalog_path, "lineage", name])
    explicit = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "--format", "text"]
    )

    assert default.exit_code == 0, default.output
    assert default.output == explicit.output
    assert "flowchart" not in default.output


def test_lineage_format_mermaid_emits_a_flowchart(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "-f", "mermaid"]
    )

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == "flowchart TD"
    assert any("UDXF[OrderEnricher]" in line for line in lines)
    assert any(line.strip().startswith("subgraph ") for line in lines)
    assert any("-->" in line for line in lines)
    assert any(line.strip().startswith("classDef ") for line in lines)
    # tree glyphs belong to the text renderer only
    assert "└──" not in result.output


def test_lineage_format_mermaid_honours_node(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "lineage",
            name,
            "--node",
            "flight_udxf",
            "-f",
            "mermaid",
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == "flowchart TD"
    assert "UDXF[OrderEnricher]" in result.output
    assert "Join(" not in result.output


def test_lineage_format_mermaid_rejects_the_boundaries_level(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    """`boundaries` is a flat listing: keeping the edges would just re-spell the
    compact graph, dropping them would draw node soup."""
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(
        cli,
        ["--path", catalog_path, "lineage", name, "-f", "mermaid", "-l", "boundaries"],
    )

    assert result.exit_code != 0, result.output
    assert "'boundaries' is a flat listing" in result.output


def test_lineage_raw_mermaid_expands_the_collapsed_runs(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    """`raw` is the stored graph, so mermaid draws it un-collapsed: the ops that
    the compact view folds into `via` become real nodes."""
    catalog_path, name = catalog_with_udxf

    compact = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "-f", "mermaid"]
    )
    expanded = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "-f", "mermaid", "-l", "raw"]
    )

    assert expanded.exit_code == 0, expanded.output
    assert expanded.output.splitlines()[0] == "flowchart TD"
    # not JSON: --format wins over the level's own listing format
    assert not expanded.output.lstrip().startswith("{")

    def declared(output: str) -> set[str]:
        return {
            line.strip().split("[", 1)[0]
            for line in output.splitlines()
            if "[" in line and not line.strip().startswith(("subgraph", "class"))
        }

    assert declared(compact.output) < declared(expanded.output)
    # the plumbing the compact view hides behind `via`
    assert "Field:" in expanded.output
    assert "|via " in compact.output
    assert "|via " not in expanded.output
    # and it carries a receding class of its own
    assert "classDef unknown " in expanded.output


def test_lineage_raw_mermaid_honours_node(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    """Expanding one node: the ops under it, nothing above it."""
    catalog_path, name = catalog_with_udxf
    dag = _lineage_dag(catalog_path, name)
    crossing, *_ = dag.boundaries(kind="engine_crossing")

    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "lineage",
            name,
            "--node",
            crossing["id"],
            "-l",
            "raw",
            "-f",
            "mermaid",
        ],
    )

    assert result.exit_code == 0, result.output
    assert _mermaid_id(crossing["id"]) in result.output
    assert _mermaid_id(dag.root) not in result.output


def test_lineage_expand_lists_a_nodes_columns_in_the_diagram(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    """`--expand` opens one node up: its columns are listed inside it, and the
    graph around it keeps its shape."""
    catalog_path, name = catalog_with_udxf
    dag = _lineage_dag(catalog_path, name)
    [join] = dag.boundaries(kind="join")

    compact = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "-f", "mermaid"]
    )
    expanded = runner.invoke(
        cli,
        ["--path", catalog_path, "lineage", name, "-f", "mermaid", "--expand", "join"],
    )

    assert expanded.exit_code == 0, expanded.output
    # same nodes and edges: only the join's label grew
    assert len(expanded.output.splitlines()) == len(compact.output.splitlines())
    assert _mermaid_id(dag.root) in expanded.output
    [label] = [
        line
        for line in expanded.output.splitlines()
        if _mermaid_id(join["id"]) + "[" in line
    ]
    for column in dag.by_id[join["id"]]["schema"]:
        assert column in label
    assert "<br/>" in label


def test_lineage_expand_lists_a_nodes_columns_in_the_text_tree(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    """The tree expands the same way the TUI's Lineage panel does: one row per
    column under the node, with the rest of the tree untouched."""
    catalog_path, name = catalog_with_udxf
    dag = _lineage_dag(catalog_path, name)
    [join] = dag.boundaries(kind="join")
    schema = dag.by_id[join["id"]]["schema"]

    compact = runner.invoke(cli, ["--path", catalog_path, "lineage", name])
    expanded = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "--expand", "join"]
    )

    assert expanded.exit_code == 0, expanded.output
    assert not expanded.output.lstrip().startswith("flowchart")
    added = len(expanded.output.splitlines()) - len(compact.output.splitlines())
    assert added == len(schema)
    for column in schema:
        assert column in expanded.output
    # the collapsed runs are still collapsed: expanding says nothing about them
    assert ("via [" in compact.output) == ("via [" in expanded.output)


def test_lineage_expand_of_a_flight_boundary_shows_the_transition(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    """A Flight boundary changes the schema across it, so both sides are listed."""
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(
        cli,
        ["--path", catalog_path, "lineage", name, "--expand", "flight_udxf"],
    )

    assert result.exit_code == 0, result.output
    assert "in " in result.output
    assert "out " in result.output


def test_lineage_expand_accepts_the_same_handles_as_node(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf
    dag = _lineage_dag(catalog_path, name)
    [join] = dag.boundaries(kind="join")

    by_kind, by_label, by_hash = (
        runner.invoke(
            cli,
            ["--path", catalog_path, "lineage", name, "-f", "mermaid", "--expand", h],
        )
        for h in ("join", join["id"], join["node_hash"])
    )

    assert by_kind.exit_code == 0, by_kind.output
    assert by_kind.output == by_label.output == by_hash.output


def test_lineage_expand_needs_a_tree_or_a_diagram(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    with_raw = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "lineage",
            name,
            "-l",
            "raw",
            "--expand",
            "join",
        ],
    )
    unknown = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "-f", "mermaid", "--expand", "x"]
    )

    assert with_raw.exit_code != 0
    assert "already prints every stored field" in with_raw.output
    assert unknown.exit_code != 0
    assert "No lineage node matches 'x'" in unknown.output


def test_lineage_rejects_an_unknown_level(
    runner: CliRunner, catalog_with_udxf: tuple[str, str]
) -> None:
    catalog_path, name = catalog_with_udxf

    result = runner.invoke(
        cli, ["--path", catalog_path, "lineage", name, "-l", "verbose"]
    )

    assert result.exit_code != 0
    assert "'compact', 'boundaries', 'raw'" in result.output


def test_lineage_of_an_unknown_entry_points_at_list(
    runner: CliRunner, catalog_path: str
) -> None:
    result = runner.invoke(cli, ["--path", catalog_path, "lineage", "no-such-entry"])

    assert result.exit_code != 0
    assert "not found" in result.output
    assert "xorq catalog list" in result.output


def test_lineage_of_a_sidecar_without_lineage_explains_itself(
    runner: CliRunner, catalog_path: str
) -> None:
    """A sidecar written before lineage existed has `lineage: None`; the command
    says how to get one rather than printing an empty tree."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    entry = catalog.add(xo.memtable({"a": [1]}, name="no_lineage"))
    sidecar = yaml12.parse_yaml(entry.metadata_path.read_text())
    sidecar["expr_metadata"]["lineage"] = None
    entry.metadata_path.write_text(yaml12.format_yaml(sidecar))

    result = runner.invoke(cli, ["--path", catalog_path, "lineage", entry.name])

    assert result.exit_code != 0
    assert "no lineage in its metadata sidecar" in result.output


# ── --upstreams: joining an entry's lineage to its catalog sources' ─────────
#
# From lineage version 4 an entry's lineage stops at its catalog sources;
# `--upstreams` joins each upstream's own lineage back in. The fixture is the
# composed catalog of test_sidecar_size:
# `composed` reads `accounts`, `event-totals` and `customers`, and
# `event-totals` reads `events`, so the join is two entries deep.


@pytest.fixture(scope="module")
def composed_catalog(tmp_path_factory):
    path = tmp_path_factory.mktemp("upstreams") / "catalog"
    return build_composed_catalog(path)


def _raw(runner, path, *args):
    result = runner.invoke(
        cli, ["--path", str(path), "lineage", "composed", "--level", "raw", *args]
    )
    assert result.exit_code == 0, result.output
    return LineageDAG.from_dict(json.loads(result.stdout)), result.stderr


def _stored(composed, alias):
    return composed.catalog.get_catalog_entry(alias, maybe_alias=True).metadata.lineage


def _source_leaf(dag, alias):
    """The RemoteTable id under the catalog-source tag for *alias*."""
    by_id = dag.by_id
    (tag,) = (n for n in dag.nodes if n.get("tag_metadata", {}).get("alias") == alias)
    (leaf,) = (
        e["to"]
        for e in dag.edges
        if e["from"] == tag["id"] and by_id[e["to"]]["type"] == "RemoteTable"
    )
    return leaf


def test_upstreams_off_prints_the_stored_lineage(runner, composed_catalog):
    path = composed_catalog.catalog.repo_path
    dag, stderr = _raw(runner, path)

    assert dag.to_dict() == _stored(composed_catalog, "composed").to_dict()
    assert "Read" not in {n["type"] for n in dag.nodes}
    assert stderr == ""


def test_upstreams_splices_each_source_under_its_remote_table(runner, composed_catalog):
    composed = composed_catalog
    own = _stored(composed, "composed")
    dag, stderr = _raw(runner, composed.catalog.repo_path, "--upstreams")

    # the entry's own nodes are all there, unchanged
    assert set(own.by_id) <= set(dag.by_id)
    for alias in ("accounts", "event-totals", "customers"):
        upstream = _stored(composed, alias)
        prefix = f"{composed.entry_name(alias)}:"
        # each upstream's own nodes, under its prefix, keeping their hashes
        spliced = {i for i in dag.by_id if i.startswith(prefix)}
        assert {f"{prefix}{i}" for i in upstream.by_id} <= spliced
        assert {
            dag.by_id[f"{prefix}{n['id']}"]["node_hash"] for n in upstream.nodes
        } == {n["node_hash"] for n in upstream.nodes}
        # hung under the source's RemoteTable
        leaf = _source_leaf(own, alias)
        assert {"from": leaf, "to": f"{prefix}{upstream.root}", "scope": "root"} in (
            dag.edges
        )
    # two entries deep: events, under event-totals' own source
    events = f"{composed.entry_name('event-totals')}:{composed.entry_name('events')}:"
    assert any(i.startswith(events) for i in dag.by_id)
    assert stderr == ""


def test_upstreams_compact_tree_reaches_the_upstream_tables(runner, composed_catalog):
    path = str(composed_catalog.catalog.repo_path)
    plain = runner.invoke(cli, ["--path", path, "lineage", "composed"])
    joined = runner.invoke(cli, ["--path", path, "lineage", "composed", "-u"])

    assert plain.exit_code == joined.exit_code == 0, joined.output
    # each upstream's table, stored as a Read of its parquet
    assert "Read[" not in plain.stdout
    assert joined.stdout.count("Read[") == 3


def test_upstreams_stops_at_the_depth_bound(runner, composed_catalog):
    composed = composed_catalog
    dag, stderr = _raw(
        runner, composed.catalog.repo_path, "--upstreams", "--upstream-depth", "1"
    )

    totals = f"{composed.entry_name('event-totals')}:"
    assert any(i.startswith(totals) for i in dag.by_id)
    assert not any(
        i.startswith(f"{totals}{composed.entry_name('events')}:") for i in dag.by_id
    )
    assert stderr == (
        f"# upstreams: events ({composed.entry_name('events')}): "
        "not expanded, the depth bound was reached\n"
    )


def test_upstreams_names_an_absent_upstream_and_prints_the_rest(
    runner, composed_catalog, tmp_path
):
    path = tmp_path / "catalog"
    shutil.copytree(composed_catalog.catalog.repo_path, path, symlinks=True)
    catalog = Catalog.from_kwargs(path=str(path), init=False)
    accounts = composed_catalog.entry_name("accounts")
    catalog.remove(accounts)

    result = runner.invoke(cli, ["--path", str(path), "lineage", "composed", "-u"])

    assert result.exit_code == 0, result.output
    assert result.stderr == (
        f"# upstreams: accounts ({accounts}): not in this catalog, not expanded\n"
    )
    # the other two upstreams still joined
    assert result.stdout.count("Read[") == 2


def _lineage(runner, path, name, *args):
    result = runner.invoke(cli, ["--path", str(path), "lineage", name, *args])
    assert result.exit_code == 0, result.output
    return result


def test_upstreams_every_level_and_format_reads_the_joined_graph(
    runner, composed_catalog
):
    composed = composed_catalog
    path = composed.catalog.repo_path
    events = composed.entry_name("events")
    totals = composed.entry_name("event-totals")
    # event-totals' own source tag, over events, as spliced under event-totals
    spliced_tag = f"{totals}:@hashing_tag_2"
    assert spliced_tag in _raw(runner, path, "-u")[0].by_id

    # boundaries lists the spliced boundaries under their prefixed ids
    listing = _lineage(runner, path, "composed", "-u", "--level", "boundaries")
    assert f"{spliced_tag}\ttag:catalog-source" in listing.stdout
    # --node resolves a prefixed id and prints what feeds it
    feeding = _lineage(runner, path, "composed", "-u", "--node", spliced_tag)
    assert "Read[" in feeding.stdout
    assert _lineage(runner, path, "composed", "--node", "catalog-source").stdout
    # --expand lists a spliced node's columns
    expanded = _lineage(runner, path, "composed", "-u", "--expand", spliced_tag)
    assert "event_total" not in _lineage(runner, path, "composed", "-u").stdout
    assert "amount" in expanded.stdout
    # mermaid draws the spliced nodes, ids made safe
    mermaid = _lineage(runner, path, "composed", "-u", "-f", "mermaid")
    assert _mermaid_id(spliced_tag) in mermaid.stdout
    assert ":" not in _mermaid_id(spliced_tag)
    # and the depth-2 join reaches events
    joined = _raw(runner, path, "-u")[0]
    assert any(i.startswith(f"{totals}:{events}:") for i in joined.by_id)


def test_upstreams_names_an_upstream_with_no_lineage(
    runner, composed_catalog, tmp_path
):
    path = tmp_path / "catalog"
    shutil.copytree(composed_catalog.catalog.repo_path, path, symlinks=True)
    accounts = composed_catalog.entry_name("accounts")
    sidecar = path / "metadata" / f"{accounts}.zip.metadata.yaml"
    data = yaml12.parse_yaml(sidecar.read_text())
    data["expr_metadata"]["lineage"] = None
    sidecar.write_text(yaml12.format_yaml(data))

    result = _lineage(runner, path, "composed", "-u")

    assert result.stderr == (
        f"# upstreams: accounts ({accounts}): has no lineage, not expanded\n"
    )


def test_upstreams_names_an_unreadable_upstream_and_prints_the_rest(
    runner, composed_catalog, tmp_path
):
    path = tmp_path / "catalog"
    shutil.copytree(composed_catalog.catalog.repo_path, path, symlinks=True)
    accounts = composed_catalog.entry_name("accounts")
    sidecar = path / "metadata" / f"{accounts}.zip.metadata.yaml"
    sidecar.write_text("expr_metadata: {lineage: {nodes: []}}\n")  # no root

    result = _lineage(runner, path, "composed", "-u")

    assert result.stderr.startswith(
        f"# upstreams: accounts ({accounts}): its sidecar could not be read ("
    )
    assert result.stderr.endswith("), not expanded\n")
    assert result.stdout.count("Read[") == 2


@pytest.fixture
def version_3_catalog(tmp_path, monkeypatch) -> Catalog:
    """`old` is a version 3 entry over `base`, written uncut as xorq 0.5.2 wrote
    it, though by today's writer, so its leaves are today's (a bundled table
    is a ``Read``); `top` (the current version) reads `old`."""
    catalog = Catalog.from_kwargs(path=str(tmp_path / "catalog"), init=True)
    catalog.add(xo.memtable({"k": [1, 2]}, name="base_data"), aliases=("base",))
    with monkeypatch.context() as patched:
        patched.setattr(lineage_utils, "LINEAGE_VERSION", 3)
        patched.setattr(
            lineage_utils, "catalog_source_remote_tables", lambda expr: frozenset()
        )
        base = catalog.load("base")
        catalog.add(base.filter(base.k > 1), aliases=("old",))
    old = catalog.load("old")
    catalog.add(old.filter(old.k > 0), aliases=("top",))
    return catalog


def test_upstreams_splices_a_version_3_upstream_as_written(runner, version_3_catalog):
    catalog = version_3_catalog
    old = catalog.get_catalog_entry("old", maybe_alias=True)
    base = catalog.get_catalog_entry("base", maybe_alias=True)
    assert old.metadata.lineage.version == 3

    result = _lineage(runner, catalog.repo_path, "top", "-u", "--level", "raw")
    dag = LineageDAG.from_dict(json.loads(result.stdout))

    # old's own stored graph, base inline in it, under old's prefix
    assert {f"{old.name}:{i}" for i in old.metadata.lineage.by_id} <= set(dag.by_id)
    # and not descended into: base is not spliced a second time under it
    assert not any(i.startswith(f"{old.name}:{base.name}:") for i in dag.by_id)
    assert result.stderr == ""
    compact = _lineage(runner, catalog.repo_path, "top", "-u")
    assert compact.stdout.count("Read[") == 1


@pytest.fixture
def version_4_catalog(tmp_path, monkeypatch) -> Catalog:
    """`old` is a version 4 entry over `base`, as xorq wrote it before
    version 5; `top` (version 5) reads `old`."""
    catalog = Catalog.from_kwargs(path=str(tmp_path / "catalog"), init=True)
    catalog.add(xo.memtable({"k": [1, 2]}, name="base_data"), aliases=("base",))
    with monkeypatch.context() as patched:
        patched.setattr(lineage_utils, "LINEAGE_VERSION", 4)
        base = catalog.load("base")
        catalog.add(base.filter(base.k > 1), aliases=("old",))
    old = catalog.load("old")
    catalog.add(old.filter(old.k > 0), aliases=("top",))
    return catalog


def test_upstreams_joins_a_version_4_upstream_like_a_version_5_one(
    runner, version_4_catalog
):
    # version 5 changes leaves and hashes, not the cut at catalog sources:
    # a version 4 upstream is joined, and its own upstream joined in turn
    catalog = version_4_catalog
    old = catalog.get_catalog_entry("old", maybe_alias=True)
    base = catalog.get_catalog_entry("base", maybe_alias=True)
    top = catalog.get_catalog_entry("top", maybe_alias=True)
    assert old.metadata.lineage.version == 4
    assert top.metadata.lineage.version == 5

    result = _lineage(runner, catalog.repo_path, "top", "-u", "--level", "raw")
    dag = LineageDAG.from_dict(json.loads(result.stdout))

    assert result.stderr == ""
    assert any(i.startswith(f"{old.name}:{base.name}:") for i in dag.by_id)
    assert _lineage(runner, catalog.repo_path, "old").stdout.count("Read[") == 0
    assert _lineage(runner, catalog.repo_path, "old", "-u").stderr == ""


def test_upstreams_on_a_version_3_entry_prints_it_as_today(runner, version_3_catalog):
    path = version_3_catalog.repo_path

    plain = _lineage(runner, path, "old")
    joined = _lineage(runner, path, "old", "-u")

    assert "Read[" in plain.stdout  # its upstream, inline as written
    assert joined.stdout == plain.stdout
    assert joined.stderr == (
        "# upstreams: lineage version 3 holds its upstreams inline; nothing to join\n"
    )
