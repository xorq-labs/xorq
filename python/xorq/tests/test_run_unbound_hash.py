"""`xorq run-unbound --to-unbind-hash` accepts the hashes serve-unbound accepts.

serve-unbound matches the SnapshotStrategy hash; run-unbound matches it first
and falls back to the tokenized hash it used to match only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.ipc
import pyarrow.parquet as pq
import pytest
import yaml12

import xorq.api as xo
from xorq.caching.strategy import SnapshotStrategy
from xorq.common.utils.node_utils import compute_expr_hash
from xorq.common.utils.process_utils import subprocess_run
from xorq.expr.relations import Read
from xorq.ibis_yaml.compiler import build_expr, load_expr


DATA = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})


@pytest.fixture
def filter_build(tmp_path: Path) -> Path:
    parquet_path = tmp_path / "data.parquet"
    DATA.to_parquet(parquet_path)
    t = xo.deferred_read_parquet(parquet_path, con=xo.connect(), table_name="t")
    return build_expr(t.filter(t.a > 1), builds_dir=tmp_path / "builds")


def loaded_read(build: Path) -> Read:
    (read,) = load_expr(build).op().find(Read)
    return read


def expr_yaml_read_hash(build: Path) -> tuple[str, str]:
    """Return (key, hash) of the build's one Read, under whichever key it has."""
    nodes = yaml12.parse_yaml((build / "expr.yaml").read_text())["definitions"]["nodes"]
    (node,) = (node for node in nodes.values() if node["op"] == "Read")
    (key,) = {"snapshot_hash", "node_hash"} & set(node)
    return key, node[key]


def run_unbound(build: Path, to_unbind_hash: str, output_path: Path) -> pd.DataFrame:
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
            to_unbind_hash,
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


def assert_filtered(df: pd.DataFrame) -> None:
    assert sorted(df["a"]) == [2, 3]


def test_run_unbound_accepts_snapshot_strategy_hash(
    filter_build: Path, tmp_path: Path
) -> None:
    serve_hash = compute_expr_hash(loaded_read(filter_build), SnapshotStrategy())
    assert_filtered(run_unbound(filter_build, serve_hash, tmp_path / "out.parquet"))


def test_run_unbound_still_accepts_tokenized_hash(
    filter_build: Path, tmp_path: Path
) -> None:
    tokenized = compute_expr_hash(loaded_read(filter_build))
    assert_filtered(run_unbound(filter_build, tokenized, tmp_path / "out.parquet"))


def test_run_unbound_accepts_expr_yaml_hash(
    filter_build: Path, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    (key, yaml_hash) = expr_yaml_read_hash(filter_build)
    if key == "snapshot_hash":
        # expr.yaml's snapshot_hash for a Read whose parquet the build relocated
        # is not the SnapshotStrategy hash of the loaded Read: serve-unbound
        # cannot find it either. The node_hash key that replaces it can be.
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="snapshot_hash of a relocated Read resolves under no strategy",
            )
        )
    assert_filtered(run_unbound(filter_build, yaml_hash, tmp_path / "out.parquet"))
