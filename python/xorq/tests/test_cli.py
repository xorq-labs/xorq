from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess as _subprocess
import sys
import uuid
import zipfile
from itertools import chain
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pandas as pd
import pyarrow as pa
import pyarrow.ipc
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

import xorq
import xorq.api as xo
import xorq.expr.relations as rel
import xorq.vendor.ibis.expr.operations as ops
from xorq.caching import ParquetSnapshotCache
from xorq.caching.strategy import SnapshotStrategy
from xorq.catalog.cli import cli as catalog_cli
from xorq.cli import (
    arbitrate_output_format,
    build_command,
    cli,
    maybe_unzip,
    run_cached_command,
    run_command,
)
from xorq.cli_constants import OutputFormats
from xorq.cli_options import (
    cache_dir_option,
    cache_strategy_options,
    limit_option,
    output_options,
    params_option,
    serve_options,
    unbind_options,
)
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.common.utils.graph_utils import walk_nodes
from xorq.common.utils.io_utils import Peeker
from xorq.common.utils.logging_utils import Run, Runs
from xorq.common.utils.node_utils import (
    compute_expr_hash,
    find_node,
    replace_typs,
)
from xorq.common.utils.process_utils import (
    remove_ansi_escape,
    subprocess_run,
)
from xorq.flight.client import (
    FlightClient,
)
from xorq.ibis_yaml.compiler import (
    build_expr,
    load_expr,
)
from xorq.ibis_yaml.enums import DumpFiles
from xorq.init_templates import InitTemplates
from xorq.tests.util import OFFLINE_TEMPLATES, examples_remote_marks


build_run_examples_expr_names = (
    ("local_cache.py", "expr"),
    ("multi_engine.py", "expr"),
    ("remote_caching.py", "expr"),
    ("iris_example.py", "expr"),
    ("simple_example.py", "expr"),
    ("deferred_read_csv.py", "pg_expr_replace"),
    ("train_test_splits.py", "train_table"),
    ("train_test_splits.py", "split_column"),
    ("postgres_caching.py", "expr"),
    ("xgboost_udaf.py", "expr"),
    ("expr_scalar_udf.py", "expr"),
    ("bank_marketing.py", "encoded_test"),
    ("flight_udtf_llm_example.py", "expr"),
    ("pyiceberg_backend_simple.py", "expr"),
    ("python_udwf.py", "expr"),
)


def test_version():
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert xorq.__version__ in result.output


def test_build_command_function(tmp_path, fixture_dir):
    builds_dir = tmp_path / "builds"
    script_path = fixture_dir / "pipeline.py"

    build_command(script_path, "expr", str(builds_dir))
    assert builds_dir.exists()


def test_build_command_relocate_reads(tmp_path: Path) -> None:
    """--relocate-reads flag should plumb through build_command and bundle local files."""
    parquet_path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3]}), parquet_path)

    script = tmp_path / "script.py"
    script.write_text(
        "from xorq.common.utils.defer_utils import deferred_read_parquet\n"
        f"expr = deferred_read_parquet('{parquet_path}')\n"
    )
    builds_dir = tmp_path / "builds"
    build_command(str(script), "expr", str(builds_dir), relocate_reads=True)

    build_dirs = list(builds_dir.iterdir())
    assert len(build_dirs) == 1
    reads_dir = build_dirs[0] / "reads"
    assert reads_dir.exists(), "reads/ directory should be created by relocate_reads"
    assert list(reads_dir.glob("*.parquet"))


def test_build_command(tmp_path, fixture_dir):
    builds_dir = tmp_path / "builds"
    script_path = fixture_dir / "pipeline.py"

    test_args = [
        "xorq",
        "build",
        str(script_path),
        "--expr-name",
        "expr",
        "--builds-dir",
        str(builds_dir),
    ]
    (returncode, _, stderr) = subprocess_run(test_args)

    assert "Building expr" in stderr.decode("ascii")
    assert returncode == 0, stderr
    assert builds_dir.exists()


def test_build_command_emit_build_path_to(tmp_path, fixture_dir):
    builds_dir = tmp_path / "builds"
    emit_path = tmp_path / "build_path.txt"
    script_path = fixture_dir / "pipeline.py"

    test_args = [
        "xorq",
        "build",
        str(script_path),
        "--expr-name",
        "expr",
        "--builds-dir",
        str(builds_dir),
        "--emit-build-path-to",
        str(emit_path),
    ]
    env = {**os.environ, "OTEL_EXPORTER_CONSOLE_FALLBACK": ""}
    (returncode, stdout, stderr) = subprocess_run(test_args, env=env)
    assert returncode == 0, stderr
    assert emit_path.exists()
    emitted = emit_path.read_text().strip()
    assert emitted, "emit file is empty"
    # stdout still ends with the path for back-compat with shell consumers.
    stdout_last = stdout.decode("ascii").strip().splitlines()[-1]
    assert emitted == stdout_last
    assert Path(emitted).is_dir()


def test_build_command_emit_survives_stdout_pollution(tmp_path, fixture_dir):
    """OTel console fallback flushes span JSON to stdout at process exit;
    the build_path file must still hold the correct path."""
    builds_dir = tmp_path / "builds"
    emit_path = tmp_path / "build_path.txt"
    script_path = fixture_dir / "pipeline.py"

    test_args = [
        "xorq",
        "build",
        str(script_path),
        "--expr-name",
        "expr",
        "--builds-dir",
        str(builds_dir),
        "--emit-build-path-to",
        str(emit_path),
    ]
    env = {
        **os.environ,
        "OTEL_EXPORTER_CONSOLE_FALLBACK": "1",
        # Force the console fallback even if the caller's environment
        # points OTel at a real collector.
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "",
    }
    (returncode, stdout, stderr) = subprocess_run(test_args, env=env)
    assert returncode == 0, stderr
    assert emit_path.exists()
    emitted = emit_path.read_text().strip()
    assert Path(emitted).is_dir()
    stdout_text = stdout.decode("ascii", errors="replace")
    stdout_has_otel = '"name":' in stdout_text
    if not stdout_has_otel:
        pytest.skip("OTel console fallback did not produce stdout output")


@pytest.mark.slow(level=1)
def test_build_command_with_udtf(tmp_path, fixture_dir):
    builds_dir = tmp_path / "builds"
    script_path = fixture_dir / "udxf_expr.py"

    test_args = [
        "xorq",
        "build",
        str(script_path),
        "-e",
        "expr",
        "--builds-dir",
        str(builds_dir),
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert "Building expr" in stderr.decode("ascii")
    assert returncode == 0, stderr
    assert builds_dir.exists()


@pytest.mark.slow(level=1)
def test_build_command_on_notebook(monkeypatch, tmp_path, fixture_dir, capsys):
    builds_dir = tmp_path / "builds"
    script_path = fixture_dir / "pipeline.ipynb"

    test_args = [
        "xorq",
        "build",
        str(script_path),
        "-e",
        "expr",
        "--builds-dir",
        str(builds_dir),
    ]
    (returncode, _, stderr) = subprocess_run(test_args)

    assert "Building expr" in stderr.decode("ascii")
    assert returncode == 0, stderr
    assert builds_dir.exists()


@pytest.mark.slow(level=1)
def test_build_command_with_cache_dir(tmp_path, fixture_dir):
    builds_dir = tmp_path / "builds"
    cache_dir = tmp_path / "cache"
    script_path = fixture_dir / "pipeline.py"

    test_args = [
        "xorq",
        "build",
        str(script_path),
        "--expr-name",
        "expr",
        "--builds-dir",
        str(builds_dir),
        "--cache-dir",
        str(cache_dir),
    ]
    (returncode, _, stderr) = subprocess_run(test_args)

    assert "Building expr" in stderr.decode("ascii")
    assert returncode == 0, stderr
    assert builds_dir.exists()


def test_run_command_raises_on_unbound_expr(tmp_path):
    t = xo.table(schema={"a": "int64"})
    expr = t.filter(t.a > 0)
    build_dir = build_expr(expr, builds_dir=tmp_path)
    with pytest.raises(ValueError, match="Cannot run unbound expression"):
        run_command(build_dir)


def _build_joinable_sources(tmp_path: Path) -> tuple[Path, Path]:
    left = xo.memtable({"id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]}, name="left_t")
    right = xo.memtable({"id": [1, 2, 4], "name": ["a", "b", "d"]}, name="right_t")
    left_path = build_expr(left, builds_dir=tmp_path / "builds")
    right_path = build_expr(right, builds_dir=tmp_path / "builds")
    return left_path, right_path


def test_join_command_default(tmp_path: Path) -> None:
    left_path, right_path = _build_joinable_sources(tmp_path)
    test_args = [
        "xorq",
        "join",
        str(left_path),
        str(right_path),
        "--on",
        "id",
        "--builds-dir",
        str(tmp_path / "joined-builds"),
    ]
    (returncode, stdout, stderr) = subprocess_run(test_args)
    assert returncode == 0, stderr

    result_path = stdout.decode("ascii").strip().splitlines()[-1]
    assert Path(result_path).is_dir()
    loaded = load_expr(result_path)
    assert set(loaded.columns) == {"id", "amount", "name"}


def test_join_command_left_on_right_on(tmp_path: Path) -> None:
    left_path, right_path = _build_joinable_sources(tmp_path)
    test_args = [
        "xorq",
        "join",
        str(left_path),
        str(right_path),
        "--left-on",
        "id",
        "--right-on",
        "id",
        "--how",
        "left",
        "--builds-dir",
        str(tmp_path / "joined-builds"),
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode == 0, stderr


def test_join_command_missing_predicate_fails(tmp_path: Path) -> None:
    left_path, right_path = _build_joinable_sources(tmp_path)
    test_args = ["xorq", "join", str(left_path), str(right_path)]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"must specify --on" in stderr


def test_join_command_empty_on_fails_instead_of_cross_joining(tmp_path: Path) -> None:
    """An empty --on (e.g. from an unset shell variable) must not silently
    fall through to a predicate-less (cartesian-product) join."""
    left_path, right_path = _build_joinable_sources(tmp_path)
    test_args = ["xorq", "join", str(left_path), str(right_path), "--on", ""]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"at least one non-empty column" in stderr


def test_join_command_cross_with_on_fails(tmp_path: Path) -> None:
    """--how=cross takes no predicates; combining it with --on must be
    rejected up front rather than building an artifact that always fails
    at `xorq run` time."""
    left_path, right_path = _build_joinable_sources(tmp_path)
    test_args = [
        "xorq",
        "join",
        str(left_path),
        str(right_path),
        "--how",
        "cross",
        "--on",
        "id",
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"takes no predicates" in stderr


def test_join_command_typo_column_fails_cleanly(tmp_path: Path) -> None:
    left_path, right_path = _build_joinable_sources(tmp_path)
    test_args = ["xorq", "join", str(left_path), str(right_path), "--on", "nope"]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"Traceback (most recent call last)" not in stderr
    assert b"nope" in stderr


def test_join_command_bad_rname_template_fails_cleanly(tmp_path: Path) -> None:
    # Needs an overlapping non-join column for --rname's template to ever be
    # applied -- _build_joinable_sources's only shared column is the join key.
    left = xo.memtable({"id": [1, 2, 3], "val": [10, 20, 30]}, name="left_t")
    right = xo.memtable({"id": [1, 2, 4], "val": [1, 2, 3]}, name="right_t")
    left_path = build_expr(left, builds_dir=tmp_path / "builds")
    right_path = build_expr(right, builds_dir=tmp_path / "builds")

    test_args = [
        "xorq",
        "join",
        str(left_path),
        str(right_path),
        "--on",
        "id",
        "--rname",
        "{bogus}",
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"Traceback (most recent call last)" not in stderr
    assert b"unknown placeholder" in stderr


def test_join_command_rname_collision_fails_cleanly(tmp_path: Path) -> None:
    """--rname "{name}" collides overlapping right columns back onto the
    left's names; the join is well-formed enough to build a schema (so the
    collision doesn't surface at predicate-validation time) but must not
    silently drop the colliding column through the build/YAML round-trip."""
    left = xo.memtable({"id": [1, 2, 3], "val": [10, 20, 30]}, name="left_t")
    right = xo.memtable({"id": [1, 2, 4], "val": [1, 2, 3]}, name="right_t")
    left_path = build_expr(left, builds_dir=tmp_path / "builds")
    right_path = build_expr(right, builds_dir=tmp_path / "builds")

    test_args = [
        "xorq",
        "join",
        str(left_path),
        str(right_path),
        "--on",
        "id",
        "--rname",
        "{name}",
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"Traceback (most recent call last)" not in stderr
    assert b"Name collisions" in stderr


def test_join_command_nonexistent_path_fails_cleanly(tmp_path: Path) -> None:
    _, right_path = _build_joinable_sources(tmp_path)
    test_args = [
        "xorq",
        "join",
        str(tmp_path / "does-not-exist"),
        str(right_path),
        "--on",
        "id",
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"Traceback (most recent call last)" not in stderr
    assert b"cannot read build metadata" in stderr


def test_join_command_nonexistent_path_fails_cleanly_with_ignore_flag(
    tmp_path: Path,
) -> None:
    """`--ignore-library-version-mismatch` skips the metadata read that
    normally turns a missing path into a clean error -- `combine_errors`
    must still catch the `OSError` that `load_expr` then raises (the
    Rust-backed YAML reader raises a bare `OSError`, not
    `FileNotFoundError`, for a missing file)."""
    _, right_path = _build_joinable_sources(tmp_path)
    test_args = [
        "xorq",
        "join",
        str(tmp_path / "does-not-exist"),
        str(right_path),
        "--on",
        "id",
        "--ignore-library-version-mismatch",
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"Traceback (most recent call last)" not in stderr
    assert b"cannot load build" in stderr


def test_union_command_default(tmp_path: Path) -> None:
    left = xo.memtable({"id": [1, 2], "amount": [10.0, 20.0]}, name="jan")
    right = xo.memtable({"id": [3, 4], "amount": [30.0, 40.0]}, name="feb")
    left_path = build_expr(left, builds_dir=tmp_path / "builds")
    right_path = build_expr(right, builds_dir=tmp_path / "builds")

    test_args = [
        "xorq",
        "union",
        str(left_path),
        str(right_path),
        "--builds-dir",
        str(tmp_path / "union-builds"),
    ]
    (returncode, stdout, stderr) = subprocess_run(test_args)
    assert returncode == 0, stderr

    result_path = stdout.decode("ascii").strip().splitlines()[-1]
    loaded = load_expr(result_path)
    assert loaded.count().execute() == 4


def test_union_command_requires_two_paths(tmp_path: Path) -> None:
    left_path, _ = _build_joinable_sources(tmp_path)
    test_args = ["xorq", "union", str(left_path)]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0


def test_union_command_schema_mismatch(tmp_path: Path) -> None:
    """left/right sources have different schemas -- union must fail cleanly.

    A nonzero exit code alone would also pass on an uncaught traceback, so
    assert on the clean-failure shape too: no traceback, and the expected
    RelationError message surfaced via click.ClickException.
    """
    left_path, right_path = _build_joinable_sources(tmp_path)
    test_args = ["xorq", "union", str(left_path), str(right_path)]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"Traceback (most recent call last)" not in stderr
    assert b"schemas must be equal" in stderr.lower()


def test_join_command_version_mismatch(tmp_path: Path) -> None:
    left_path, right_path = _build_joinable_sources(tmp_path)
    metadata_path = right_path / DumpFiles.build_metadata
    metadata = json.loads(metadata_path.read_text())
    metadata["current_library_version"] = "0.0.0-test-mismatch"
    metadata_path.write_text(json.dumps(metadata))

    test_args = ["xorq", "join", str(left_path), str(right_path), "--on", "id"]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"different xorq library versions" in stderr


def test_join_command_ignore_library_version_mismatch(tmp_path: Path) -> None:
    left_path, right_path = _build_joinable_sources(tmp_path)
    metadata_path = right_path / DumpFiles.build_metadata
    metadata = json.loads(metadata_path.read_text())
    metadata["current_library_version"] = "0.0.0-test-mismatch"
    metadata_path.write_text(json.dumps(metadata))

    test_args = [
        "xorq",
        "join",
        str(left_path),
        str(right_path),
        "--on",
        "id",
        "--ignore-library-version-mismatch",
        "--builds-dir",
        str(tmp_path / "joined-builds"),
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode == 0, stderr


def _build_unionable_sources(tmp_path: Path) -> tuple[Path, Path]:
    left = xo.memtable({"id": [1, 2], "amount": [10.0, 20.0]}, name="jan")
    right = xo.memtable({"id": [3, 4], "amount": [30.0, 40.0]}, name="feb")
    left_path = build_expr(left, builds_dir=tmp_path / "builds")
    right_path = build_expr(right, builds_dir=tmp_path / "builds")
    return left_path, right_path


def test_union_command_version_mismatch(tmp_path: Path) -> None:
    left_path, right_path = _build_unionable_sources(tmp_path)
    metadata_path = right_path / DumpFiles.build_metadata
    metadata = json.loads(metadata_path.read_text())
    metadata["current_library_version"] = "0.0.0-test-mismatch"
    metadata_path.write_text(json.dumps(metadata))

    test_args = ["xorq", "union", str(left_path), str(right_path)]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"different xorq library versions" in stderr


def test_union_command_ignore_library_version_mismatch(tmp_path: Path) -> None:
    left_path, right_path = _build_unionable_sources(tmp_path)
    metadata_path = right_path / DumpFiles.build_metadata
    metadata = json.loads(metadata_path.read_text())
    metadata["current_library_version"] = "0.0.0-test-mismatch"
    metadata_path.write_text(json.dumps(metadata))

    test_args = [
        "xorq",
        "union",
        str(left_path),
        str(right_path),
        "--ignore-library-version-mismatch",
        "--builds-dir",
        str(tmp_path / "unioned-builds"),
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode == 0, stderr


def _build_file_backed_joinable_sources(tmp_path: Path) -> tuple[Path, Path]:
    """Two builds reading the *same* parquet file via *separate* connections.

    Each `xo.duckdb.connect()` call constructs a fresh connection object even
    with identical params, so loading these two builds independently (as
    `join`/`union` always do) produces two distinct backend connections for
    what is physically the same data source -- exactly the case
    `--rebind-backends` (on by default) is meant to fix.
    """
    pq_path = tmp_path / "shared.parquet"
    pd.DataFrame({"id": [1, 2, 3], "a": ["x", "y", "z"]}).to_parquet(pq_path)
    left = deferred_read_parquet(pq_path, xo.duckdb.connect(), table_name="t")
    right = deferred_read_parquet(pq_path, xo.duckdb.connect(), table_name="t").rename(
        b="a"
    )
    left_path = build_expr(left, builds_dir=tmp_path / "builds")
    right_path = build_expr(right, builds_dir=tmp_path / "builds")
    return left_path, right_path


def test_join_command_rebinds_same_profile_file_backed_sources_by_default(
    tmp_path: Path,
) -> None:
    """Two independently-built/loaded reads of the same file, same backend
    class, same connection params -- previously always failed with an
    unhandled `XorqError` regardless; now succeeds by default."""
    left_path, right_path = _build_file_backed_joinable_sources(tmp_path)
    test_args = [
        "xorq",
        "join",
        str(left_path),
        str(right_path),
        "--on",
        "id",
        "--builds-dir",
        str(tmp_path / "joined-builds"),
    ]
    (returncode, stdout, stderr) = subprocess_run(test_args)
    assert returncode == 0, stderr

    result_path = stdout.decode("ascii").strip().splitlines()[-1]
    run_args = ["xorq", "run", result_path, "-o", "-", "-f", "csv"]
    (run_returncode, run_stdout, run_stderr) = subprocess_run(run_args)
    assert run_returncode == 0, run_stderr
    output = run_stdout.decode("ascii")
    assert "id" in output and "a" in output and "b" in output


def test_join_command_no_rebind_backends_fails_cleanly(tmp_path: Path) -> None:
    left_path, right_path = _build_file_backed_joinable_sources(tmp_path)
    test_args = [
        "xorq",
        "join",
        str(left_path),
        str(right_path),
        "--on",
        "id",
        "--no-rebind-backends",
        "--builds-dir",
        str(tmp_path / "joined-builds"),
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert b"Traceback (most recent call last)" not in stderr
    assert b"different backend" in stderr


def invoke_cli(*args):
    """Run ``xorq`` in-process; the subprocess boundary is under test only in
    ``test_run_command_stdout``."""
    result = CliRunner().invoke(cli, [str(arg) for arg in args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


def build_pipeline(fixture_dir, builds_dir):
    output = invoke_cli(
        "build",
        fixture_dir / "pipeline.py",
        "--expr-name",
        "expr",
        "--builds-dir",
        builds_dir,
    )
    match = re.search(f"{builds_dir}/[0-9a-f]+", output)
    assert match, f"no expression hash in build output: {output}"
    return match.group()


@pytest.mark.slow(level=1)
def test_run_command_default(tmp_path, fixture_dir):
    expression_path = build_pipeline(fixture_dir, tmp_path / "build")
    invoke_cli("run", expression_path)
    # test with problematic name (see https://github.com/xorq-labs/xorq/issues/1116)
    invoke_cli(
        "run",
        shutil.move(
            expression_path, Path(expression_path).parent.joinpath("becb4e71406b.bak")
        ),
    )


@pytest.mark.slow(level=1)
@pytest.mark.parametrize("output_format", OutputFormats)
def test_run_command(tmp_path, fixture_dir, output_format):
    output_path = tmp_path / f"test.{output_format}"
    invoke_cli(
        "run",
        build_pipeline(fixture_dir, tmp_path / "build"),
        "--output-path",
        output_path,
        "--format",
        output_format,
    )
    assert output_path.stat().st_size > 0


@pytest.mark.slow(level=1)
@pytest.mark.parametrize("output_format", ["csv", "json", "parquet"])
def test_run_cached_command(tmp_path, fixture_dir, output_format):
    output_path = tmp_path / f"test.{output_format}"
    invoke_cli(
        "run-cached",
        build_pipeline(fixture_dir, tmp_path / "build"),
        "--output-path",
        output_path,
        "--format",
        output_format,
    )
    assert output_path.stat().st_size > 0


@pytest.mark.slow(level=1)
def test_run_cached_command_default(tmp_path, fixture_dir):
    invoke_cli("run-cached", build_pipeline(fixture_dir, tmp_path / "build"))


@pytest.mark.slow(level=1)
@pytest.mark.parametrize(
    "cache_type,ttl",
    [
        ("modification-time", None),
        ("snapshot", None),
        ("snapshot", "3600"),
    ],
)
def test_run_cached_command_cache_types(tmp_path, fixture_dir, cache_type, ttl):
    output_path = tmp_path / "test.parquet"
    invoke_cli(
        "run-cached",
        build_pipeline(fixture_dir, tmp_path / "build"),
        "--cache-dir",
        tmp_path / "cache",
        "--cache-type",
        cache_type,
        "--output-path",
        output_path,
        *(("--ttl", ttl) if ttl is not None else ()),
    )
    assert output_path.stat().st_size > 0


@pytest.mark.slow(level=1)
@pytest.mark.xdist_group(name="serve")
@pytest.mark.parametrize(
    "host,port,cache_dir", [(None, None, None), ("localhost", None, "cache")]
)
def test_serve_command(tmp_path, fixture_dir, cache_dir, host, port, monkeypatch):
    # serve writes xorq_serve.db into its cwd
    monkeypatch.chdir(tmp_path)
    target_dir = tmp_path / "build"
    script_path = fixture_dir / "udxf_pipeline.py"

    build_args = [
        "xorq",
        "build",
        str(script_path),
        "--expr-name",
        "expr",
        "--builds-dir",
        str(target_dir),
    ]
    (return_code, stdout, stderr) = subprocess_run(build_args)
    assert return_code == 0, stderr

    if match := re.search(f"{target_dir}/([0-9a-f]+)", stdout.decode("ascii")):
        expression_path = match.group()

        optional_args = tuple(
            chain.from_iterable(
                (arg, value)
                for arg, value in (
                    ("--cache-dir", str(tmp_path / cache_dir) if cache_dir else None),
                    ("--host", host),
                    ("--port", port),
                )
                if value
            )
        )

        serve_args = ("xorq", "serve-flight-udxf", str(expression_path), *optional_args)

        with serve_process(serve_args) as (proc, peeker):
            port = peek_port(proc, peeker)

            flight_con = xo.flight.connect(host=host, port=int(port))
            assert (
                proc.poll() is None
                and "diamonds_exchange_command" in flight_con.list_exchanges()
            )

    else:
        raise AssertionError("No expression hash")


@pytest.mark.slow(level=1)
@pytest.mark.parametrize("output_format", ["csv", "json", "parquet"])
def test_run_command_stdout(tmp_path, fixture_dir, output_format):
    target_dir = tmp_path / "build"
    script_path = fixture_dir / "pipeline.py"
    build_args = [
        "xorq",
        "build",
        str(script_path),
        "--expr-name",
        "expr",
        "--builds-dir",
        str(target_dir),
    ]
    (returncode, stdout, stderr) = subprocess_run(build_args)
    assert returncode == 0, stderr

    if match := re.search(f"{target_dir}/([0-9a-f]+)", stdout.decode("ascii")):
        expression_path = match.group()
        test_args = [
            "xorq",
            "run",
            expression_path,
            "--output-path",
            "-",
            "--format",
            output_format,
        ]
        (returncode, stdout, stderr) = subprocess_run(test_args)
        assert returncode == 0, stderr
        assert stdout
    else:
        raise AssertionError("No expression hash")


def test_run_command_logging(tmp_path):
    """Test that run_command emits expected structured log events with metrics."""
    expr = xo.memtable({"a": [1, 2, 3], "b": [4, 5, 6]}, name="test_table")
    expr_path = build_expr(
        expr, builds_dir=tmp_path / "builds", cache_dir=tmp_path / "cache"
    )
    output_path = tmp_path / "out.parquet"
    runs_dir = tmp_path / "runs"

    with patch(
        "xorq.common.utils.logging_utils.get_xorq_runs_dir", return_value=runs_dir
    ):
        run_command(str(expr_path), str(output_path), "parquet")

    expr_hash = expr_path.name
    run: Run = Runs(expr_dir=runs_dir / expr_hash).runs[0]
    events = run.read_events()
    by_name = {e["event"]: e for e in events}

    # run.start captures all input params
    assert "run.start" in by_name
    start = by_name["run.start"]
    assert start["expr_path"] == str(expr_path)
    assert start["output_path"] == str(output_path)
    assert "output_format" in start
    assert "limit" in start

    # run.expr_loaded has elapsed timing
    assert "run.expr_loaded" in by_name
    assert by_name["run.expr_loaded"]["elapsed_s"] >= 0

    # run.done carries timing + output_format
    assert "run.done" in by_name
    done = by_name["run.done"]
    assert "elapsed_s" in done
    assert "output_format" in done

    # run.output_written carries file metrics for parquet output
    assert "run.output_written" in by_name
    written = by_name["run.output_written"]
    assert "bytes" in written
    assert written["bytes"] > 0
    assert "rows" in written
    assert written["rows"] == 3
    # rows uses pq.read_metadata (parquet footer) — verify it matches the actual file
    assert pq.read_metadata(output_path).num_rows == written["rows"]


def test_run_command_error_logging(tmp_path):
    """Test that run_command records error status in meta and re-raises exceptions."""
    runs_dir = tmp_path / "runs"
    nonexistent_path = tmp_path / "does_not_exist"
    expr_hash = nonexistent_path.name

    with patch(
        "xorq.common.utils.logging_utils.get_xorq_runs_dir", return_value=runs_dir
    ):
        with pytest.raises(Exception):  # noqa: B017
            run_command(str(nonexistent_path), str(tmp_path / "out.parquet"))

    run: Run = Runs(expr_dir=runs_dir / expr_hash).runs[0]
    meta = run.read_meta()
    assert meta["status"] == "error"
    assert "error" in meta


def _run_cached_meta(expr_path, runs_dir, **kwargs):
    """Run `run_cached_command` and return the meta.json and events it wrote."""
    with patch(
        "xorq.common.utils.logging_utils.get_xorq_runs_dir", return_value=runs_dir
    ):
        run_cached_command(str(expr_path), **kwargs)
    run: Run = Runs(expr_dir=runs_dir / Path(expr_path).name).runs[0]
    return run.read_meta(), run.read_events()


def test_run_cached_records_the_cache_key_cold_then_warm(tmp_path):
    expr = xo.memtable({"a": [1, 2, 3], "b": [4, 5, 6]}, name="test_table")
    expr_path = build_expr(
        expr, builds_dir=tmp_path / "builds", cache_dir=tmp_path / "cache"
    )
    cache_dir = tmp_path / "run-cache"
    kwargs = {"cache_dir": cache_dir, "cache_type": "snapshot"}

    cold, _ = _run_cached_meta(expr_path, tmp_path / "runs", **kwargs)
    (written,) = (cache_dir / "parquet").glob("*.parquet")
    assert cold["cache_hit"] is False
    assert cold["cache_key"] == written.stem
    assert Path(cold["cache_path"]) == written

    warm, _ = _run_cached_meta(expr_path, tmp_path / "runs", **kwargs)
    assert warm["cache_hit"] is True
    assert (warm["cache_key"], warm["cache_path"]) == (
        cold["cache_key"],
        cold["cache_path"],
    )
    # the warm run wrote nothing new
    assert tuple((cache_dir / "parquet").glob("*.parquet")) == (written,)


def test_run_cached_records_the_wrapper_key_not_an_inner_cache_nodes(tmp_path):
    cache_dir = tmp_path / "run-cache"
    inner = (
        xo.memtable({"a": [1, 2, 3, 4], "g": ["x", "x", "y", "y"]}, name="t")
        .filter(xo._.a > 1)
        .cache(ParquetSnapshotCache.from_kwargs(base_path=cache_dir))
    )
    expr = inner.group_by("g").agg(s=xo._.a.sum())
    expr_path = build_expr(
        expr, builds_dir=tmp_path / "builds", cache_dir=tmp_path / "cache"
    )

    meta, events = _run_cached_meta(
        expr_path, tmp_path / "runs", cache_dir=cache_dir, cache_type="snapshot"
    )

    cache_events = tuple(e for e in events if e["event"].startswith("cache."))
    (wrapper,) = (e for e in cache_events if e["depth"] == 0)
    (inner_event,) = (e for e in cache_events if e["depth"] > 0)
    assert meta["cache_key"] == wrapper["key"] != inner_event["key"]
    # the recorded parquet holds the run's result (2 groups), the inner one
    # the filtered rows (3)
    assert pq.read_metadata(meta["cache_path"]).num_rows == 2
    assert pq.read_metadata(inner_event["path"]).num_rows == 3

    # warm: the wrapper is served whole, so the inner node is never reached
    warm, warm_events = _run_cached_meta(
        expr_path, tmp_path / "runs", cache_dir=cache_dir, cache_type="snapshot"
    )
    assert (warm["cache_key"], warm["cache_hit"]) == (meta["cache_key"], True)
    assert [e["key"] for e in warm_events if e["event"].startswith("cache.")] == [
        wrapper["key"]
    ]


def test_run_cached_with_a_limit_still_records_the_cache_key(tmp_path):
    expr = xo.memtable({"a": [1, 2, 3]}, name="test_table")
    expr_path = build_expr(
        expr, builds_dir=tmp_path / "builds", cache_dir=tmp_path / "cache"
    )
    cache_dir = tmp_path / "run-cache"

    meta, _ = _run_cached_meta(
        expr_path,
        tmp_path / "runs",
        cache_dir=cache_dir,
        cache_type="snapshot",
        limit=1,
    )

    # the limit sits above the cache node: the parquet holds every row
    assert pq.read_metadata(meta["cache_path"]).num_rows == 3


def test_run_command_records_no_cache_key(tmp_path):
    expr = xo.memtable({"a": [1, 2, 3]}, name="test_table")
    expr_path = build_expr(
        expr, builds_dir=tmp_path / "builds", cache_dir=tmp_path / "cache"
    )
    runs_dir = tmp_path / "runs"
    with patch(
        "xorq.common.utils.logging_utils.get_xorq_runs_dir", return_value=runs_dir
    ):
        run_command(str(expr_path), str(tmp_path / "out.parquet"), "parquet")

    meta = Runs(expr_dir=runs_dir / expr_path.name).runs[0].read_meta()
    assert "cache_key" not in meta


def test_run_command_writes_run_logger(tmp_path):
    expr = xo.memtable({"x": [10, 20, 30]}, name="t")
    expr_path = build_expr(
        expr, builds_dir=tmp_path / "builds", cache_dir=tmp_path / "cache"
    )
    output_path = tmp_path / "out.parquet"
    runs_dir = tmp_path / "runs"

    with patch(
        "xorq.common.utils.logging_utils.get_xorq_runs_dir", return_value=runs_dir
    ):
        run_command(str(expr_path), str(output_path), "parquet")

        expr_hash = expr_path.name
        runs_obj = Runs(expr_dir=runs_dir / expr_hash)
        assert len(runs_obj.list()) == 1, "Expected exactly one run to be recorded"

        run: Run = runs_obj.runs[0]
        assert uuid.UUID(run.run_id).version == 4, "Run ID should be a UUID4"

        meta = run.read_meta()
        assert meta is not None
        assert meta["status"] == "ok"
        assert meta["run_id"] == run.run_id
        assert meta["expr_hash"] == expr_hash
        assert meta["expr_path"] == str(expr_path)
        assert meta["output_format"] == "parquet"
        assert "started_at" in meta
        assert "completed_at" in meta
        assert meta["xorq_version"] == xorq.__version__

        events = run.read_events()
        event_names = [e["event"] for e in events]
        assert "run.start" in event_names
        assert "run.expr_loaded" in event_names
        assert "run.done" in event_names
        assert "run.output_written" in event_names

        loaded_event = next(e for e in events if e["event"] == "run.expr_loaded")
        assert "elapsed_s" in loaded_event
        assert loaded_event["elapsed_s"] >= 0

        written_event = next(e for e in events if e["event"] == "run.output_written")
        assert "bytes" in written_event
        assert written_event["bytes"] > 0


def test_run_command_run_logger_error_status(tmp_path):
    runs_dir = tmp_path / "runs"
    nonexistent_path = tmp_path / "does_not_exist"

    with patch(
        "xorq.common.utils.logging_utils.get_xorq_runs_dir", return_value=runs_dir
    ):
        with pytest.raises(Exception):  # noqa: B017
            run_command(str(nonexistent_path), str(tmp_path / "out.parquet"))

        expr_hash = nonexistent_path.name
        runs_obj = Runs(expr_dir=runs_dir / expr_hash)
        assert len(runs_obj.list()) == 1

        meta = runs_obj.runs[0].read_meta()
        assert meta is not None
        assert meta["status"] == "error"
        assert "error" in meta


def test_run_logger_multiple_runs(tmp_path):
    expr = xo.memtable({"v": [1, 2]}, name="t2")
    expr_path = build_expr(
        expr, builds_dir=tmp_path / "builds", cache_dir=tmp_path / "cache"
    )
    output_path = tmp_path / "out.parquet"
    runs_dir = tmp_path / "runs"

    with patch(
        "xorq.common.utils.logging_utils.get_xorq_runs_dir", return_value=runs_dir
    ):
        run_command(str(expr_path), str(output_path), "parquet")
        run_command(str(expr_path), str(output_path), "parquet")

        expr_hash = expr_path.name
        run_ids = Runs(expr_dir=runs_dir / expr_hash).list()
        assert len(run_ids) == 2
        assert run_ids[0] != run_ids[1]


@pytest.mark.parametrize("command", ["run", "run-cached"])
def test_run_command_dev_null_output(tmp_path, command):
    # https://github.com/xorq-labs/xorq/issues/2409
    (tmp_path / "expr.py").write_text(
        "import xorq.api as xo\n\nexpr = xo.memtable({'a': [1, 2, 3]})\n"
    )
    (returncode, stdout, stderr) = subprocess_run(
        ["xorq", "build", "expr.py", "-e", "expr"], cwd=tmp_path
    )
    assert returncode == 0, stderr
    match = re.search(r"builds/[0-9a-f]+", stdout.decode("ascii"))
    assert match, "No expression hash"
    build_path = match.group()

    for format_args in ([], ["-f", "arrow"]):
        (returncode, _, stderr) = subprocess_run(
            ["xorq", command, build_path, "-o", "/dev/null", *format_args],
            cwd=tmp_path,
        )
        assert returncode == 0, stderr
        assert b"Traceback" not in stderr


@pytest.mark.parametrize(
    "expression,message",
    [
        ("integer", "The object integer must be an instance of"),
        ("missing", "Expression missing not found"),
    ],
)
@pytest.mark.slow(level=1)
def test_build_command_bad_expr_name(tmp_path, fixture_dir, expression, message):
    builds_dir = tmp_path / "builds"
    script_path = fixture_dir / "pipeline.py"

    test_args = [
        "xorq",
        "build",
        str(script_path),
        "-e",
        expression,
        "--builds-dir",
        str(builds_dir),
    ]
    (returncode, _, stderr) = subprocess_run(test_args)
    assert returncode != 0
    assert message in stderr.decode("ascii")


@pytest.mark.parametrize(
    ("example", "expr_name"),
    [
        pytest.param(example, expr_name, marks=examples_remote_marks(example))
        for example, expr_name in build_run_examples_expr_names
    ],
)
@pytest.mark.slow(level=2)
def test_examples(
    example,
    expr_name,
    examples_dir,
    tmp_path,
    monkeypatch,
):
    # the examples write caches and warehouses into the subprocesses' cwd
    monkeypatch.chdir(tmp_path)
    # build
    builds_dir = tmp_path / "builds"
    example_path = examples_dir / example
    assert example_path.exists()
    build_args = (
        "xorq",
        "build",
        str(example_path),
        "--expr-name",
        expr_name,
        "--builds-dir",
        str(builds_dir),
    )
    print(" ".join(build_args), file=sys.stderr)
    (returncode, stdout, stderr) = subprocess_run(build_args)
    assert returncode == 0, stderr
    print(stderr.decode("ascii"), file=sys.stderr)
    expression_path = Path(stdout.decode("ascii").strip().split("\n")[-1])
    # debugging can capture stdout and result in spurious path of "."
    assert expression_path.name and expression_path.exists()

    # run
    output_format = "parquet"
    output_path = expression_path / f"test.{output_format}"
    assert not output_path.exists()
    run_args = (
        "xorq",
        "run",
        str(expression_path),
        "--format",
        output_format,
        "--output-path",
        str(output_path),
    )
    print(" ".join(run_args), file=sys.stderr)
    (returncode, stdout, stderr) = subprocess_run(run_args)
    assert returncode == 0, stderr
    print(stderr, file=sys.stderr)
    assert output_path.exists()


def test_init_command_default(tmpdir):
    path = Path(tmpdir).joinpath("xorq-template-default")
    init_args = (
        "xorq",
        "init",
        "--path",
        str(path),
    )
    print(" ".join(init_args), file=sys.stderr)
    (returncode, stdout, stderr) = subprocess_run(init_args)
    assert returncode == 0, stderr
    assert path.exists()
    assert path.joinpath("pyproject.toml").exists()


@pytest.mark.parametrize("template", InitTemplates)
def test_init_command_sklearn(template, tmpdir):
    path = Path(tmpdir).joinpath(f"xorq-template-{template}")
    init_args = (
        "xorq",
        "init",
        "--path",
        str(path),
        "--template",
        template,
    )
    print(" ".join(init_args), file=sys.stderr)
    (returncode, stdout, stderr) = subprocess_run(init_args)
    assert returncode == 0, stderr
    assert path.exists()
    assert path.joinpath("pyproject.toml").exists()


@pytest.mark.parametrize("template", InitTemplates)
def test_init_command_path_exists(template, tmpdir):
    path = Path(tmpdir).joinpath(f"xorq-template-{template}")
    init_args = (
        "xorq",
        "init",
        "--path",
        str(path),
        "--template",
        template,
    )
    print(" ".join(init_args), file=sys.stderr)
    path.mkdir()
    (returncode, stdout, stderr) = subprocess_run(init_args)
    assert returncode != 0


def uv_build_args(script_path, root, *options):
    """``xorq uv build`` args that build under ``root``, not ``./builds``."""
    return (
        "xorq",
        "uv",
        "build",
        "--builds-dir",
        str(Path(root) / "builds"),
        str(script_path),
        *options,
    )


@pytest.mark.slow(level=2)
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="requirements.txt issues for python3.10"
)
@pytest.mark.parametrize("template", OFFLINE_TEMPLATES)
def test_init_uv_build_uv_run(template, tmpdir):
    tmpdir = Path(tmpdir)
    path = tmpdir.joinpath(f"xorq-template-{template}")
    init_args = (
        "xorq",
        "init",
        "--path",
        str(path),
        "--template",
        template,
    )
    print(" ".join(init_args), file=sys.stderr)
    (returncode, stdout, stderr) = subprocess_run(init_args)
    assert returncode == 0, stderr
    assert path.exists()
    assert path.joinpath("pyproject.toml").exists()
    assert path.joinpath("requirements.txt").exists()
    # Remove pre-committed requirements.txt; the template's copy may have been
    # exported with a different uv version than CI, causing a sync-check failure.
    path.joinpath("requirements.txt").unlink()

    build_args = uv_build_args(path.joinpath("expr.py"), tmpdir)
    (returncode, stdout, stderr) = subprocess_run(build_args, text=True)
    assert returncode == 0, stderr
    build_path = Path(stdout.strip().split("\n")[-1])
    assert build_path.exists()

    output_path = tmpdir.joinpath("output")
    run_args = (
        "xorq",
        "uv",
        "run",
        "--output-path",
        str(output_path),
        str(build_path),
    )
    (returncode, stdout, stderr) = subprocess_run(run_args, text=True)
    assert returncode == 0, stderr
    assert output_path.exists()


@pytest.mark.slow(level=2)
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="requirements.txt issues for python3.10"
)
def test_uv_build_with_project_path(tmpdir):
    tmpdir = Path(tmpdir)
    path = tmpdir.joinpath("xorq-template-default")
    init_args = (
        "xorq",
        "init",
        "--path",
        str(path),
    )
    (returncode, stdout, stderr) = subprocess_run(init_args)
    assert returncode == 0, stderr
    (path / "requirements.txt").unlink(missing_ok=True)

    # Move script outside the project dir so upward search would fail
    script_path = tmpdir / "expr.py"
    shutil.copy2(path / "expr.py", script_path)

    build_args = uv_build_args(script_path, tmpdir, "--project-path", str(path))
    (returncode, stdout, stderr) = subprocess_run(build_args, text=True)
    assert returncode == 0, stderr
    build_path = Path(stdout.strip().split("\n")[-1])
    assert build_path.exists()


@pytest.mark.slow(level=2)
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="requirements.txt issues for python3.10"
)
def test_uv_build_no_all_extras(tmpdir):
    tmpdir = Path(tmpdir)
    path = tmpdir.joinpath("xorq-template-default")
    (returncode, _, stderr) = subprocess_run(("xorq", "init", "--path", str(path)))
    assert returncode == 0, stderr
    (path / "requirements.txt").unlink(missing_ok=True)
    build_args = uv_build_args(path / "expr.py", tmpdir, "--no-all-extras")
    (returncode, stdout, stderr) = subprocess_run(build_args, text=True)
    assert returncode == 0, stderr
    build_path = Path(stdout.strip().split("\n")[-1])
    assert build_path.exists()


@pytest.mark.slow(level=2)
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="requirements.txt issues for python3.10"
)
def test_uv_build_with_extra(tmpdir):
    import tomlkit  # noqa: PLC0415

    tmpdir = Path(tmpdir)
    path = tmpdir.joinpath("xorq-template-default")
    (returncode, _, stderr) = subprocess_run(("xorq", "init", "--path", str(path)))
    assert returncode == 0, stderr
    # Add an optional dependency group and re-lock
    pyproject = path / "pyproject.toml"
    data = tomlkit.loads(pyproject.read_text())
    data["project"]["optional-dependencies"] = {"testgroup": ["requests>=2"]}
    pyproject.write_text(tomlkit.dumps(data))
    subprocess_run(("uv", "lock", "--directory", str(path)))
    (path / "requirements.txt").unlink(missing_ok=True)
    build_args = uv_build_args(
        path / "expr.py", tmpdir, "--no-all-extras", "--extra", "testgroup"
    )
    (returncode, stdout, stderr) = subprocess_run(build_args, text=True)
    assert returncode == 0, stderr
    build_path = Path(stdout.strip().split("\n")[-1])
    assert build_path.exists()


# nodes of the pipeline_https build picked by type and role; their hashes are
# snapshot files, so a normalization change is regenerated by --snapshot-update
serve_roles = {
    "batting": (rel.Read, lambda node: node.name == "batting"),
    "awards_players": (rel.Read, lambda node: node.name == "awards_players"),
    "left": (ops.Filter, lambda node: node.parent.tag == "read-batting"),
    "right": (ops.DropColumns, lambda node: True),
}


@pytest.fixture(scope="session")
def pipeline_https_build(tmp_path_factory, fixture_dir):
    builds_dir = tmp_path_factory.mktemp("builds")
    script_path = fixture_dir / "pipeline_https.py"

    build_args = [
        "xorq",
        "build",
        str(script_path),
        "--expr-name",
        "expr",
        "--builds-dir",
        str(builds_dir),
    ]
    (returncode, stdout, stderr) = subprocess_run(build_args, text=True)

    assert "Building expr" in stderr
    assert returncode == 0, stderr
    assert builds_dir.exists()
    serve_dir = Path(stdout.strip())
    return serve_dir


@contextlib.contextmanager
def serve_process(args):
    proc = _subprocess.Popen(args, stdout=_subprocess.PIPE, stderr=_subprocess.PIPE)
    peeker = Peeker(proc.stdout)
    try:
        yield proc, peeker
    finally:
        proc.terminate()
        proc.wait()


def peek_port(proc, peeker, timeout=60):
    def do_match(buf):
        (*_, line) = remove_ansi_escape(buf.decode("ascii").strip()).rsplit("\n", 1)
        match = re.match(".*on grpc://localhost:(\\d+)$", line)
        return match

    proc.poll()
    if proc.returncode:
        raise Exception(proc.stderr.read())
    try:
        buf = peeker.peek_line_until(do_match, timeout=timeout)
    except TimeoutError as e:
        proc.terminate()
        raise Exception(proc.stderr.read()) from e
    (as_string,) = do_match(buf).groups()
    port = int(as_string)
    return port


def hit_server(port, expr):
    client = FlightClient(port=port)
    (_, rbr) = client.do_exchange("default", expr)
    df = rbr.read_pandas()
    return df


@pytest.mark.slow(level=3)
@pytest.mark.xdist_group(name="serve")
@pytest.mark.snapshot_check
@pytest.mark.parametrize("role", tuple(serve_roles))
def test_serve_unbound_hash(role, pipeline_https_build, snapshot):
    (typ, matches) = serve_roles[role]
    expr = load_expr(pipeline_https_build)
    (node,) = filter(matches, walk_nodes(typ, expr))
    serve_hash = compute_expr_hash(node, strategy=SnapshotStrategy())
    snapshot.assert_match(serve_hash, "serve_hash.txt")
    subexpr = node.to_expr()

    serve_args = (
        "xorq",
        "serve-unbound",
        str(pipeline_https_build),
        "--to-unbind-hash",
        serve_hash,
    ) + (() if typ in replace_typs else ("--typ", f"{typ.__module__}.{typ.__name__}"))
    with serve_process(serve_args) as (proc, peeker):
        port = peek_port(proc, peeker)
        actual = hit_server(port=port, expr=subexpr)
        expected = expr.execute()
        (actual, expected) = (
            df.sort_values(list(df.columns), ignore_index=True)
            for df in (actual, expected)
        )
        assert actual.equals(expected)


serve_tags = (
    "read-batting",
    "read-players",
    "batting-filtered",
    "players-filtered",
    # this needs the fix for finding the correct source
    "joined",
)


@pytest.mark.slow(level=3)
@pytest.mark.xdist_group(name="serve")
@pytest.mark.parametrize("serve_tag", serve_tags)
def test_serve_unbound_tag(serve_tag, pipeline_https_build):
    expr = load_expr(pipeline_https_build)
    subexpr = find_node(expr, hash=None, tag=serve_tag).to_expr()

    serve_args = (
        "xorq",
        "serve-unbound",
        str(pipeline_https_build),
        "--to-unbind-tag",
        serve_tag,
    )
    with serve_process(serve_args) as (proc, peeker):
        port = peek_port(proc, peeker)
        actual = hit_server(port=port, expr=subexpr)
        expected = expr.execute()
        (actual, expected) = (
            df.sort_values(list(df.columns), ignore_index=True)
            for df in (actual, expected)
        )
        assert actual.equals(expected)


@pytest.mark.slow(level=1)
@pytest.mark.xdist_group(name="serve")
def test_serve_unbound_tag_get_exchange(pipeline_https_build, parquet_dir):
    batting_url = "https://storage.googleapis.com/letsql-pins/batting/20240711T171118Z-431ef/batting.parquet"
    serve_tag = "read-batting"
    expr = load_expr(pipeline_https_build)

    serve_args = (
        "xorq",
        "serve-unbound",
        str(pipeline_https_build),
        "--to-unbind-tag",
        serve_tag,
    )
    with serve_process(serve_args) as (proc, peeker):
        port = peek_port(proc, peeker)

        flight_backend = xo.flight.connect(port=port)
        f = flight_backend.get_exchange("default")
        actual = xo.deferred_read_parquet(batting_url).pipe(f).execute()

        expected = expr.execute()
        (actual, expected) = (
            df.sort_values(list(df.columns), ignore_index=True)
            for df in (actual, expected)
        )
        assert actual.equals(expected)


@pytest.mark.slow(level=1)
@pytest.mark.xdist_group(name="serve")
def test_serve_unbound_tag_get_exchange_udf(fixture_dir, tmp_path):
    df = pd.DataFrame([float(v) for v in range(10)], columns=["x"])

    serve_tag = "full"

    builds_dir = tmp_path / "builds"
    script_path = fixture_dir / "pipeline_pandas_udf.py"

    # Capture print output
    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        build_command(script_path, "expr", str(builds_dir))

    serve_args = (
        "xorq",
        "serve-unbound",
        str(output.getvalue().strip()),
        "--to-unbind-tag",
        serve_tag,
    )
    with serve_process(serve_args) as (proc, peeker):
        port = peek_port(proc, peeker)

        flight_backend = xo.flight.connect(port=port)
        f = flight_backend.get_exchange("default")
        actual = xo.connect().register(df).select("x").pipe(f).execute()

        assert not actual.empty


@pytest.mark.slow(level=3)
@pytest.mark.xdist_group(name="serve")
def test_serve_penguins_template(tmpdir, tmp_path):
    tmpdir = Path(tmpdir)
    path = tmpdir.joinpath("xorq-template-penguins")
    init_args = (
        "xorq",
        "init",
        "--path",
        str(path),
        "--template",
        "penguins",
    )

    (returncode, stdout, stderr) = subprocess_run(init_args)

    assert returncode == 0, stderr
    assert path.exists()
    assert path.joinpath("pyproject.toml").exists()
    assert path.joinpath("requirements.txt").exists()

    target_dir = tmp_path / "build"
    build_args = [
        "xorq",
        "build",
        str(path / "expr.py"),
        "--builds-dir",
        str(target_dir),
    ]
    (returncode, stdout, stderr) = subprocess_run(build_args)

    assert "Building expr" in stderr.decode("ascii")
    assert returncode == 0, stderr

    if match := re.search(f"{target_dir}/([0-9a-f]+)", stdout.decode("ascii")):
        # a hand-maintained literal, not a snapshot: the two CachedNode splits
        # differ only in their split predicate, so there is no role to pick by
        serve_hash = "3d5498b45e7748a902088cf4374a5575"  # CachedNode (test split)

        serve_args = (
            "xorq",
            "serve-unbound",
            str(target_dir / match.group()),
            "--to-unbind-hash",
            serve_hash,
        )
        with serve_process(serve_args) as (proc, peeker):
            port = peek_port(proc, peeker)

            # Create sample penguin data using memtable instead of reading from URL
            sample_data = pd.DataFrame(
                {
                    "bill_length_mm": [
                        39.1,
                        39.5,
                        40.3,
                        36.7,
                        39.3,
                        38.9,
                        39.2,
                        34.1,
                        42.0,
                        37.8,
                    ],
                    "bill_depth_mm": [
                        18.7,
                        17.4,
                        18.0,
                        19.3,
                        20.6,
                        17.8,
                        19.6,
                        18.1,
                        20.2,
                        17.1,
                    ],
                    "species": [
                        "Adelie",
                        "Adelie",
                        "Adelie",
                        "Adelie",
                        "Adelie",
                        "Chinstrap",
                        "Chinstrap",
                        "Chinstrap",
                        "Gentoo",
                        "Gentoo",
                    ],
                }
            )

            expr = xo.memtable(sample_data, name="penguins")

            actual = hit_server(port=port, expr=expr)
            assert not actual.empty
            assert actual["predict"].isin(("Adelie", "Chinstrap", "Gentoo")).all()
            assert len(actual) == len(sample_data)
    else:
        raise AssertionError("No expression hash")


# ---------------------------------------------------------------------------
# uv run-cached / uv run-unbound: help-text tests
# ---------------------------------------------------------------------------


def test_uv_run_cached_help():
    result = CliRunner().invoke(cli, ["uv", "run-cached", "--help"])
    assert result.exit_code == 0
    for flag in (
        "--cache-type",
        "--ttl",
        "--limit",
        "--params",
        "--cache-dir",
        "--output-path",
        "--format",
    ):
        assert flag in result.output, f"missing {flag}"


def test_uv_run_unbound_help():
    result = CliRunner().invoke(cli, ["uv", "run-unbound", "--help"])
    assert result.exit_code == 0
    for flag in (
        "--to-unbind-hash",
        "--to-unbind-tag",
        "--typ",
        "--batch-size",
        "--instream",
        "--limit",
        "--output-path",
        "--format",
    ):
        assert flag in result.output, f"missing {flag}"
    assert "stdout" in result.output, "--output-path help text should mention stdout"


def test_catalog_serve_unbound_help():
    result = CliRunner().invoke(catalog_cli, ["serve-unbound", "--help"])
    assert result.exit_code == 0
    for flag in (
        "--to-unbind-hash",
        "--to-unbind-tag",
        "--typ",
        "--host",
        "--port",
        "--prometheus-port",
        "--code",
        "--fuse",
        "--rename-params",
        "--params",
        "--cache-dir",
    ):
        assert flag in result.output, f"missing {flag}"


@pytest.mark.slow(level=2)
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="requirements.txt issues for python3.10"
)
def test_uv_run_cached_roundtrip(tmpdir):
    tmpdir = Path(tmpdir)
    path = tmpdir / "xorq-template-penguins"
    (returncode, _, stderr) = subprocess_run(
        ("xorq", "init", "--path", str(path), "--template", "penguins"), text=True
    )
    assert returncode == 0, stderr
    # Template's requirements.txt may be from a different uv version, causing sync failures
    path.joinpath("requirements.txt").unlink(missing_ok=True)

    (returncode, stdout, stderr) = subprocess_run(
        uv_build_args(path / "expr.py", tmpdir), text=True
    )
    assert returncode == 0, stderr
    # build_command prints the build directory path as the last line of stdout
    build_path = Path(stdout.strip().split("\n")[-1])
    assert build_path.exists(), (
        f"build_path not found: {build_path!r} (stdout={stdout!r})"
    )

    output_path = tmpdir / "cached_output.parquet"
    cache_dir = tmpdir / "cache"
    (returncode, _, stderr) = subprocess_run(
        (
            "xorq",
            "uv",
            "run-cached",
            str(build_path),
            "--cache-type",
            "modification-time",
            "--output-path",
            str(output_path),
            "--cache-dir",
            str(cache_dir),
        ),
        text=True,
    )
    assert returncode == 0, stderr
    assert output_path.exists()
    first_size = output_path.stat().st_size
    assert first_size > 0

    output_path_2 = tmpdir / "cached_output_2.parquet"
    (returncode, _, stderr) = subprocess_run(
        (
            "xorq",
            "uv",
            "run-cached",
            str(build_path),
            "--cache-type",
            "modification-time",
            "--output-path",
            str(output_path_2),
            "--cache-dir",
            str(cache_dir),
        ),
        text=True,
    )
    assert returncode == 0, stderr
    assert output_path_2.exists()
    assert output_path_2.stat().st_size == first_size


_PENGUINS_IPC_SCHEMA = pa.schema(
    [
        ("species", pa.string()),
        ("island", pa.string()),
        ("bill_length_mm", pa.float64()),
        ("bill_depth_mm", pa.float64()),
        ("flipper_length_mm", pa.float64()),
        ("body_mass_g", pa.float64()),
        ("sex", pa.string()),
        ("year", pa.int64()),
    ]
)


def _make_penguins_ipc_bytes():
    batch = pa.record_batch(
        [
            pa.array(["Adelie", "Gentoo", "Adelie"]),
            pa.array(["Torgersen", "Biscoe", "Dream"]),
            pa.array([39.1, 46.1, 36.7]),
            pa.array([18.7, 13.2, 19.3]),
            pa.array([181.0, 211.0, 193.0]),
            pa.array([3750.0, 5200.0, 3450.0]),
            pa.array(["male", "female", "female"]),
            pa.array([2007, 2007, 2007]),
        ],
        schema=_PENGUINS_IPC_SCHEMA,
    )
    buf = io.BytesIO()
    writer = pa.ipc.new_stream(buf, _PENGUINS_IPC_SCHEMA)
    writer.write_batch(batch)
    writer.close()
    return buf.getvalue()


@pytest.fixture(scope="session")
def uv_unbound_build(tmp_path_factory, fixture_dir):
    tmpdir = tmp_path_factory.mktemp("uv-unbound")
    path = tmpdir / "xorq-template-penguins"
    (returncode, _, stderr) = subprocess_run(
        ("xorq", "init", "--path", str(path), "--template", "penguins")
    )
    assert returncode == 0, stderr
    path.joinpath("requirements.txt").unlink(missing_ok=True)

    shutil.copy2(fixture_dir / "pipeline_unbound.py", path / "expr.py")

    (returncode, stdout, stderr) = subprocess_run(
        uv_build_args(path / "expr.py", tmpdir), text=True
    )
    assert returncode == 0, stderr
    build_path = Path(stdout.strip().split("\n")[-1])
    assert build_path.exists()
    return build_path


@pytest.mark.slow(level=2)
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="requirements.txt issues for python3.10"
)
def test_uv_run_unbound_roundtrip_stdin(uv_unbound_build, tmp_path):
    ipc_data = _make_penguins_ipc_bytes()
    output_path = tmp_path / "unbound_output.parquet"

    (returncode, _, stderr) = subprocess_run(
        (
            "xorq",
            "uv",
            "run-unbound",
            str(uv_unbound_build),
            "--to-unbind-tag",
            "source",
            "--output-path",
            str(output_path),
            "--format",
            "parquet",
        ),
        input=ipc_data,
        timeout=120,
    )
    assert returncode == 0, stderr
    assert output_path.exists()
    table = pq.read_table(output_path)
    assert len(table) == 2
    assert set(table.column_names) == {"species", "island", "bill_length_mm"}
    assert all(v.as_py() == "Adelie" for v in table.column("species"))


@pytest.mark.slow(level=2)
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="requirements.txt issues for python3.10"
)
def test_uv_run_unbound_roundtrip_file(uv_unbound_build, tmp_path):
    ipc_data = _make_penguins_ipc_bytes()
    ipc_path = tmp_path / "input.arrow"
    ipc_path.write_bytes(ipc_data)

    output_path = tmp_path / "unbound_output.parquet"

    (returncode, _, stderr) = subprocess_run(
        (
            "xorq",
            "uv",
            "run-unbound",
            str(uv_unbound_build),
            "--to-unbind-tag",
            "source",
            "-i",
            str(ipc_path),
            "--output-path",
            str(output_path),
            "--format",
            "parquet",
        ),
        text=True,
        timeout=120,
    )
    assert returncode == 0, stderr
    assert output_path.exists()
    table = pq.read_table(output_path)
    assert len(table) == 2
    assert set(table.column_names) == {"species", "island", "bill_length_mm"}
    assert all(v.as_py() == "Adelie" for v in table.column("species"))


@pytest.mark.slow(level=2)
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="requirements.txt issues for python3.10"
)
def test_uv_run_unbound_roundtrip_popen(uv_unbound_build, tmp_path):
    ipc_data = _make_penguins_ipc_bytes()
    output_path = tmp_path / "fd_output.parquet"

    proc = _subprocess.Popen(
        (
            "xorq",
            "uv",
            "run-unbound",
            str(uv_unbound_build),
            "--to-unbind-tag",
            "source",
            "--output-path",
            str(output_path),
            "--format",
            "parquet",
        ),
        stdin=_subprocess.PIPE,
        stdout=_subprocess.PIPE,
        stderr=_subprocess.PIPE,
    )
    stdout, stderr = proc.communicate(input=ipc_data, timeout=120)
    assert proc.returncode == 0, stderr.decode()
    assert output_path.exists()
    table = pq.read_table(output_path)
    assert len(table) == 2
    assert set(table.column_names) == {"species", "island", "bill_length_mm"}
    assert all(v.as_py() == "Adelie" for v in table.column("species"))


def test_batch_size_forwarded_to_pyarrow_stream(monkeypatch):
    """Verify batch_size flows from run_unbound CLI through to to_pyarrow_stream."""
    mock_stream = MagicMock()
    monkeypatch.setattr("xorq.expr.api.to_pyarrow_stream", mock_stream)

    sentinel = MagicMock()
    arbitrate_output_format(sentinel, "/dev/null", "arrow", batch_size=512)
    mock_stream.assert_called_once_with(sentinel, "/dev/null", chunk_size=512)


def test_batch_size_forwarded_from_run_unbound_cli():
    """Verify --batch-size is wired from the Click command to run_unbound_command."""
    captured = {}

    def spy(*args, **kwargs):
        captured.update(kwargs)

    with patch("xorq.cli.run_unbound_command", spy):
        result = CliRunner().invoke(
            cli,
            ["run-unbound", "/fake/build", "--batch-size", "256", "-f", "arrow"],
        )
    assert result.exit_code == 0, result.output
    assert captured.get("batch_size") == 256


def test_batch_size_omitted_when_none(monkeypatch):
    """Verify no chunk_size kwarg when batch_size is None."""
    mock_stream = MagicMock()
    monkeypatch.setattr("xorq.expr.api.to_pyarrow_stream", mock_stream)

    sentinel = MagicMock()
    arbitrate_output_format(sentinel, "/dev/null", "arrow", batch_size=None)
    mock_stream.assert_called_once_with(sentinel, "/dev/null")


# ---------------------------------------------------------------------------
# cli_options.py decorator tests
# ---------------------------------------------------------------------------


def _make_test_command(decorator, cmd_name="test"):
    """Build a minimal Click command using the given decorator(s)."""

    @click.command(cmd_name)
    @decorator
    def cmd(**kwargs):
        for k, v in sorted(kwargs.items()):
            click.echo(f"{k}={v}")

    return cmd


def test_output_options_bare_decorator():
    cmd = _make_test_command(output_options)
    result = CliRunner().invoke(cmd, [])
    assert result.exit_code == 0
    assert "output_format=parquet" in result.output
    assert "output_path=None" in result.output


def test_output_options_parametrized():
    @click.command()
    @output_options(output_path_help="Custom help text.")
    def cmd(output_path, output_format):
        click.echo(f"output_format={output_format}")

    result = CliRunner().invoke(cmd, ["--help"])
    assert result.exit_code == 0
    assert "Custom help text." in result.output


def test_output_options_explicit_values():
    cmd = _make_test_command(output_options)
    result = CliRunner().invoke(cmd, ["-o", "/tmp/out.csv", "-f", "csv"])
    assert result.exit_code == 0
    assert "output_format=csv" in result.output
    assert "output_path=/tmp/out.csv" in result.output


def test_limit_option_decorator():
    cmd = _make_test_command(limit_option)
    result = CliRunner().invoke(cmd, ["--limit", "42"])
    assert result.exit_code == 0
    assert "limit=42" in result.output


def test_params_option_dest_name():
    cmd = _make_test_command(params_option)
    result = CliRunner().invoke(cmd, ["--params", "x=1", "--params", "y=2"])
    assert result.exit_code == 0
    assert "raw_params=('x=1', 'y=2')" in result.output


def test_cache_dir_option_decorator():
    cmd = _make_test_command(cache_dir_option)
    result = CliRunner().invoke(cmd, ["--cache-dir", "/tmp/cache"])
    assert result.exit_code == 0
    assert "cache_dir=/tmp/cache" in result.output


def test_cache_strategy_options_decorator():
    cmd = _make_test_command(cache_strategy_options)
    result = CliRunner().invoke(cmd, ["--cache-type", "snapshot", "--ttl", "300"])
    assert result.exit_code == 0
    assert "cache_type=snapshot" in result.output
    assert "ttl=300" in result.output


def test_unbind_options_decorator():
    cmd = _make_test_command(unbind_options)
    result = CliRunner().invoke(
        cmd, ["--to-unbind-hash", "abc", "--to-unbind-tag", "v1", "--typ", "int"]
    )
    assert result.exit_code == 0
    assert "to_unbind_hash=abc" in result.output
    assert "to_unbind_tag=v1" in result.output
    assert "typ=int" in result.output


def test_serve_options_decorator():
    cmd = _make_test_command(serve_options)
    result = CliRunner().invoke(cmd, ["--host", "0.0.0.0", "--port", "8080"])
    assert result.exit_code == 0
    assert "host=0.0.0.0" in result.output
    assert "port=8080" in result.output


def test_maybe_unzip_non_zip_passthrough(tmp_path: Path) -> None:
    build_dir = tmp_path / "my_build"
    build_dir.mkdir()
    with maybe_unzip(str(build_dir)) as p:
        assert p == str(build_dir)


def test_maybe_unzip_valid_zip(tmp_path: Path) -> None:
    build_dir = tmp_path / "my_build"
    build_dir.mkdir()
    (build_dir / "file.txt").write_text("hello")
    zip_path = tmp_path / "archive.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(build_dir / "file.txt", "my_build/file.txt")
    with maybe_unzip(str(zip_path)) as p:
        assert p != str(zip_path)
        assert Path(p).is_dir()
        assert (Path(p) / "file.txt").read_text() == "hello"


def test_maybe_unzip_case_insensitive_extension(tmp_path: Path) -> None:
    build_dir = tmp_path / "my_build"
    build_dir.mkdir()
    (build_dir / "file.txt").write_text("hello")
    zip_path = tmp_path / "archive.ZIP"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(build_dir / "file.txt", "my_build/file.txt")
    with maybe_unzip(str(zip_path)) as p:
        assert Path(p).is_dir()
        assert (Path(p) / "file.txt").read_text() == "hello"


def test_maybe_unzip_nonexistent_zip_raises(tmp_path: Path) -> None:
    zip_path = tmp_path / "does_not_exist.zip"
    with pytest.raises(FileNotFoundError):
        with maybe_unzip(str(zip_path)) as _:
            pass


def test_maybe_unzip_invalid_zip_raises(tmp_path: Path) -> None:
    zip_path = tmp_path / "bad.zip"
    zip_path.write_text("this is not a zip")
    with pytest.raises(zipfile.BadZipFile):
        with maybe_unzip(str(zip_path)) as _:
            pass


def test_run_command_without_limit_has_no_otel_warning(tmp_path):
    """GH #1940: xorq run without --limit does not print the OTel 'Invalid type NoneType' warning."""
    build_dir = build_expr(
        xo.memtable({"a": [1, 2, 3]}), builds_dir=tmp_path / "builds"
    )
    output_path = tmp_path / "out.parquet"
    (returncode, _, stderr) = subprocess_run(
        ["xorq", "run", str(build_dir), "-o", str(output_path)]
    )
    assert returncode == 0, stderr
    assert "Invalid type NoneType" not in stderr.decode()
    assert pq.read_table(output_path).num_rows == 3
