from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import click
import pandas as pd
import pyarrow as pa
import pytest
from click.testing import CliRunner

import xorq.api as xo
from xorq.catalog import cli as cli_mod
from xorq.catalog import zip_utils
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import (
    _assert_requirements_identical,
    _entry_run_bundle,
    _forward_ctx_params,
    _has_expr_modifications,
    _stage_bundle_into_build,
    cli,
)
from xorq.catalog.tests.conftest import git_storage_only
from xorq.cli import cli as top_cli
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.ibis_yaml.enums import DumpFiles


# The uv end-to-end tests below are git_storage_only: they exercise uv
# resolving and running the packaged entry, and reading the entry out of each
# storage backend is covered by the in-process run and compose tests here.


@pytest.fixture(autouse=True)
def _cwd_in_tmp_path(tmp_path, monkeypatch):
    # compose, join and union build into ./builds; keep that out of the repo
    monkeypatch.chdir(tmp_path)


# --- run command ---


def test_run_single_entry(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "src", "-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output


def test_run_default_output(runner, catalog_with_source_and_transform):
    """Default output (no -o) writes to /dev/null, exits 0."""
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "src"],
    )
    assert result.exit_code == 0, result.output


def test_run_with_limit(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "src", "-o", "-", "-f", "csv", "--limit", "1"],
    )
    assert result.exit_code == 0, result.output
    lines = result.output.strip().splitlines()
    assert len(lines) == 2  # header + 1 data row


def test_run_with_code(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "run",
            "src",
            "-c",
            "source.filter(source.amount > 15)",
            "-o",
            "-",
            "-f",
            "csv",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output
    # amount <= 15 should be filtered out (only 20.0 and 30.0 remain)
    lines = result.output.strip().splitlines()
    assert len(lines) == 3  # header + 2 data rows


def test_run_rejects_unbound_entry(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "trn"],
    )
    assert result.exit_code != 0
    assert "unbound expression" in result.output


def test_run_two_entries(runner, catalog_with_source_and_transform):
    """run src trn  — compose + execute in one shot."""
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "src", "trn", "-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output


def test_run_two_entries_with_code(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "run",
            "src",
            "-c",
            "source.filter(source.amount > 15)",
            "-o",
            "-",
            "-f",
            "csv",
        ],
    )
    assert result.exit_code == 0, result.output
    lines = result.output.strip().splitlines()
    assert len(lines) == 3  # header + 2 data rows


def test_run_two_entries_json(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "src", "trn", "-o", "-", "-f", "json"],
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output


def test_run_two_entries_with_limit(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "run",
            "src",
            "trn",
            "-o",
            "-",
            "-f",
            "csv",
            "--limit",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    lines = result.output.strip().splitlines()
    assert len(lines) == 2  # header + 1 data row


@pytest.mark.parametrize(
    "wrap",
    (pytest.param(False, id="bare"), pytest.param(True, id="into_backend")),
)
def test_run_entry_joining_two_upstream_entries(
    runner: CliRunner, catalog_path: str, tmp_path: Path, wrap: bool
) -> None:
    """#2148: each source reads on its own connection; fusing must not merge them."""
    (tmp_path / "left.csv").write_text("id,v\n1,a\n2,b\n")
    (tmp_path / "right.csv").write_text("id,w\n1,x\n2,y\n")
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    for name in ("left", "right"):
        source = xo.deferred_read_csv(tmp_path / f"{name}.csv", con=xo.connect())
        catalog.add(source, aliases=(name,))
    local = xo.connect()
    joined = catalog.load("left", con=local).join(
        catalog.load("right", con=local), "id"
    )
    catalog.add(
        joined.into_backend(xo.connect()) if wrap else joined, aliases=("joined",)
    )

    result = runner.invoke(
        cli, ["--path", catalog_path, "run", "joined", "-o", "-", "-f", "csv"]
    )

    assert result.exit_code == 0, result.output
    assert sorted(result.output.strip().splitlines()[1:]) == ['1,"a","x"', '2,"b","y"']


def test_run_entry_joining_tables_of_one_database(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    """Separate connections to one database still run the join as one query."""
    db_path = str(tmp_path / "shared.sqlite")
    seed = xo.sqlite.connect(db_path)
    seed.create_table("left", pd.DataFrame({"id": [1, 2], "v": ["a", "b"]}))
    seed.create_table("right", pd.DataFrame({"id": [1, 2], "w": ["x", "y"]}))
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    for name in ("left", "right"):
        catalog.add(xo.sqlite.connect(db_path).table(name), aliases=(name,))
    local = xo.sqlite.connect(db_path)
    joined = catalog.load("left", con=local).join(
        catalog.load("right", con=local), "id"
    )
    catalog.add(joined, aliases=("joined",))

    result = runner.invoke(
        cli, ["--path", catalog_path, "run", "joined", "-o", "-", "-f", "csv"]
    )

    assert result.exit_code == 0, result.output
    assert sorted(result.output.strip().splitlines()[1:]) == ['1,"a","x"', '2,"b","y"']


@pytest.mark.parametrize("command", ("run", "run-cached"))
@pytest.mark.parametrize(
    "table_names",
    (("t", "t"), ("only_a", "only_b")),
    ids=("same-name", "different-names"),
)
def test_run_entry_joining_tables_of_two_databases(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    command: str,
    table_names: tuple[str, str],
) -> None:
    """Tables in two database files are not fused into one query.

    Fused, a same-named table resolved on whichever file find_backend popped
    (rows depended on PYTHONHASHSEED); different names raised "no such table".
    """
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    for alias, table_name, v in zip(("a", "b"), table_names, (100, -1)):
        db_path = str(tmp_path / f"{alias}.sqlite")
        xo.sqlite.connect(db_path).create_table(
            table_name, pd.DataFrame({"id": [1], "v": [v]})
        )
        catalog.add(xo.sqlite.connect(db_path).table(table_name), aliases=(alias,))
    local = xo.connect()
    joined = catalog.load("a", con=local).join(
        catalog.load("b", con=local).rename(w="v"), "id"
    )
    catalog.add(joined, aliases=("joined",))
    cache_args = (
        ("--cache-dir", str(tmp_path / "cache")) if command == "run-cached" else ()
    )

    result = runner.invoke(
        cli,
        ["--path", catalog_path, command, "joined", *cache_args]
        + ["-o", "-", "-f", "csv"],
    )

    assert result.exit_code == 0, result.output
    assert result.output.strip().splitlines() == ['"id","v","w"', "1,100,-1"]


def test_run_no_entries(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run"],
    )
    assert result.exit_code != 0


def test_run_piped_arrow_into_unbound(runner, catalog_with_source_and_transform):
    """run bound -o - -f arrow | run unbound  — simulated via CliRunner input."""

    catalog_path, _, _ = catalog_with_source_and_transform

    # Step 1: run the source entry, capture arrow bytes
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "src", "-o", "-", "-f", "arrow"],
    )
    assert result.exit_code == 0, result.output
    arrow_bytes = result.output_bytes

    # Step 2: pipe arrow bytes into the unbound entry
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "trn", "-o", "-", "-f", "csv"],
        input=arrow_bytes,
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output
    assert "amount" in result.output


def test_run_nonexistent_entry(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "no-such-entry"],
    )
    assert result.exit_code != 0
    assert "not found" in result.output


# --- compose command ---


def test_compose_two_entries(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn"],
    )
    assert result.exit_code == 0, result.output
    assert "Cataloged as" in result.output


def test_compose_with_alias(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "-a", "composed-result"],
    )
    assert result.exit_code == 0, result.output
    assert "Cataloged as" in result.output
    assert "composed-result" in result.output


def test_compose_with_code(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "compose",
            "src",
            "-c",
            "source.filter(source.amount > 15)",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Cataloged as" in result.output


def test_compose_code_no_entry(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "-c", "source.limit(1)"],
    )
    assert result.exit_code != 0


def test_compose_no_entries(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose"],
    )
    assert result.exit_code != 0


def test_compose_dry_run(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    assert "Dry run" in result.output
    assert "Schema:" in result.output
    assert "user_id" in result.output
    # dry-run should NOT catalog
    assert "Cataloged" not in result.output


def test_compose_without_alias_catalogs_by_hash(
    runner, catalog_with_source_and_transform
):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn"],
    )
    assert result.exit_code == 0, result.output
    assert "Cataloged as" in result.output


# --- compose + run roundtrip tests ---


def test_compose_then_run_roundtrip(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    # compose with alias
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "-a", "my-composed"],
    )
    assert result.exit_code == 0, result.output
    # run the composed entry
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "my-composed", "-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output


def test_compose_then_run_json(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "-a", "json-test"],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "json-test", "-f", "json", "-o", "-"],
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output


def test_compose_then_run_parquet(runner, catalog_with_source_and_transform, tmpdir):
    catalog_path, _, _ = catalog_with_source_and_transform
    out = str(Path(tmpdir).joinpath("out.parquet"))
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "-a", "pq-test"],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "pq-test", "-f", "parquet", "-o", out],
    )
    assert result.exit_code == 0, result.output
    assert Path(out).exists()


def test_compose_then_run_csv_file(runner, catalog_with_source_and_transform, tmpdir):
    catalog_path, _, _ = catalog_with_source_and_transform
    out = str(Path(tmpdir).joinpath("out.csv"))
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "-a", "csv-test"],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "csv-test", "-f", "csv", "-o", out],
    )
    assert result.exit_code == 0, result.output
    assert Path(out).exists()
    assert "user_id" in Path(out).read_text()


def test_compose_then_run_arrow_file(runner, catalog_with_source_and_transform, tmpdir):
    catalog_path, _, _ = catalog_with_source_and_transform
    out = str(Path(tmpdir).joinpath("out.arrow"))
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "-a", "arrow-test"],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "arrow-test", "-f", "arrow", "-o", out],
    )
    assert result.exit_code == 0, result.output
    assert Path(out).exists()
    with open(out, "rb") as f:
        table = pa.ipc.open_stream(f).read_all()
    assert len(table) > 0


def test_compose_then_run_arrow_stdout(runner, catalog_with_source_and_transform):
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "-a", "arrow-stdout-test"],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "arrow-stdout-test", "-f", "arrow", "-o", "-"],
    )
    assert result.exit_code == 0, result.output
    assert len(result.output) > 0


# --- --pdb flag ---


def test_pdb_flag_invokes_post_mortem(runner, tmp_path, monkeypatch):
    """--pdb should let exceptions propagate to PdbGroup, which calls pdb.post_mortem."""
    mock_pm = MagicMock()
    monkeypatch.setattr("xorq.cli.pdb.post_mortem", mock_pm)

    # "catalog list" on a non-catalog directory fails inside the command body
    # (not at Click arg-parsing time), so it exercises click_context_catalog.
    result = runner.invoke(
        top_cli,
        ["--pdb", "catalog", "--path", str(tmp_path), "list"],
    )
    assert result.exit_code != 0
    assert mock_pm.called, "pdb.post_mortem was not called with --pdb"


def test_no_pdb_flag_wraps_exception(runner, tmp_path):
    """Without --pdb, errors should be wrapped as clean 'Error: ...' messages."""
    result = runner.invoke(
        top_cli,
        ["catalog", "--path", str(tmp_path), "list"],
    )
    assert result.exit_code != 0
    assert "Error:" in result.output


# --- run-cached command ---


def test_run_cached_single_entry(runner, catalog_with_source_and_transform, tmp_path):
    catalog_path, _, _ = catalog_with_source_and_transform
    cache_dir = tmp_path / "cache"
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "run-cached",
            "src",
            "--cache-dir",
            str(cache_dir),
            "-o",
            "-",
            "-f",
            "csv",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output
    assert cache_dir.exists()
    assert any(cache_dir.iterdir())


def test_run_cached_two_entries(runner, catalog_with_source_and_transform, tmp_path):
    catalog_path, _, _ = catalog_with_source_and_transform
    cache_dir = tmp_path / "cache"
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "run-cached",
            "src",
            "trn",
            "--cache-dir",
            str(cache_dir),
            "-o",
            "-",
            "-f",
            "csv",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output


def test_run_cached_snapshot_type(runner, catalog_with_source_and_transform, tmp_path):
    catalog_path, _, _ = catalog_with_source_and_transform
    cache_dir = tmp_path / "cache"
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "run-cached",
            "src",
            "--cache-type",
            "snapshot",
            "--cache-dir",
            str(cache_dir),
            "-o",
            "-",
            "-f",
            "csv",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output


def test_run_cached_ttl(runner, catalog_with_source_and_transform, tmp_path):
    catalog_path, _, _ = catalog_with_source_and_transform
    cache_dir = tmp_path / "cache"
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "run-cached",
            "src",
            "--ttl",
            "60",
            "--cache-dir",
            str(cache_dir),
            "-o",
            "-",
            "-f",
            "csv",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "user_id" in result.output


def test_run_cached_no_entries(runner, catalog_with_source_and_transform, tmp_path):
    catalog_path, _, _ = catalog_with_source_and_transform
    cache_dir = tmp_path / "cache"
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "run-cached",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert result.exit_code != 0
    assert "At least one entry is required" in result.output


# --- _entry_run_bundle / _stage_bundle_into_build: direct unit tests ---


def test_entry_run_bundle_empty_entries_raises():
    with pytest.raises(click.ClickException, match="at least one entry"):
        with _entry_run_bundle(None, ()):
            pass


def test_stage_bundle_single_entry_copies_verbatim(
    catalog_with_source_and_transform, tmp_path
):
    """Single-entry path copies the entry's wheel + requirements verbatim."""
    catalog_path, _, _ = catalog_with_source_and_transform
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    build_path = tmp_path / "build"
    build_path.mkdir()

    with _entry_run_bundle(catalog, ("src",)) as bundle:
        _stage_bundle_into_build(bundle, build_path)

    wheels = list(build_path.glob("*.whl"))
    assert len(wheels) >= 1
    assert (build_path / DumpFiles.requirements).exists()


def test_entry_run_bundle_unknown_entry_raises(
    catalog_with_source_and_transform, tmp_path
):
    catalog_path, _, _ = catalog_with_source_and_transform
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    with pytest.raises(click.ClickException, match="not found"):
        with _entry_run_bundle(catalog, ("no-such-entry",)):
            pass


def test_stage_bundle_multi_entry_writes_shared_requirements_verbatim(
    catalog_with_source_and_transform, tmp_path
):
    """Multi-entry path requires byte-identical requirements.txt across
    entries and writes it verbatim (joint resolution is deferred to a
    follow-up PR)."""
    catalog_path, _, _ = catalog_with_source_and_transform
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    build_path = tmp_path / "build"
    build_path.mkdir()

    with _entry_run_bundle(catalog, ("src", "trn")) as bundle:
        _stage_bundle_into_build(bundle, build_path)

    wheels = list(build_path.glob("*.whl"))
    assert len(wheels) >= 1
    reqs = build_path / DumpFiles.requirements
    assert reqs.exists()
    text = reqs.read_text()
    assert "file://" not in text


def test_assert_requirements_identical_passes_when_equal():
    _assert_requirements_identical([("a", b"foo==1.0\n"), ("b", b"foo==1.0\n")])
    _assert_requirements_identical([("only", b"")])
    _assert_requirements_identical([])


def test_assert_requirements_identical_raises_on_mismatch():
    with pytest.raises(click.ClickException) as exc_info:
        _assert_requirements_identical([("a", b"foo==1.0\n"), ("b", b"foo==2.0\n")])
    msg = exc_info.value.message
    assert "requirements.txt differs across entries" in msg
    assert "'a'" in msg and "'b'" in msg


def test_assert_requirements_identical_ignores_line_endings():
    _assert_requirements_identical(
        [("linux", b"foo==1.0\nbar==2.0\n"), ("windows", b"foo==1.0\r\nbar==2.0")]
    )
    with pytest.raises(click.ClickException):
        _assert_requirements_identical(
            [("linux", b"foo==1.0\n"), ("windows", b"foo==2.0\r\n")]
        )


def test_entry_run_bundle_writes_lf_requirements_from_crlf_entry(
    catalog_with_source_and_transform,
):

    catalog_path, _, _ = catalog_with_source_and_transform
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    harvest = zip_utils.harvest_entry_from_zip
    seen = []

    def harvest_first_as_crlf(*args, **kwargs):
        wheel_paths, req_bytes, python_pin = harvest(*args, **kwargs)
        seen.append(req_bytes)
        if len(seen) == 1:
            req_bytes = req_bytes.replace(b"\n", b"\r\n")
        return wheel_paths, req_bytes, python_pin

    with patch.object(zip_utils, "harvest_entry_from_zip", harvest_first_as_crlf):
        with _entry_run_bundle(catalog, ("src", "trn")) as bundle:
            written = bundle.requirements_path.read_bytes()

    assert b"\r\n" not in written
    assert written == seen[1].strip() + b"\n"


# --- uv-subprocess test helpers ---


def _fake_uv_tool_run(captured=None, stdout="", stderr="", side_effect=None):
    def fake(*args, **kwargs):
        if captured is not None:
            captured["args"] = args
            captured["kwargs"] = kwargs
        if side_effect is not None:
            side_effect(*args, **kwargs)
        return SimpleNamespace(returncode=0, stdout=stdout, stderr=stderr)

    return fake


def _must_not_call(label):
    def _spy(*args, **kwargs):
        raise AssertionError(f"{label} must not be called")

    return _spy


# --- uv-subprocess path coverage ---
#
# Other tests in this file go through the auto-injecting `runner` fixture
# (which adds `--use-this-venv`), so they exercise the in-process branch.
# These tests cover the *uv* branch — the one that builds, merges joint
# wheels, and spawns `uv tool run xorq run`.


def test_catalog_run_invokes_packaged_runner(
    catalog_with_source_and_transform, monkeypatch
):
    """Without --use-this-venv, `catalog run` constructs a PackagedRunner
    pointing at the entry's extracted archive and forwards output options.
    Stub the subprocess so we don't pay for `uv tool run`. Build-path
    assertions run inside the stub because the fast path uses a temp dir
    that gets cleaned up when invoke returns."""
    calls = []

    def fake_run(self):
        calls.append(
            {
                "output_path": self.output_path,
                "output_format": self.output_format,
                "expr_exists": (self.build_path / DumpFiles.expr).exists(),
                "requirements_exists": (
                    self.build_path / DumpFiles.requirements
                ).exists(),
                "has_wheel": bool(list(self.build_path.glob("*.whl"))),
            }
        )
        return self

    monkeypatch.setattr("xorq.ibis_yaml.packager.PackagedRunner.run", fake_run)

    catalog_path, _, _ = catalog_with_source_and_transform
    bare = CliRunner()
    result = bare.invoke(
        cli,
        ["--path", catalog_path, "run", "src", "-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output

    (pr,) = calls
    assert pr["output_path"] == "-"
    assert pr["output_format"] == "csv"
    assert pr["expr_exists"]
    assert pr["requirements_exists"]
    assert pr["has_wheel"]


def test_catalog_run_fast_path_skips_merge(
    catalog_with_source_and_transform, monkeypatch
):
    """Single-entry, no-transform `catalog run` short-circuits to the
    archive — it must not deserialize the expression or invoke the
    merge/rebuild path."""
    monkeypatch.setattr(
        cli_mod, "_stage_bundle_into_build", _must_not_call("_stage_bundle_into_build")
    )
    monkeypatch.setattr(
        cli_mod, "_resolve_single_entry", _must_not_call("_resolve_single_entry")
    )
    monkeypatch.setattr("xorq.ibis_yaml.packager.PackagedRunner.run", lambda self: self)

    catalog_path, _, _ = catalog_with_source_and_transform
    bare = CliRunner()
    args = ["--path", catalog_path, "run", "src", "-o", "-", "-f", "csv"]

    result = bare.invoke(cli, args)
    assert result.exit_code == 0, result.output


def test_catalog_run_no_fuse_bypasses_fast_path(
    catalog_with_source_and_transform, monkeypatch
):
    """`--no-fuse` must fall through to the re-invoke path; the fast
    path runs PackagedRunner directly and would silently drop the flag."""
    captured = {}
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run", _fake_uv_tool_run(captured)
    )
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.PackagedRunner.run",
        _must_not_call("PackagedRunner.run"),
    )

    catalog_path, _, _ = catalog_with_source_and_transform
    bare = CliRunner()
    result = bare.invoke(
        cli,
        ["--path", catalog_path, "run", "src", "--no-fuse", "-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output

    args = captured["args"]
    assert "--no-fuse" in args


def test_catalog_run_reinvokes_via_uv_for_transforms(
    catalog_with_source_and_transform, monkeypatch
):
    """Transforms (--limit, -c, -p, --rename-params) under --no-use-this-venv
    must re-invoke `xorq catalog run --use-this-venv` via `uv tool run`
    instead of deserializing the expression in the caller — the caller's
    venv may not have the entry's pinned UDF deps."""
    captured = {}
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run", _fake_uv_tool_run(captured)
    )
    monkeypatch.setattr(
        cli_mod, "_resolve_single_entry", _must_not_call("_resolve_single_entry")
    )

    catalog_path, _, _ = catalog_with_source_and_transform
    bare = CliRunner()
    result = bare.invoke(
        cli,
        ["--path", catalog_path, "run", "src", "--limit", "1", "-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output

    assert "args" in captured, "uv_tool_run was not called"
    args = captured["args"]
    assert "xorq" in args
    assert "catalog" in args
    assert "run" in args
    assert "src" in args
    assert "--limit" in args
    assert "1" in args
    assert "--use-this-venv" in args


def test_catalog_run_cached_reinvokes_via_uv(
    catalog_with_source_and_transform, monkeypatch, tmp_path
):
    """`run-cached` without --use-this-venv goes through the same
    re-invocation path."""
    captured = {}
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run", _fake_uv_tool_run(captured)
    )
    monkeypatch.setattr(
        cli_mod, "_resolve_single_entry", _must_not_call("_resolve_single_entry")
    )

    catalog_path, _, _ = catalog_with_source_and_transform
    bare = CliRunner()
    result = bare.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "run-cached",
            "src",
            "--cache-dir",
            str(tmp_path),
            "-o",
            "-",
            "-f",
            "csv",
        ],
    )
    assert result.exit_code == 0, result.output

    args = captured["args"]
    assert "run-cached" in args
    assert "--cache-dir" in args
    assert str(tmp_path) in args


@pytest.mark.slow(level=1)
@pytest.mark.installs_entry_wheel
@git_storage_only
def test_catalog_run_uv_path_end_to_end(catalog_with_source_and_transform, tmp_path):
    """Full pipeline: archive => `uv tool run xorq run`. Slow because uv
    resolves and installs the entry's pinned env."""
    catalog_path, _, _ = catalog_with_source_and_transform
    out = tmp_path / "out.csv"
    result = subprocess.run(
        [
            "xorq",
            "catalog",
            "--path",
            catalog_path,
            "run",
            "src",
            "-o",
            str(out),
            "-f",
            "csv",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists() and out.stat().st_size > 0
    assert "user_id" in out.read_text()


# --- compose uv-reinvoke path coverage ---
#
# Other tests in this file go through the auto-injecting `runner` fixture
# (which adds `--use-this-venv`), so they exercise the in-process branch
# of compose. These tests cover the *uv* branch — outer spawns the inner
# under `uv tool run` and finalizes (merge wheels + catalog.add) here.


def test_catalog_compose_reinvokes_via_uv(
    catalog_with_source_and_transform, monkeypatch, tmp_path
):
    """Without --use-this-venv, `catalog compose` must (a) spawn the inner
    via `uv tool run`, (b) pass `--use-this-venv --emit-build-path-to <file>`
    to it (otherwise the inner would re-enter the outer path and recurse,
    or would mutate the catalog twice), (c) NOT load .expr in the caller
    shell. The fake uv_tool_run writes pre_built to the requested file."""
    pre_built = tmp_path / "fake-build"
    pre_built.mkdir()
    (pre_built / DumpFiles.expr).write_text("# placeholder\n")
    (pre_built / DumpFiles.requirements).write_text("")

    captured = {}

    def _write_build_path(*args, **kwargs):
        idx = args.index("--emit-build-path-to")
        Path(args[idx + 1]).write_text(str(pre_built))

    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run",
        _fake_uv_tool_run(captured, side_effect=_write_build_path),
    )
    monkeypatch.setattr(cli_mod, "_compose_expr", _must_not_call("_compose_expr"))

    def spy_stage(bundle, build_path):
        captured["merge_build_path"] = build_path
        captured["merge_bundle"] = bundle

    def spy_add(self, build_path, sync=True, aliases=(), exist_ok=False):
        captured["add_build_path"] = build_path
        captured["add_sync"] = sync
        captured["add_aliases"] = aliases
        return MagicMock(name="catalog_entry")

    monkeypatch.setattr(cli_mod, "_stage_bundle_into_build", spy_stage)
    monkeypatch.setattr(Catalog, "add", spy_add)

    catalog_path, _, _ = catalog_with_source_and_transform
    bare = CliRunner()
    result = bare.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "-a", "outer-alias"],
    )
    assert result.exit_code == 0, result.output

    args = captured["args"]
    assert "xorq" in args
    assert "catalog" in args
    assert "compose" in args
    assert "src" in args and "trn" in args
    assert "--use-this-venv" in args
    assert "--emit-build-path-to" in args
    assert "--alias" not in args and "-a" not in args
    assert captured["merge_build_path"] == pre_built
    assert captured["merge_bundle"] is not None
    assert len(captured["merge_bundle"].wheel_paths) > 0
    assert captured["add_build_path"] == pre_built
    assert captured["add_sync"] is True
    assert captured["add_aliases"] == ("outer-alias",)


def test_catalog_compose_no_sync(
    catalog_with_source_and_transform, monkeypatch, tmp_path
):
    """--no-sync must propagate sync=False to catalog.add."""
    pre_built = tmp_path / "fake-build"
    pre_built.mkdir()
    (pre_built / DumpFiles.expr).write_text("# placeholder\n")
    (pre_built / DumpFiles.requirements).write_text("")

    captured = {}

    def _write_build_path(*args, **kwargs):
        idx = args.index("--emit-build-path-to")
        Path(args[idx + 1]).write_text(str(pre_built))

    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run",
        _fake_uv_tool_run(captured, side_effect=_write_build_path),
    )
    monkeypatch.setattr(cli_mod, "_compose_expr", _must_not_call("_compose_expr"))

    def spy_stage(bundle, build_path):
        captured["merge_build_path"] = build_path
        captured["merge_bundle"] = bundle

    def spy_add(self, build_path, sync=True, aliases=(), exist_ok=False):
        captured["add_sync"] = sync
        return MagicMock(name="catalog_entry")

    monkeypatch.setattr(cli_mod, "_stage_bundle_into_build", spy_stage)
    monkeypatch.setattr(Catalog, "add", spy_add)

    catalog_path, _, _ = catalog_with_source_and_transform
    bare = CliRunner()
    result = bare.invoke(
        cli,
        ["--path", catalog_path, "compose", "--no-sync", "src", "trn"],
    )
    assert result.exit_code == 0, result.output
    assert captured["add_sync"] is False


def test_catalog_compose_dry_run_relays_inner_stdout(
    catalog_with_source_and_transform, monkeypatch
):
    """`compose --dry-run` under uv-reinvoke must forward `--dry-run` to the
    inner and relay its stdout verbatim. The outer must not call .expr or
    catalog.add."""

    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run",
        _fake_uv_tool_run(
            stdout="Dry run — composition plan:\n  Entries: src -> trn\n"
        ),
    )
    monkeypatch.setattr(cli_mod, "_compose_expr", _must_not_call("_compose_expr"))
    monkeypatch.setattr(Catalog, "add", _must_not_call("catalog.add"))

    catalog_path, _, _ = catalog_with_source_and_transform
    bare = CliRunner()
    result = bare.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    assert "Dry run — composition plan:" in result.output
    assert "src -> trn" in result.output


def test_catalog_compose_outer_unknown_entry_fails_before_uv(
    catalog_with_source_and_transform, monkeypatch
):
    """`_entry_run_bundle` (called by the outer before spawning) must fail
    cleanly when an entry is unknown — never reaches uv_tool_run."""

    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run", _must_not_call("uv_tool_run")
    )

    catalog_path, _, _ = catalog_with_source_and_transform
    bare = CliRunner()
    result = bare.invoke(
        cli,
        ["--path", catalog_path, "compose", "no-such-entry"],
    )
    assert result.exit_code != 0
    assert "not found" in result.output


def test_catalog_compose_emit_build_path_to_short_circuits(
    catalog_with_source_and_transform, monkeypatch, tmp_path
):
    """With `--use-this-venv --emit-build-path-to <file>` (the flags the
    outer passes when spawning the inner), compose must run _compose_expr +
    build_expr, write the build_path to the file, and exit before
    _stage_bundle_into_build / catalog.add fire."""
    pre_built = tmp_path / "inner-build"
    pre_built.mkdir()
    out_path = tmp_path / "build-path-out.txt"

    monkeypatch.setattr(
        "xorq.ibis_yaml.compiler.build_expr",
        lambda expr, **kw: pre_built,
    )

    monkeypatch.setattr(
        cli_mod, "_stage_bundle_into_build", _must_not_call("_stage_bundle_into_build")
    )
    monkeypatch.setattr(Catalog, "add", _must_not_call("catalog.add"))

    catalog_path, _, _ = catalog_with_source_and_transform
    bare = CliRunner()
    result = bare.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "compose",
            "src",
            "trn",
            "--use-this-venv",
            "--emit-build-path-to",
            str(out_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_path.read_text() == str(pre_built)


@pytest.mark.slow(level=1)
@pytest.mark.installs_entry_wheel
@git_storage_only
def test_catalog_compose_uv_path_end_to_end(
    catalog_with_source_and_transform, tmp_path
):
    """Full pipeline: outer spawns inner under `uv tool run`, inner builds
    + emits build_path, outer merges + adds. Slow because uv resolves and
    installs the entries' pinned env."""
    catalog_path, _, _ = catalog_with_source_and_transform
    result = subprocess.run(
        [
            "xorq",
            "catalog",
            "--path",
            catalog_path,
            "compose",
            "src",
            "trn",
            "-a",
            "e2e-composed",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    assert catalog.catalog_yaml.contains_alias("e2e-composed")


# --- catalog join / union commands ---


def test_catalog_join_command(
    runner: CliRunner, catalog_with_two_sources: tuple[str, str, str]
) -> None:
    catalog_path, left_name, right_name = catalog_with_two_sources
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "join",
            left_name,
            right_name,
            "--on",
            "user_id",
            "-a",
            "joined",
        ],
    )
    assert result.exit_code == 0, result.output
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    assert catalog.catalog_yaml.contains_alias("joined")


def test_catalog_join_command_requires_two_arguments(
    runner: CliRunner, catalog_with_two_sources: tuple[str, str, str]
) -> None:
    catalog_path, left_name, _ = catalog_with_two_sources
    result = runner.invoke(cli, ["--path", catalog_path, "join", left_name])
    assert result.exit_code != 0


def test_catalog_join_command_run_roundtrip(
    runner: CliRunner, catalog_with_two_sources: tuple[str, str, str]
) -> None:
    catalog_path, left_name, right_name = catalog_with_two_sources
    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "join",
            left_name,
            right_name,
            "--on",
            "user_id",
            "-a",
            "joined",
        ],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        cli, ["--path", catalog_path, "run", "joined", "-o", "-", "-f", "csv"]
    )
    assert result.exit_code == 0, result.output
    assert "amount" in result.output
    assert "name" in result.output


def test_catalog_join_command_rebinds_same_profile_file_backed_entries(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    """Two entries reading the *same* file via *separate* `xo.duckdb.connect()`
    calls: `CatalogEntry.load_expr()` always constructs a fresh connection
    per call, so this used to always fail regardless of the data being
    identical -- now fixed by --rebind-backends (on by default)."""
    pq_path = tmp_path / "shared.parquet"
    pd.DataFrame({"id": [1, 2, 3], "a": ["x", "y", "z"]}).to_parquet(pq_path)

    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    left = deferred_read_parquet(pq_path, xo.duckdb.connect(), table_name="t")
    right = deferred_read_parquet(pq_path, xo.duckdb.connect(), table_name="t").rename(
        b="a"
    )
    catalog.add(left, aliases=("left-src",))
    catalog.add(right, aliases=("right-src",))

    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "join",
            "left-src",
            "right-src",
            "--on",
            "id",
            "-a",
            "joined-file-backed",
        ],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "joined-file-backed", "-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output
    assert "a" in result.output
    assert "b" in result.output


def test_catalog_join_command_rebinds_into_backend_entry(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    """One entry reads a file directly on the xorq hub (`xo.connect()`); the
    other reads it via duckdb and `.into_backend()`s onto a *separate*
    `xo.connect()` instance -- same profile as the first entry's hub, but a
    distinct connection object once each entry is loaded independently.
    `.into_backend()` is lazy (no registration until execution), so this is
    exactly as rebind-eligible as two plain same-profile reads."""
    pq_path = tmp_path / "shared.parquet"
    pd.DataFrame({"id": [1, 2, 3], "a": ["x", "y", "z"]}).to_parquet(pq_path)

    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    left = deferred_read_parquet(pq_path, xo.connect(), table_name="t")
    right = (
        deferred_read_parquet(pq_path, xo.duckdb.connect(), table_name="t")
        .rename(b="a")
        .into_backend(xo.connect(), name="t_remote")
    )
    catalog.add(left, aliases=("hub-left",))
    catalog.add(right, aliases=("into-backend-right",))

    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "join",
            "hub-left",
            "into-backend-right",
            "--on",
            "id",
            "-a",
            "joined-into-backend",
        ],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "joined-into-backend", "-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output
    assert "a" in result.output
    assert "b" in result.output


@pytest.mark.parametrize(
    "left_name,right_name",
    [
        pytest.param("duckdb-into-df", "df-into-df", id="duckdb-left"),
        pytest.param("df-into-df", "duckdb-into-df", id="df-left"),
    ],
)
def test_catalog_join_command_into_backend_mixed_source_backends(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    left_name: str,
    right_name: str,
) -> None:
    """Both entries end up on the xorq hub via `.into_backend()`, but read
    from *different* source backends first (one duckdb, one already
    xorq-datafusion) -- and check both argument orderings, since the
    rebind/merge logic must not care which side is "left"/"right"."""
    pq_a = tmp_path / "a.parquet"
    pq_b = tmp_path / "b.parquet"
    pd.DataFrame({"id": [1, 2, 3], "x": ["x1", "x2", "x3"]}).to_parquet(pq_a)
    pd.DataFrame({"id": [1, 2, 3], "y": ["y1", "y2", "y3"]}).to_parquet(pq_b)

    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    duckdb_into_df = deferred_read_parquet(
        pq_a, xo.duckdb.connect(), table_name="a"
    ).into_backend(xo.connect(), name="a_remote")
    df_into_df = deferred_read_parquet(pq_b, xo.connect(), table_name="b").into_backend(
        xo.connect(), name="b_remote"
    )
    catalog.add(duckdb_into_df, aliases=("duckdb-into-df",))
    catalog.add(df_into_df, aliases=("df-into-df",))

    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "join",
            left_name,
            right_name,
            "--on",
            "id",
            "-a",
            f"joined-{left_name}-{right_name}",
        ],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "run",
            f"joined-{left_name}-{right_name}",
            "-o",
            "-",
            "-f",
            "csv",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "x1" in result.output and "y1" in result.output
    assert "x2" in result.output and "y2" in result.output
    assert "x3" in result.output and "y3" in result.output


def test_catalog_union_command(runner: CliRunner, catalog_path: str) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    jan = xo.memtable({"user_id": [1, 2], "amount": [10.0, 20.0]}, name="jan_source")
    feb = xo.memtable({"user_id": [3, 4], "amount": [30.0, 40.0]}, name="feb_source")
    catalog.add(jan, aliases=("jan",))
    catalog.add(feb, aliases=("feb",))

    result = runner.invoke(
        cli, ["--path", catalog_path, "union", "jan", "feb", "-a", "q1"]
    )
    assert result.exit_code == 0, result.output
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    assert catalog.catalog_yaml.contains_alias("q1")


def test_catalog_union_command_requires_two_entries(
    runner: CliRunner, catalog_path: str
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    jan = xo.memtable({"user_id": [1, 2], "amount": [10.0, 20.0]}, name="jan_source")
    catalog.add(jan, aliases=("jan",))

    result = runner.invoke(cli, ["--path", catalog_path, "union", "jan"])
    assert result.exit_code != 0


def test_catalog_union_command_schema_mismatch(
    runner: CliRunner, catalog_with_two_sources: tuple[str, str, str]
) -> None:
    """left/right sources have different schemas -- union must fail cleanly.

    A nonzero exit code alone would also pass on an uncaught exception
    escaping past click, so check that it was actually handled cleanly: a
    handled ClickException surfaces as `result.exception` being the
    `SystemExit` click raises internally, not the raw exception.
    """
    catalog_path, left_name, right_name = catalog_with_two_sources
    result = runner.invoke(
        cli, ["--path", catalog_path, "union", left_name, right_name]
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit), (
        f"expected a clean ClickException exit, got {result.exception!r}"
    )
    assert "schemas must be equal" in result.output.lower()


# --- -p on compose / join / union: saved as the parameter's default ---


@pytest.fixture
def param_entries(catalog_path: str, tmp_path: Path) -> str:
    """Two entries sharing the parameter last_week (default 9) over one file:
    shops a (week 3) and b (week 8)."""
    orders = tmp_path / "orders.parquet"
    pd.DataFrame({"shop": ["a", "b"], "week": [3, 8]}).to_parquet(orders)
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = deferred_read_parquet(orders, xo.connect(), table_name="orders")
    last_week = xo.param("last_week", "int64", default=9)
    catalog.add(t.filter(t.week <= last_week), aliases=("recent",))
    catalog.add(t.filter(t.week <= last_week, t.week > 0), aliases=("early",))
    return catalog_path


_PARAM_COMMANDS = {
    "compose": ("compose", "recent"),
    "join": ("join", "recent", "early", "--on", "shop"),
    "union": ("union", "recent", "early"),
}


def _rows(runner: CliRunner, catalog_path: str, name: str, *params: str) -> list:
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", name, *params, "-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output
    return sorted(result.stdout.splitlines()[1:])


@pytest.mark.parametrize("command", _PARAM_COMMANDS.values(), ids=_PARAM_COMMANDS)
def test_combining_with_p_saves_it_as_the_default(
    runner: CliRunner, param_entries: str, command: tuple[str, ...]
) -> None:
    catalog_path = param_entries
    for args in (
        (*command, "-a", "plain"),
        (*command, "-p", "last_week=5", "-a", "set"),
    ):
        result = runner.invoke(cli, ["--path", catalog_path, *args])
        assert result.exit_code == 0, result.output

    expected = _rows(runner, catalog_path, "plain", "-p", "last_week=5")
    assert expected != _rows(runner, catalog_path, "plain")
    assert _rows(runner, catalog_path, "set") == expected
    # Still a parameter: a run overrides the saved default either way.
    assert _rows(runner, catalog_path, "set", "-p", "last_week=9") == _rows(
        runner, catalog_path, "plain"
    )
    assert _rows(runner, catalog_path, "set", "-p", "last_week=1") == []


@pytest.mark.parametrize("command", _PARAM_COMMANDS.values(), ids=_PARAM_COMMANDS)
@pytest.mark.parametrize(
    ("param", "error"),
    (
        pytest.param("nope=1", "Unknown parameter 'nope'", id="unknown"),
        pytest.param("last_week=soon", "is not a valid integer", id="wrong-type"),
        pytest.param("last_week", "Expected key=value", id="no-value"),
    ),
)
def test_combining_refuses_a_bad_p_and_catalogs_nothing(
    runner: CliRunner,
    param_entries: str,
    command: tuple[str, ...],
    param: str,
    error: str,
) -> None:
    catalog_path = param_entries
    before = set(Catalog.from_kwargs(path=catalog_path, init=False).list())
    result = runner.invoke(
        cli, ["--path", catalog_path, *command, "-p", param, "-a", "bad"]
    )
    assert result.exit_code == 2, result.output
    assert error in result.output
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    assert set(catalog.list()) == before
    assert not catalog.catalog_yaml.contains_alias("bad")


_RENAME_EARLY = ("--rename-params", "early,last_week,cap")


@pytest.mark.parametrize(
    "command",
    (
        pytest.param(_PARAM_COMMANDS["join"], id="join"),
        pytest.param(_PARAM_COMMANDS["union"], id="union"),
    ),
)
def test_join_and_union_rename_a_parameter_on_one_entry(
    runner: CliRunner, param_entries: str, command: tuple[str, ...]
) -> None:
    catalog_path = param_entries
    result = runner.invoke(
        cli, ["--path", catalog_path, *command, *_RENAME_EARLY, "-a", "renamed"]
    )
    assert result.exit_code == 0, result.output
    # Both names are parameters of the saved entry, each moving the result
    # on its own (a run refuses a name the entry does not declare).
    default = _rows(runner, catalog_path, "renamed")
    assert _rows(runner, catalog_path, "renamed", "-p", "cap=9") == default
    for param in ("cap=1", "last_week=1"):
        assert _rows(runner, catalog_path, "renamed", "-p", param) != default


def test_union_renamed_parameter_takes_its_own_p(
    runner: CliRunner, param_entries: str
) -> None:
    """recent keeps last_week and early gets cap, so -p last_week=5 narrows
    recent to shop a while early keeps both shops."""
    catalog_path = param_entries
    for args in (
        ("union", "recent", "early", "-p", "last_week=5", "-a", "shared"),
        ("union", "recent", "early", *_RENAME_EARLY, "-p", "last_week=5")
        + ("-a", "apart"),
    ):
        result = runner.invoke(cli, ["--path", catalog_path, *args])
        assert result.exit_code == 0, result.output

    assert _rows(runner, catalog_path, "shared") == ['"a",3', '"a",3']
    assert _rows(runner, catalog_path, "apart") == ['"a",3', '"a",3', '"b",8']


@pytest.mark.parametrize(
    "command",
    (
        pytest.param(_PARAM_COMMANDS["join"], id="join"),
        pytest.param(_PARAM_COMMANDS["union"], id="union"),
    ),
)
def test_join_and_union_refuse_renames_for_an_entry_not_given(
    runner: CliRunner, param_entries: str, command: tuple[str, ...]
) -> None:
    catalog_path = param_entries
    before = set(Catalog.from_kwargs(path=catalog_path, init=False).list())
    result = runner.invoke(
        cli,
        ["--path", catalog_path, *command, "--rename-params", "elsewhere,a,b"],
    )
    assert result.exit_code == 2, result.output
    assert "Unknown entry name(s) in --rename-params: elsewhere" in result.output
    assert set(Catalog.from_kwargs(path=catalog_path, init=False).list()) == before


def test_compose_p_settles_two_defaults_of_one_name(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    """Two entries declaring last_week with different defaults: -p gives the
    name one default, so the composition binds."""
    orders = tmp_path / "orders.parquet"
    pd.DataFrame({"shop": ["a", "b"], "week": [3, 8]}).to_parquet(orders)
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = deferred_read_parquet(orders, xo.connect(), table_name="orders")
    catalog.add(
        t.filter(t.week <= xo.param("last_week", "int64", default=9)),
        aliases=("src",),
    )
    u = xo.table(t.schema(), name="u")
    catalog.add(
        u.filter(u.week <= xo.param("last_week", "int64", default=1)),
        aliases=("trn",),
    )

    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "-p", "last_week=5"]
        + ["-a", "both"],
    )
    assert result.exit_code == 0, result.output
    assert _rows(runner, catalog_path, "both") == ['"a",3']


@pytest.mark.parametrize(
    ("dtype", "value", "expected"),
    (
        pytest.param("date", "2024-02-01", ['"a",2024-01-01'], id="date"),
        pytest.param(
            "timestamp",
            "2024-02-01 00:00:00",
            ['"a",2024-01-01 00:00:00.000000000'],
            id="timestamp",
        ),
    ),
)
def test_compose_p_saves_a_temporal_default(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    dtype: str,
    value: str,
    expected: list,
) -> None:
    """The entry's metadata holds the default as its iso string, as
    expr.yaml does; the loaded parameter is a date or timestamp again."""
    orders = tmp_path / "orders.parquet"
    days = pd.to_datetime(["2024-01-01", "2024-03-01"])
    pd.DataFrame(
        {"shop": ["a", "b"], "d": days.date if dtype == "date" else days}
    ).to_parquet(orders)
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = deferred_read_parquet(orders, xo.connect(), table_name="orders")
    catalog.add(t.filter(t.d <= xo.param("d", dtype)), aliases=("upto",))

    result = runner.invoke(
        cli,
        ["--path", catalog_path, "compose", "upto", "-p", f"d={value}", "-a", "set"],
    )
    assert result.exit_code == 0, result.output
    assert _rows(runner, catalog_path, "set") == expected
    assert len(_rows(runner, catalog_path, "set", "-p", "d=2024-04-01")) == 2


def test_compose_p_refuses_a_value_its_dtype_cannot_hold(
    runner: CliRunner, catalog_path: str
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = xo.memtable({"n": [1, 2]}, name="t")
    catalog.add(t.filter(t.n <= xo.param("cap", "int8", default=1)), aliases=("small",))

    result = runner.invoke(
        cli, ["--path", catalog_path, "compose", "small", "-p", "cap=1000"]
    )
    assert result.exit_code == 2, result.output
    assert "not compatible with dtype int8" in result.output


def test_join_p_names_a_parameter_declared_with_two_dtypes(
    runner: CliRunner, param_entries: str, tmp_path: Path
) -> None:
    catalog_path = param_entries
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = deferred_read_parquet(
        tmp_path / "orders.parquet", xo.connect(), table_name="orders"
    )
    catalog.add(
        t.filter(t.shop != xo.param("last_week", "string", default="z")),
        aliases=("tags",),
    )

    result = runner.invoke(
        cli,
        ["--path", catalog_path, "join", "recent", "tags", "--on", "shop"]
        + ["-p", "last_week=5"],
    )
    assert result.exit_code == 2, result.output
    assert "Parameter label 'last_week' used with conflicting dtypes" in result.output


def test_catalog_compose_forwards_p_to_the_inner_compose(
    catalog_with_source_and_transform, monkeypatch, tmp_path
):
    pre_built = tmp_path / "fake-build"
    pre_built.mkdir()
    (pre_built / DumpFiles.expr).write_text("# placeholder\n")
    (pre_built / DumpFiles.requirements).write_text("")
    captured = {}

    def _write_build_path(*args, **kwargs):
        idx = args.index("--emit-build-path-to")
        Path(args[idx + 1]).write_text(str(pre_built))

    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run",
        _fake_uv_tool_run(captured, side_effect=_write_build_path),
    )
    monkeypatch.setattr(cli_mod, "_stage_bundle_into_build", lambda *_: None)
    monkeypatch.setattr(Catalog, "add", lambda *_, **__: MagicMock())

    catalog_path, _, _ = catalog_with_source_and_transform
    result = CliRunner().invoke(
        cli,
        ["--path", catalog_path, "compose", "src", "trn", "-p", "a=1", "-p", "b=2"],
    )
    assert result.exit_code == 0, result.output
    args = captured["args"]
    assert [args[i + 1] for i, a in enumerate(args) if a == "--params"] == [
        "a=1",
        "b=2",
    ]


def test_join_or_union_bundle_ignore_mismatch_skips_requirements_check(
    catalog_with_source_and_transform: tuple[str, str, str],
) -> None:
    catalog_path, _, _ = catalog_with_source_and_transform
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    with patch.object(cli_mod, "_assert_requirements_identical") as mock_assert:
        with _entry_run_bundle(catalog, ("src", "trn"), ignore_mismatch=True):
            pass
        mock_assert.assert_not_called()


def test_join_or_union_bundle_default_calls_requirements_check(
    catalog_with_source_and_transform: tuple[str, str, str],
) -> None:
    catalog_path, _, _ = catalog_with_source_and_transform
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    with patch.object(cli_mod, "_assert_requirements_identical") as mock_assert:
        with _entry_run_bundle(catalog, ("src", "trn")):
            pass
        mock_assert.assert_called_once()


def test_join_or_union_bundle_python_minor_mismatch_raises_by_default(
    catalog_with_source_and_transform: tuple[str, str, str],
) -> None:
    catalog_path, _, _ = catalog_with_source_and_transform
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    with patch(
        "xorq.ibis_yaml.packager._python_minor_from_metadata_text",
        side_effect=["3.10", "3.11"],
    ):
        with pytest.raises(click.ClickException, match="different Python minors"):
            with _entry_run_bundle(catalog, ("src", "trn")):
                pass


def test_join_or_union_bundle_ignore_mismatch_warns_on_python_minor_mismatch(
    catalog_with_source_and_transform: tuple[str, str, str],
) -> None:
    """With ignore_mismatch=True, a Python-minor mismatch downgrades to a
    WARNING and the bundle is built under the *first* entry's pin."""
    catalog_path, _, _ = catalog_with_source_and_transform
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    with patch(
        "xorq.ibis_yaml.packager._python_minor_from_metadata_text",
        side_effect=["3.10", "3.11"],
    ):
        with _entry_run_bundle(catalog, ("src", "trn"), ignore_mismatch=True) as bundle:
            pass
    assert bundle.python_version == "3.10"


def test_join_or_union_bundle_ignore_mismatch_skips_unpinned_first_entry(
    catalog_with_source_and_transform: tuple[str, str, str],
) -> None:
    """When the *first* entry is unpinned but later entries disagree, the
    fallback must pick a real pin (not `None`) and name an entry that
    actually has one -- previously `distinct_pins = {python_pins[0][1]}`
    collapsed to `{None}` here, producing `JointBundle(python_version=None)`
    (silently dropping both recorded pins) and a warning claiming the
    unpinned entry's "environment" was used."""
    catalog_path, _, _ = catalog_with_source_and_transform
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    third = xo.memtable({"user_id": [1, 2]}, name="extra_source")
    catalog.add(third, aliases=("extra",))

    with patch(
        "xorq.ibis_yaml.packager._python_minor_from_metadata_text",
        side_effect=[None, "3.10", "3.11"],
    ):
        with _entry_run_bundle(
            catalog, ("src", "trn", "extra"), ignore_mismatch=True
        ) as bundle:
            pass
    assert bundle.python_version in {"3.10", "3.11"}


# --- _has_expr_modifications ---


class TestHasExprModifications:
    @staticmethod
    def _ctx(**overrides):
        params = {
            "fuse": True,
            "code": None,
            "limit": None,
            "raw_params": (),
            "raw_rename_params": (),
        }
        params.update(overrides)
        return SimpleNamespace(params=params)

    def test_defaults_no_modifications(self):
        assert _has_expr_modifications(self._ctx()) is False

    def test_no_fuse(self):
        assert _has_expr_modifications(self._ctx(fuse=False)) is True

    def test_code_set(self):
        assert _has_expr_modifications(self._ctx(code="source.limit(1)")) is True

    def test_limit_nonzero(self):
        assert _has_expr_modifications(self._ctx(limit=10)) is True

    def test_limit_zero(self):
        assert _has_expr_modifications(self._ctx(limit=0)) is True

    def test_raw_params_set(self):
        assert _has_expr_modifications(self._ctx(raw_params=("k=v",))) is True

    def test_raw_rename_params_set(self):
        assert (
            _has_expr_modifications(self._ctx(raw_rename_params=("e,old,new",))) is True
        )

    def test_empty_tuples_no_modifications(self):
        assert (
            _has_expr_modifications(self._ctx(raw_params=(), raw_rename_params=()))
            is False
        )


# --- _forward_ctx_params ---


_fwd_captured_ctx: dict = {}


@click.command("_fwd_fake")
@click.option("--name", default=None)
@click.option("--count", type=int, default=None)
@click.option("--flag/--no-flag", default=False)
@click.option("--multi", multiple=True)
@click.option("-i", "--instream", type=click.File("rb"), default="-")
@click.option("--excluded", default=None)
@click.pass_context
def _fwd_fake_cmd(ctx, **kwargs):
    _fwd_captured_ctx["ctx"] = ctx


class TestForwardCtxParams:
    @staticmethod
    def _invoke(*args, exclude=frozenset()):
        _fwd_captured_ctx.clear()
        CliRunner().invoke(_fwd_fake_cmd, list(args), standalone_mode=False)
        return _forward_ctx_params(_fwd_captured_ctx["ctx"], exclude=exclude)

    def test_defaults_produce_empty(self):
        assert self._invoke() == ()

    def test_scalar_option(self):
        result = self._invoke("--name", "foo")
        assert "--name" in result
        assert "foo" in result

    def test_int_option(self):
        result = self._invoke("--count", "42")
        idx = result.index("--count")
        assert result[idx + 1] == "42"

    def test_flag_non_default(self):
        result = self._invoke("--flag")
        assert "--flag" in result

    def test_flag_default_omitted(self):
        result = self._invoke()
        assert "--flag" not in result
        assert "--no-flag" not in result

    def test_multiple_option(self):
        result = self._invoke("--multi", "a", "--multi", "b")
        indices = [i for i, v in enumerate(result) if v == "--multi"]
        assert len(indices) == 2
        assert result[indices[0] + 1] == "a"
        assert result[indices[1] + 1] == "b"

    def test_file_stdin_not_forwarded(self):
        result = self._invoke()
        assert "-i" not in result
        assert "--instream" not in result

    def test_file_real_path_forwarded(self, tmp_path):
        f = tmp_path / "input.bin"
        f.write_bytes(b"")
        result = self._invoke("-i", str(f))
        assert "-i" in result
        assert str(f.resolve()) in result

    def test_exclude(self):
        result = self._invoke("--name", "foo", "--count", "1", exclude={"name"})
        assert "--name" not in result
        assert "--count" in result

    def test_arguments_skipped(self):
        captured = {}

        @click.command("_fwd_with_arg")
        @click.argument("pos")
        @click.option("--opt", default=None)
        @click.pass_context
        def cmd(ctx, pos, opt):
            captured["ctx"] = ctx

        CliRunner().invoke(cmd, ["myarg", "--opt", "val"], standalone_mode=False)
        result = _forward_ctx_params(captured["ctx"])
        assert "myarg" not in result
        assert "--opt" in result


@pytest.mark.parametrize(
    "args",
    (
        pytest.param(("compose", "src", "trn"), id="compose"),
        pytest.param(("join", "src", "src", "--how", "cross"), id="join"),
        pytest.param(("union", "src", "src"), id="union"),
    ),
)
def test_a_second_alias_is_refused_not_dropped(
    runner, catalog_with_source_and_transform, args
):
    """`-a` takes one alias: a second is an invalid option, not a silent
    replacement of the first."""
    catalog_path, _, _ = catalog_with_source_and_transform
    result = runner.invoke(cli, ["--path", catalog_path, *args, "-a", "a1", "-a", "a2"])
    assert result.exit_code == 2, result.output
    assert "takes one alias; got 'a1', 'a2'" in result.output
    assert not set(Catalog.from_kwargs(path=catalog_path).list_aliases()) & {
        "a1",
        "a2",
    }


@git_storage_only
def test_source_and_transform_catalog_sits_beside_catalog_path(
    catalog_path, catalog_with_source_and_transform
):
    path, source_name, transform_name = catalog_with_source_and_transform

    assert path != catalog_path
    assert {source_name, transform_name} <= set(Catalog.from_kwargs(path=path).list())


def _duckdb_read_source(tmp_path: Path, name: str, frame: pd.DataFrame) -> xo.Table:
    path = tmp_path / f"{name}.parquet"
    frame.to_parquet(path)
    return deferred_read_parquet(str(path), xo.duckdb.connect())


def _duckdb_table_source(tmp_path: Path, name: str, frame: pd.DataFrame) -> xo.Table:
    con = xo.duckdb.connect()
    con.create_table(name, frame)
    return con.table(name)


@pytest.fixture(
    params=(_duckdb_read_source, _duckdb_table_source), ids=("read", "table")
)
def duckdb_con_cache_join(
    request: pytest.FixtureRequest, catalog: Catalog, tmp_path: Path
) -> str:
    """w4c7's scenario: two in-memory duckdb entries (deferred reads, or
    tables) loaded through one ``con_cache``, joined, and cataloged as
    ``j_cc``."""
    for name, v in (("a", 100), ("b", -1)):
        source = request.param(tmp_path, name, pd.DataFrame({"id": [1], "v": [v]}))
        catalog.add(source, aliases=(name,))
    con_cache = {}
    left, right = (catalog.load(name, con_cache=con_cache) for name in ("a", "b"))
    catalog.add(left.join(right.rename(w="v"), "id"), aliases=("j_cc",))
    return str(catalog.repo_path)


@pytest.mark.filterwarnings("ignore::xorq.ibis_yaml.compiler.ConCacheDuckDBWarning")
@pytest.mark.parametrize(
    "command",
    (("run",), ("run", "--no-fuse"), ("run-cached",)),
    ids=("run", "run-no-fuse", "run-cached"),
)
def test_run_duckdb_con_cache_join(runner, duckdb_con_cache_join, tmp_path, command):
    """w4c7: the duckdb loads do not share a connection, so no remote stream is
    cut by another statement on its connection, and every run path returns the
    joined row."""
    verb, *flags = command
    cache_flags = (
        ("--cache-dir", str(tmp_path / "cache")) if verb == "run-cached" else ()
    )
    result = runner.invoke(
        cli,
        [
            "--path",
            duckdb_con_cache_join,
            verb,
            "j_cc",
            *flags,
            *cache_flags,
            "-o",
            "-",
            "-f",
            "csv",
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-2:] == ['"id","v","w"', "1,100,-1"]
