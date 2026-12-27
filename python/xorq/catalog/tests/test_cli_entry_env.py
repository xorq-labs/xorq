"""`catalog pin`, `unpin` and `rebase` run in the entry's own environment.

Without --use-this-venv each reruns itself through `uv tool run` on the
entry's recorded Python minor, wheels and requirements, and exits with that
run's code. The rerun is marked by XORQ_USE_THIS_VENV rather than the flag, so
an entry built by an older Xorq, whose pin/unpin/rebase lack the flag, still
runs the command in-process there.
"""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import click
import pytest
from click.testing import CliRunner

import xorq.api as xo
from xorq.caching import ParquetCache
from xorq.catalog import catalog as catalog_mod
from xorq.catalog import cli as cli_mod
from xorq.catalog.catalog import Catalog, _ensure_wheel_artifacts
from xorq.catalog.cli import USE_THIS_VENV_ENVVAR, cli
from xorq.catalog.tests.conftest import alias_target_hash, git_storage_only
from xorq.catalog.zip_utils import bundle_members


COMMANDS = ("pin", "unpin", "rebase")


def _add_cached_entry(catalog: Catalog) -> str:
    con = xo.connect()
    t = xo.memtable({"a": [1, 2, 3]}, name="t")
    expr = t.filter(t.a > 1).cache(cache=ParquetCache.from_kwargs(source=con))
    return catalog.add(expr, sync=False).name


def _fake_uv_tool_run(
    captured: dict, returncode: int = 0, stdout: str = ""
) -> Callable[..., SimpleNamespace]:
    def fake(*args: str, **kwargs: Any) -> SimpleNamespace:
        captured["args"] = args
        captured["kwargs"] = kwargs
        captured_stdout = stdout if kwargs.get("capture_stdout") else None
        return SimpleNamespace(
            returncode=returncode, stdout=captured_stdout, stderr=None
        )

    return fake


def _must_not_call(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("uv_tool_run must not be called")


@pytest.fixture
def bare_runner(monkeypatch: pytest.MonkeyPatch) -> CliRunner:
    """A runner that injects nothing, with no inherited XORQ_USE_THIS_VENV."""
    monkeypatch.delenv(USE_THIS_VENV_ENVVAR, raising=False)
    return CliRunner()


@pytest.mark.parametrize("command", COMMANDS)
def test_reruns_in_entry_env(
    command: str,
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _add_cached_entry(catalog)
    captured: dict = {}
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run", _fake_uv_tool_run(captured)
    )

    result = bare_runner.invoke(
        cli, ["--path", catalog_path, command, name, "--no-sync"]
    )

    assert result.exit_code == 0, result.output
    args, kwargs = captured["args"], captured["kwargs"]
    assert args[:6] == ("xorq", "catalog", "--path", catalog_path, command, name)
    assert "--no-sync" in args
    assert "--use-this-venv" not in args
    assert kwargs["env_overrides"] == ((USE_THIS_VENV_ENVVAR, "1"),)
    assert kwargs["python_version"] == "=={}.{}.*".format(*sys.version_info[:2])
    assert kwargs["with_"]
    assert kwargs["with_requirements"] is not None
    assert kwargs["check"] is False
    assert kwargs["capture_output"] is False


@pytest.mark.parametrize("command", COMMANDS)
def test_rerun_exit_code_passes_through(
    command: str,
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _add_cached_entry(catalog)
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run", _fake_uv_tool_run({}, returncode=4)
    )

    result = bare_runner.invoke(
        cli, ["--path", catalog_path, command, name, "--no-sync"]
    )

    assert result.exit_code == 4, result.output


def test_rebase_forwards_multi_value_options(
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _add_cached_entry(catalog)
    captured: dict = {}
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run", _fake_uv_tool_run(captured)
    )

    result = bare_runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "rebase",
            name,
            "--no-sync",
            "--dry-run",
            "--json",
            "--rename",
            "t",
            "a",
            "b",
            "--swap",
            "t",
            "u",
        ],
    )

    assert result.exit_code == 0, result.output
    args = " ".join(captured["args"])
    assert "--rename t a b" in args
    assert "--swap t u" in args
    assert "--dry-run" in args
    assert "--json" in args


def test_rebase_usage_error_is_not_rerun(
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bad option combination is refused before any environment is built."""
    name = _add_cached_entry(catalog)
    monkeypatch.setattr("xorq.ibis_yaml.packager.uv_tool_run", _must_not_call)

    result = bare_runner.invoke(
        cli,
        ["--path", catalog_path, "rebase", name, "--dry-run", "--no-add"],
    )

    assert result.exit_code == 2, result.output


@pytest.mark.parametrize(
    "how",
    (
        pytest.param("flag", id="flag"),
        pytest.param("envvar", id="envvar"),
    ),
)
def test_pin_in_this_venv_runs_in_process(
    how: str,
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    name = _add_cached_entry(catalog)
    monkeypatch.setattr("xorq.ibis_yaml.packager.uv_tool_run", _must_not_call)
    args = [
        "--path",
        catalog_path,
        "pin",
        name,
        "-e",
        "--cache-dir",
        str(tmp_path / "cache"),
        "--no-sync",
    ]
    match how:
        case "flag":
            args.append("--use-this-venv")
        case "envvar":
            monkeypatch.setenv(USE_THIS_VENV_ENVVAR, "1")

    result = bare_runner.invoke(cli, args)

    assert result.exit_code == 0, result.output
    assert len(Catalog.from_kwargs(path=catalog_path, init=False).list()) == 2


def _entry_bundle(catalog_path: str, name: str) -> tuple[tuple[bytes, ...], bytes]:
    """The wheels and requirements.txt entry ``name`` carries, as bytes."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    with zipfile.ZipFile(catalog.get_catalog_entry(name).catalog_path) as zf:
        wheels, requirements, _ = bundle_members(zf)
        assert wheels and requirements is not None
        return tuple(sorted(map(zf.read, wheels))), zf.read(requirements)


def test_pin_and_unpin_outside_a_project_keep_the_entry_bundle(
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """In-process, as the rerun runs them, from a directory with no
    pyproject.toml: the new entry carries the source entry's own wheels and
    requirements rather than a build of the cwd's project."""
    name = _add_cached_entry(catalog)
    bundle = _entry_bundle(catalog_path, name)
    # The real one, which builds from the cwd's project whatever the build
    # lacks; `_entry_wheel` stands a copier in for it.
    monkeypatch.setattr(catalog_mod, "_ensure_wheel_artifacts", _ensure_wheel_artifacts)
    cwd = tmp_path / "no-project"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr("xorq.ibis_yaml.packager.uv_tool_run", _must_not_call)
    common = ["--cache-dir", str(tmp_path / "cache"), "--no-sync", "--use-this-venv"]

    pinned = bare_runner.invoke(
        cli, ["--path", catalog_path, "pin", name, "-e", *common]
    )
    assert pinned.exit_code == 0, pinned.output
    pinned_name = pinned.stdout.strip().splitlines()[-1]
    unpinned = bare_runner.invoke(
        cli, ["--path", catalog_path, "unpin", pinned_name, *common]
    )
    assert unpinned.exit_code == 0, unpinned.output
    unpinned_name = unpinned.stdout.strip().splitlines()[-1]

    assert pinned_name != name
    assert _entry_bundle(catalog_path, pinned_name) == bundle
    assert _entry_bundle(catalog_path, unpinned_name) == bundle


@pytest.mark.parametrize(
    "command", (pytest.param("pin", id="pin"), pytest.param("unpin", id="unpin"))
)
def test_in_process_pin_refuses_an_entry_from_another_python_minor(
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    command: str,
) -> None:
    """--use-this-venv builds the new entry here: the bundle of an entry
    recorded on another minor would not fit it, so nothing is added."""
    name = _add_cached_entry(catalog)
    monkeypatch.setattr("xorq.catalog.rebase.recorded_python_minor", lambda _: (3, 1))
    monkeypatch.setattr("xorq.ibis_yaml.packager.uv_tool_run", _must_not_call)
    before = sorted(entry.name for entry in catalog.catalog_entries)

    result = bare_runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            command,
            name,
            *(("-e",) if command == "pin" else ()),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--no-sync",
            "--use-this-venv",
        ],
    )

    assert result.exit_code == 1, result.output
    running = ".".join(map(str, sys.version_info[:2]))
    assert f"was built on Python 3.1, this is {running}" in result.output
    assert "run without --use-this-venv" in result.output
    assert sorted(entry.name for entry in catalog.catalog_entries) == before


def test_in_process_pin_stages_an_entry_recording_no_python_minor(
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An entry that records no minor is staged as before, not refused."""
    name = _add_cached_entry(catalog)
    bundle = _entry_bundle(catalog_path, name)
    monkeypatch.setattr("xorq.catalog.rebase.recorded_python_minor", lambda _: None)
    monkeypatch.setattr("xorq.ibis_yaml.packager.uv_tool_run", _must_not_call)

    result = bare_runner.invoke(
        cli,
        [
            "--path",
            catalog_path,
            "pin",
            name,
            "-e",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--no-sync",
            "--use-this-venv",
        ],
    )

    assert result.exit_code == 0, result.output
    pinned_name = result.stdout.strip().splitlines()[-1]
    assert _entry_bundle(catalog_path, pinned_name) == bundle


def test_pin_alias_round_trips_through_the_rerun(
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The forwarded command parses, and does what the outer one was asked."""
    name = _add_cached_entry(catalog)
    captured: dict = {}
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run", _fake_uv_tool_run(captured)
    )
    outer = ["pin", name, "-e", "--cache-dir", str(tmp_path / "c"), "--no-sync"]

    result = bare_runner.invoke(
        cli, ["--path", catalog_path, *outer, "--alias", "pinned"]
    )
    assert result.exit_code == 0, result.output
    (xorq, group, *inner) = captured["args"]
    assert (xorq, group) == ("xorq", "catalog")
    assert inner[inner.index("--alias") + 1] == "pinned"

    monkeypatch.setenv(USE_THIS_VENV_ENVVAR, "1")
    rerun = bare_runner.invoke(cli, inner)

    assert rerun.exit_code == 0, rerun.output
    new_name = rerun.output.strip().splitlines()[-1]
    assert new_name != name
    reloaded = Catalog.from_kwargs(path=catalog_path, init=False)
    assert alias_target_hash(reloaded, "pinned") == new_name


def test_unknown_entry_is_refused_before_the_rerun(
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("xorq.ibis_yaml.packager.uv_tool_run", _must_not_call)

    result = bare_runner.invoke(cli, ["--path", catalog_path, "pin", "nope"])

    assert result.exit_code != 0
    assert "nope" in result.output
    assert "--use-this-venv" not in result.output


@pytest.mark.parametrize(
    "command, returncode, exit_code, hinted",
    (
        pytest.param("pin", 2, 2, True, id="pin-usage-error"),
        pytest.param("unpin", 2, 2, True, id="unpin-usage-error"),
        # Rebase's own exit 2 (a source unreachable) is an outcome, no usage
        # error: it passes through unhinted.
        pytest.param("rebase", 2, 2, False, id="rebase-unreachable"),
        pytest.param("pin", -9, 137, False, id="killed"),
    ),
)
def test_rerun_exit_status(
    command: str,
    returncode: int,
    exit_code: int,
    hinted: bool,
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _add_cached_entry(catalog)
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run",
        _fake_uv_tool_run({}, returncode=returncode),
    )

    result = bare_runner.invoke(cli, ["--path", catalog_path, command, name])

    assert result.exit_code == exit_code
    assert ("--use-this-venv" in result.stderr) is hinted


@pytest.mark.parametrize(
    "returncode",
    (
        pytest.param(2, id="uv-no-interpreter"),
        pytest.param(1, id="uv-unresolvable"),
        pytest.param(-9, id="killed"),
    ),
)
def test_rebase_json_without_a_document_from_the_rerun_prints_one(
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
) -> None:
    """A rerun that printed no document reached no rebase outcome (uv could
    not build the environment, or the rerun was killed): this process prints
    one, and exits with its code, 2, whatever the rerun's was."""
    name = _add_cached_entry(catalog)
    captured: dict = {}
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run",
        _fake_uv_tool_run(captured, returncode=returncode),
    )

    result = bare_runner.invoke(
        cli, ["--path", catalog_path, "rebase", name, "--no-sync", "--json"]
    )

    assert captured["kwargs"]["capture_stdout"] is True
    document = json.loads(result.stdout)
    assert document["exit_code"] == result.exit_code == 2, result.output
    assert document["state"] == "unreachable"
    assert f"exited {returncode} without a document" in document["error"]
    assert "--use-this-venv" in document["error"]


@pytest.mark.parametrize(
    "returncode",
    (
        pytest.param(0, id="rebased"),
        pytest.param(2, id="unreachable"),
        pytest.param(4, id="conflict"),
    ),
)
def test_rebase_json_document_from_the_rerun_passes_through(
    returncode: int,
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rerun's own document, and its exit code, are rebase's outcome."""
    name = _add_cached_entry(catalog)
    document = json.dumps({"state": "x", "exit_code": returncode}) + "\n"
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run",
        _fake_uv_tool_run({}, returncode=returncode, stdout=document),
    )

    result = bare_runner.invoke(
        cli, ["--path", catalog_path, "rebase", name, "--no-sync", "--json"]
    )

    assert result.exit_code == returncode
    assert result.stdout == document


@pytest.mark.parametrize("command", COMMANDS)
def test_rerun_without_json_leaves_stdout_to_the_child(
    command: str,
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _add_cached_entry(catalog)
    captured: dict = {}
    monkeypatch.setattr(
        "xorq.ibis_yaml.packager.uv_tool_run",
        _fake_uv_tool_run(captured, returncode=2),
    )

    result = bare_runner.invoke(cli, ["--path", catalog_path, command, name])

    assert captured["kwargs"]["capture_stdout"] is False
    assert result.exit_code == 2
    assert result.stdout == ""


def _no_environment(catalog: Catalog, entries: tuple[str, ...]) -> None:
    raise click.ClickException(f"entry {entries[0]!r} has no requirements.txt")


def test_pin_without_environment_suggests_this_venv(
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _add_cached_entry(catalog)
    monkeypatch.setattr("xorq.ibis_yaml.packager.uv_tool_run", _must_not_call)
    monkeypatch.setattr(cli_mod, "_entry_run_bundle", _no_environment)

    result = bare_runner.invoke(cli, ["--path", catalog_path, "pin", name])

    assert result.exit_code == 1, result.output
    assert "has no requirements.txt; pass --use-this-venv" in result.output


def test_rebase_without_environment_runs_in_process(
    bare_runner: CliRunner,
    catalog: Catalog,
    catalog_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rebase reports an entry it cannot rerun itself, with its --json document."""
    name = _add_cached_entry(catalog)
    monkeypatch.setattr("xorq.ibis_yaml.packager.uv_tool_run", _must_not_call)
    monkeypatch.setattr(cli_mod, "_entry_run_bundle", _no_environment)

    result = bare_runner.invoke(
        cli, ["--path", catalog_path, "rebase", name, "--no-sync", "--json"]
    )

    document = json.loads(result.stdout)
    assert document["exit_code"] == result.exit_code, result.output
    assert "--use-this-venv" not in result.output


@pytest.mark.slow(level=1)
@pytest.mark.installs_entry_wheel
@git_storage_only
def test_rebase_reruns_through_uv_end_to_end(
    catalog_with_source_and_transform: tuple[str, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real rerun: `uv tool run` builds the entry's environment and rebase
    runs there, from a directory with no pyproject.toml. Slow because uv
    resolves and installs the entry's pinned env."""
    catalog_path, source, _ = catalog_with_source_and_transform
    cwd = tmp_path / "no-project"
    cwd.mkdir()
    monkeypatch.delenv(USE_THIS_VENV_ENVVAR, raising=False)

    result = subprocess.run(
        [
            "xorq",
            "catalog",
            "--path",
            catalog_path,
            "rebase",
            source,
            "--no-sync",
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=cwd,
    )

    document = json.loads(result.stdout)
    assert document["exit_code"] == result.returncode == 0, result.stderr
