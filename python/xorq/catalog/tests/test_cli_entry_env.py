"""`catalog pin`, `unpin` and `rebase` run in the entry's own environment.

Without --use-this-venv each reruns itself through `uv tool run` on the
entry's recorded Python minor, wheels and requirements, and exits with that
run's code. The rerun is marked by XORQ_USE_THIS_VENV rather than the flag, so
an entry built by an older Xorq, whose pin/unpin/rebase lack the flag, still
runs the command in-process there.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

import xorq.api as xo
from xorq.caching import ParquetCache
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import USE_THIS_VENV_ENVVAR, cli
from xorq.catalog.tests.conftest import alias_target_hash


COMMANDS = ("pin", "unpin", "rebase")


def _add_cached_entry(catalog: Catalog) -> str:
    con = xo.connect()
    t = xo.memtable({"a": [1, 2, 3]}, name="t")
    expr = t.filter(t.a > 1).cache(cache=ParquetCache.from_kwargs(source=con))
    return catalog.add(expr, sync=False).name


def _fake_uv_tool_run(
    captured: dict, returncode: int = 0
) -> Callable[..., SimpleNamespace]:
    def fake(*args: str, **kwargs: Any) -> SimpleNamespace:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode=returncode, stdout=None, stderr=None)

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
    "returncode, exit_code, hinted",
    (
        pytest.param(2, 2, True, id="usage-error"),
        pytest.param(-9, 137, False, id="killed"),
    ),
)
def test_rerun_exit_status(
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

    result = bare_runner.invoke(cli, ["--path", catalog_path, "pin", name])

    assert result.exit_code == exit_code
    assert ("--use-this-venv" in result.stderr) is hinted
