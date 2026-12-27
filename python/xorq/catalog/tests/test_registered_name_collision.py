"""Catalog sources that share a registered table name but not content.

Unfused, each loaded source executes at its own boundary, so the names never
meet. Fusing a composition inlines the sources into one boundary, where the
names would collide: that run must raise, never return one source's rows for
the other's (it returned 1,-1,-1 before).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

import xorq.api as xo
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli
from xorq.catalog.tests.conftest import git_storage_only
from xorq.common.exceptions import RegisteredNameCollisionError
from xorq.common.utils.defer_utils import deferred_read_parquet


pytestmark = git_storage_only


@pytest.fixture(autouse=True)
def _cwd_in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _connect_xorq(tmp_path: Path):
    return xo.connect()


def _connect_duckdb(tmp_path: Path):
    # resolved inside the test: collection must not import duckdb, an optional
    # dependency, and its cases skip where it is not installed
    pytest.importorskip("duckdb")
    return xo.duckdb.connect()


def _connect_file_duckdb(tmp_path: Path):
    # con_cache does not share an unnamed in-memory duckdb connection, so
    # same-named in-memory sources never meet; a file-backed one is shared
    pytest.importorskip("duckdb")
    return xo.duckdb.connect(str(tmp_path / "shared.duckdb"))


def _frame(value: int) -> pd.DataFrame:
    return pd.DataFrame({"id": [1], "v": [value]})


def _memtable_sources(tmp_path: Path, names: tuple[str, str]):
    return tuple(
        xo.memtable(_frame(value), name=name) for value, name in zip((100, -1), names)
    )


def _read_sources(connect):
    def make(tmp_path: Path, names: tuple[str, str]):
        paths = tuple(tmp_path / f"{label}.parquet" for label in ("a", "b"))
        for path, value in zip(paths, (100, -1)):
            _frame(value).to_parquet(path)
        con = connect(tmp_path)
        return tuple(
            deferred_read_parquet(str(path), con, table_name=name)
            for path, name in zip(paths, names)
        )

    return make


SOURCES = (
    pytest.param(_memtable_sources, id="memtable"),
    pytest.param(_read_sources(_connect_xorq), id="read-xorq-datafusion"),
    pytest.param(_read_sources(_connect_file_duckdb), id="read-duckdb-file"),
)


def _add_joined(
    catalog_path: str, tmp_path: Path, make_sources, names=("t", "t")
) -> Catalog:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    for alias, source in zip(("a", "b"), make_sources(tmp_path, names)):
        catalog.add(source, aliases=(alias,))
    con_cache = {}
    joined = catalog.load("a", con_cache=con_cache).join(
        catalog.load("b", con_cache=con_cache).rename(w="v"), "id"
    )
    catalog.add(joined, aliases=("joined",))
    return catalog


def _run(runner: CliRunner, catalog_path: str, *args: str):
    return runner.invoke(
        cli, ["--path", catalog_path, *args, "joined", "-o", "-", "-f", "csv"]
    )


def _rows(output: str) -> list[str]:
    return sorted(output.strip().splitlines()[1:])


@pytest.mark.parametrize("make_sources", SOURCES)
def test_fused_composition_of_same_named_sources_raises(
    catalog_path, tmp_path, make_sources
):
    catalog = _add_joined(catalog_path, tmp_path, make_sources)
    joined = catalog.load("joined")

    with pytest.raises(RegisteredNameCollisionError, match="'t'"):
        joined.ls.fused.execute()


@pytest.mark.parametrize("make_sources", SOURCES)
@pytest.mark.parametrize(
    "command",
    (pytest.param(("run",), id="run"), pytest.param(("run-cached",), id="run-cached")),
)
def test_cli_fused_run_of_same_named_sources_raises(
    runner, catalog_path, tmp_path, make_sources, command
):
    _add_joined(catalog_path, tmp_path, make_sources)
    cache_dir = tmp_path / "cache"

    result = _run(runner, catalog_path, *command, "--cache-dir", str(cache_dir))

    assert result.exit_code != 0
    assert "2 different tables are registered under the name 't'" in result.output
    assert "1,-1,-1" not in result.output
    # nothing was persisted for a run that refused
    assert not any(cache_dir.rglob("*.parquet"))


@pytest.mark.parametrize("make_sources", SOURCES[:2])
def test_cli_no_fuse_run_of_same_named_sources_returns_right_rows(
    runner, catalog_path, tmp_path, make_sources
):
    # unfused, each source runs at its own boundary: the names never meet
    _add_joined(catalog_path, tmp_path, make_sources)

    result = _run(runner, catalog_path, "run", "--no-fuse")

    assert result.exit_code == 0, result.output
    assert _rows(result.output) == ["1,100,-1"]


def test_cli_no_fuse_run_of_same_named_duckdb_sources_refuses_on_stream(
    runner, catalog_path, tmp_path
):
    # unfused on one shared (file-backed) duckdb connection the sources stream
    # concurrently, which duckdb refuses; what matters here is no wrong rows
    _add_joined(catalog_path, tmp_path, _read_sources(_connect_file_duckdb))

    result = _run(runner, catalog_path, "run", "--no-fuse")

    assert result.exit_code != 0
    assert "DuckDB streams one result per connection" in result.output
    assert "1,-1,-1" not in result.output


@pytest.mark.parametrize("make_sources", SOURCES)
def test_cli_fused_run_of_distinct_named_sources_returns_right_rows(
    runner, catalog_path, tmp_path, make_sources
):
    _add_joined(catalog_path, tmp_path, make_sources, names=("ta", "tb"))

    result = _run(runner, catalog_path, "run")

    assert result.exit_code == 0, result.output
    assert _rows(result.output) == ["1,100,-1"]


@pytest.mark.filterwarnings("ignore::xorq.ibis_yaml.compiler.ConCacheDuckDBWarning")
@pytest.mark.parametrize(
    "command",
    (
        pytest.param(("run",), id="run"),
        pytest.param(("run", "--no-fuse"), id="run-no-fuse"),
        pytest.param(("run-cached",), id="run-cached"),
    ),
)
def test_cli_run_of_same_named_in_memory_duckdb_sources_returns_right_rows(
    runner, catalog_path, tmp_path, command
):
    # each in-memory duckdb load gets its own connection, so the names never
    # meet on one connection, fused or not
    _add_joined(catalog_path, tmp_path, _read_sources(_connect_duckdb))

    result = _run(
        runner, catalog_path, *command, "--cache-dir", str(tmp_path / "cache")
    )

    assert result.exit_code == 0, result.output
    assert _rows(result.output) == ["1,100,-1"]
