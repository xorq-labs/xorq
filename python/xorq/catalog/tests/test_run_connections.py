"""Cloning a backend for a canonical profile opens no connection.

A composed entry records one profile per upstream load, so several of its
profiles differ only in ``idx``. ``normalize_profiles`` clones each backend
whose ``idx`` is not canonical; that clone used to reconnect
(``copy`` -> ``BaseBackend.__reduce__`` -> ``Profile.get_con``). Counted on
``do_connect`` of a file-backed sqlite, the way a snowflake login would be.
Loading still connects once per profile, idx included.
"""

from __future__ import annotations

from collections import Counter
from copy import copy
from functools import reduce
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from attr import frozen
from click.testing import CliRunner, Result

import xorq.api as xo
import xorq.ibis_yaml.compiler as compiler
from xorq.backends.sqlite import Backend as SqliteBackend
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli
from xorq.vendor.ibis.backends import BaseBackend


EXPECTED_ROWS = ('"id","a","b","c"', "1,0,1,2", "2,10,11,12")


@frozen
class Layout:
    """Which database file each source table lives in, and how to run the join."""

    tables: tuple[tuple[str, str], ...]
    run_flags: tuple[str, ...] = ()


# three loads of one profile content
ONE_DB = Layout(tables=(("a", "one"), ("b", "one"), ("c", "one")))
ONE_DB_UNFUSED = Layout(tables=ONE_DB.tables, run_flags=("--no-fuse",))
# two profile contents, one of them loaded twice. Unfused: fusing puts tables
# of two databases into one query, which fails with or without this change.
TWO_DBS = Layout(
    tables=(("a", "one"), ("b", "one"), ("c", "two")), run_flags=("--no-fuse",)
)
LAYOUTS = pytest.mark.parametrize(
    "world",
    (ONE_DB, ONE_DB_UNFUSED, TWO_DBS),
    ids=("one-db", "one-db-no-fuse", "two-dbs"),
    indirect=True,
)


def reconnecting_clone(backend: BaseBackend, profile: Any) -> BaseBackend:
    """The clone before this change: ``copy`` connects, then ``.con`` is replaced."""
    cloned = copy(backend)
    cloned._profile = profile
    if hasattr(backend, "con"):
        cloned.con = backend.con
    return cloned


@pytest.fixture(autouse=True)
def _cwd_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def world(
    request: pytest.FixtureRequest, catalog: Catalog, tmp_path: Path
) -> SimpleNamespace:
    """``composed`` joins three source entries, each loaded on its own connection."""
    layout = getattr(request, "param", ONE_DB)
    paths = {name: str(tmp_path / f"{db}.sqlite") for name, db in layout.tables}
    for i, (name, path) in enumerate(paths.items()):
        seed = SqliteBackend().connect(path)
        seed.create_table(name, pd.DataFrame({"id": [1, 2], name: [i, i + 10]}))
        seed.disconnect()
    for name, path in paths.items():
        catalog.add(xo.sqlite.connect(path).table(name), aliases=(name,))
    local = xo.connect()
    joined = reduce(
        lambda left, right: left.join(right, "id"),
        (catalog.load(name, con=local) for name in paths),
    )
    return SimpleNamespace(
        catalog=catalog,
        composed=catalog.add(joined, aliases=("composed",)),
        tmp_path=tmp_path,
        run_flags=layout.run_flags,
        # database file -> how many of the entry's profiles connect to it
        loads=Counter(paths.values()),
    )


@pytest.fixture
def connects(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The database of every sqlite connection opened, in order."""
    seen = []
    do_connect = SqliteBackend.do_connect

    def counted(self, database=None, **kwargs):
        seen.append(database)
        return do_connect(self, database, **kwargs)

    monkeypatch.setattr(SqliteBackend, "do_connect", counted)
    return seen


def run_cached_args(world: SimpleNamespace, cache_dir: Path) -> tuple[str, ...]:
    return (
        "--path",
        str(world.catalog.repo_path),
        "run-cached",
        "composed",
        "--cache-type",
        "snapshot",
        "--cache-dir",
        str(cache_dir),
        *world.run_flags,
        "-o",
        "-",
        "-f",
        "csv",
    )


def rows(result: Result) -> tuple[str, ...]:
    """The csv lines, header first: an unfused join does not fix the row order."""
    header, *lines = result.output.splitlines()
    return (header, *sorted(lines))


def cache_files(cache_dir: Path) -> dict[str, int]:
    return {path.name: path.stat().st_mtime_ns for path in cache_dir.rglob("*.parquet")}


def run_cached_twice(
    runner: CliRunner, world: SimpleNamespace, connects: list[str], cache_dir: Path
) -> SimpleNamespace:
    """A miss then a hit, with the connections each one opened."""
    args = run_cached_args(world, cache_dir)
    del connects[:]
    miss = runner.invoke(cli, args)
    assert miss.exit_code == 0, miss.output
    assert rows(miss) == EXPECTED_ROWS
    miss_connects = tuple(connects)
    written = cache_files(cache_dir)
    assert written

    del connects[:]
    hit = runner.invoke(cli, args)
    assert hit.exit_code == 0, hit.output
    assert rows(hit) == EXPECTED_ROWS
    assert cache_files(cache_dir) == written
    return SimpleNamespace(
        miss=miss_connects, hit=tuple(connects), files=tuple(sorted(written))
    )


@LAYOUTS
def test_a_load_connects_once_per_profile(
    world: SimpleNamespace, connects: list[str]
) -> None:
    """What the tests below rest on: the entry holds more profiles than
    profile contents, and a load connects for each profile."""
    world.composed.load_expr()
    assert Counter(connects) == world.loads
    assert len(connects) == 3 > len(world.loads)


@LAYOUTS
def test_run_cached_connects_only_to_load(
    runner: CliRunner, world: SimpleNamespace, connects: list[str]
) -> None:
    """Miss and hit both connect once per loaded profile and no more: the
    clones ``normalize_profiles`` makes share their original's connection."""
    ran = run_cached_twice(runner, world, connects, world.tmp_path / "cache")
    assert Counter(ran.miss) == world.loads
    assert Counter(ran.hit) == world.loads


def test_the_reconnecting_clone_connects_twice_per_profile(
    runner: CliRunner,
    world: SimpleNamespace,
    connects: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guards the count: with the clone this replaces, the same run-cached
    opens 6 connections for the 3 loads, on a miss and on a hit."""
    monkeypatch.setattr(compiler, "_clone_backend_with_profile", reconnecting_clone)
    ran = run_cached_twice(runner, world, connects, world.tmp_path / "cache")
    assert len(ran.miss) == len(ran.hit) == 6


@LAYOUTS
def test_snapshot_cache_file_is_the_one_the_reconnecting_clone_wrote(
    runner: CliRunner,
    world: SimpleNamespace,
    connects: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run-cached key does not move, fused or not."""
    current = run_cached_twice(runner, world, connects, world.tmp_path / "current")
    monkeypatch.setattr(compiler, "_clone_backend_with_profile", reconnecting_clone)
    before = run_cached_twice(runner, world, connects, world.tmp_path / "before")
    assert current.files == before.files
