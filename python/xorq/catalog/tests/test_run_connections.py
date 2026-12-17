"""One ``run`` / ``run-cached`` opens one connection per distinct profile content.

A composed entry records one profile per upstream load, so several of its
profiles differ only in ``idx``. Counted on ``do_connect`` of a file-backed
sqlite, the way a snowflake login would be.
"""

from __future__ import annotations

from collections import Counter
from functools import reduce
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from attr import frozen
from click.testing import CliRunner, Result

import xorq.api as xo
from xorq.backends.sqlite import Backend as SqliteBackend
from xorq.caching import ParquetSnapshotCache
from xorq.catalog.bind import _make_source_expr
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli


EXPECTED_ROWS = ('"id","a","b","c"', "1,0,1,2", "2,10,11,12")


@frozen
class Layout:
    """Which database file each source table lives in, and how to run the join."""

    tables: tuple[tuple[str, str], ...]
    run_flags: tuple[str, ...] = ()


# three loads of one profile content
ONE_DB = Layout(tables=(("a", "one"), ("b", "one"), ("c", "one")))
# two profile contents, one of them loaded twice. Unfused: fusing puts tables
# of two databases into one query, which fails with or without this change.
TWO_DBS = Layout(
    tables=(("a", "one"), ("b", "one"), ("c", "two")), run_flags=("--no-fuse",)
)
LAYOUTS = pytest.mark.parametrize(
    "world", (ONE_DB, TWO_DBS), ids=("one-db", "two-dbs"), indirect=True
)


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
        cache_dir=tmp_path / "cache",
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


def run_args(world: SimpleNamespace, command: str, entry: str) -> tuple[str, ...]:
    cache_args = (
        ("--cache-type", "snapshot", "--cache-dir", str(world.cache_dir))
        if command == "run-cached"
        else ()
    )
    return (
        "--path",
        str(world.catalog.repo_path),
        command,
        entry,
        *cache_args,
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


def cache_files(world: SimpleNamespace) -> dict[str, int]:
    return {
        path.name: path.stat().st_mtime_ns
        for path in world.cache_dir.rglob("*.parquet")
    }


@LAYOUTS
def test_a_load_without_con_cache_connects_once_per_profile(
    world: SimpleNamespace, connects: list[str]
) -> None:
    """What the tests below rest on: the entry holds more profiles than
    profile contents, and a plain load connects for each."""
    world.composed.load_expr()
    assert Counter(connects) == world.loads
    assert len(connects) == 3 > len(world.loads)


@LAYOUTS
def test_run_cached_connects_once_per_profile_content(
    runner: CliRunner, world: SimpleNamespace, connects: list[str]
) -> None:
    args = run_args(world, "run-cached", "composed")

    miss = runner.invoke(cli, args)
    assert miss.exit_code == 0, miss.output
    assert rows(miss) == EXPECTED_ROWS
    assert sorted(connects) == sorted(world.loads)
    written = cache_files(world)
    assert written

    del connects[:]
    hit = runner.invoke(cli, args)
    assert hit.exit_code == 0, hit.output
    assert rows(hit) == EXPECTED_ROWS
    assert sorted(connects) == sorted(world.loads)
    assert cache_files(world) == written


@LAYOUTS
def test_run_connects_once_per_profile_content(
    runner: CliRunner, world: SimpleNamespace, connects: list[str]
) -> None:
    result = runner.invoke(cli, run_args(world, "run", "composed"))
    assert result.exit_code == 0, result.output
    assert rows(result) == EXPECTED_ROWS
    assert sorted(connects) == sorted(world.loads)


def test_run_cached_key_is_unchanged_with_one_profile_per_content(
    runner: CliRunner, world: SimpleNamespace
) -> None:
    """Sharing connections has nothing to share here, so the parquet that
    ``run-cached`` writes is the one a load without ``con_cache`` keys."""
    entry = world.catalog.get_catalog_entry("a", maybe_alias=True)
    unshared = (
        _make_source_expr(entry, cache_dir=str(world.cache_dir))
        .ls.fused.cache(
            cache=ParquetSnapshotCache.from_kwargs(base_path=str(world.cache_dir))
        )
        .ls.get_cache_path()
    )

    result = runner.invoke(cli, run_args(world, "run-cached", "a"))
    assert result.exit_code == 0, result.output
    assert tuple(cache_files(world)) == (Path(unshared).name,)
