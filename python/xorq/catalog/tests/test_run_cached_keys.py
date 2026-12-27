"""`xorq catalog run-cached --cache-type snapshot` writes the parquet an
entry's recorded cache key names.

The run keys the entry as it loads, before fusing or any wrapper, and writes
its fused form; the build records the key of itself as loaded. So for a single
entry the one parquet a snapshot run writes is ``cache_keys.key``, whatever the
run's fuse choice or connection sharing.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pytest
from click.testing import CliRunner, Result

import xorq.api as xo
from xorq.caching import ParquetSnapshotCache
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli
from xorq.catalog.tests.conftest import git_storage_only
from xorq.common.utils.defer_utils import deferred_read_parquet


if TYPE_CHECKING:
    from xorq.api import Expr


pytestmark = git_storage_only


def _orders(tmp_path: Path) -> Path:
    path = tmp_path / "orders.parquet"
    pd.DataFrame({"shop": ["a", "b", "c"], "amount": [1.0, 20.0, 30.0]}).to_parquet(
        path
    )
    return path


def _read(path: Path) -> Expr:
    return deferred_read_parquet(path, xo.connect(), table_name="orders")


def _fuses(catalog: Catalog, tmp_path: Path) -> Expr:
    t = _read(_orders(tmp_path))
    return t.filter(t.amount > 5).mutate(double=t.amount * 2).select("shop", "double")


def _composed_same_file(catalog: Catalog, tmp_path: Path) -> Expr:
    """Two upstreams reading one file: bundling merges their reads, so the
    entry as built and as loaded key differently."""
    orders = _orders(tmp_path)
    left, right = _read(orders), _read(orders)
    catalog.add(left.filter(left.amount > 5), aliases=("up-left",))
    catalog.add(right.filter(right.amount < 25), aliases=("up-right",))
    left, right = (
        catalog.get_catalog_entry(name, maybe_alias=True).load_expr()
        for name in ("up-left", "up-right")
    )
    return left.join(right, "shop", rname="{name}_r")


def _duckdb_session_table(catalog: Catalog, tmp_path: Path) -> Expr:
    # A name of its own: a snapshot key names a session table by name, and a
    # process refuses a second live session's table under a key it has seen.
    name = f"sess_{uuid.uuid4().hex[:12]}"
    con = xo.duckdb.connect()
    con.create_table(name, pd.DataFrame({"shop": ["a", "b"], "n": [1, 2]}))
    t = con.table(name)
    return t.filter(t.n > 0)


def _named_memtable(catalog: Catalog, tmp_path: Path) -> Expr:
    t = xo.memtable(pd.DataFrame({"shop": ["a", "b"], "n": [1, 2]}), name="named_m")
    return t.filter(t.n > 0)


def _defaulted_param(catalog: Catalog, tmp_path: Path) -> Expr:
    t = _read(_orders(tmp_path))
    return t.filter(t.amount > xo.param("cut", "float64", default=15.0))


SHAPES = {
    "fuses": _fuses,
    "composed-same-file": _composed_same_file,
    "duckdb-session-table": _duckdb_session_table,
    "named-memtable": _named_memtable,
    "defaulted-param": _defaulted_param,
}

FLAGS = (
    pytest.param((), id="fused"),
    pytest.param(("--no-fuse",), id="no-fuse"),
    pytest.param(("--share-sessions",), id="session-pool"),
)


def _run_cached(
    runner: CliRunner, catalog_path: str, name: str, cache_dir: Path, *flags: str
) -> Result:
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run-cached", name, "--cache-type", "snapshot"]
        + ["--cache-dir", str(cache_dir), *flags, "-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output
    return result


def _written(cache_dir: Path) -> list[str]:
    return sorted(path.stem for path in cache_dir.rglob("*.parquet"))


def _csv_rows(text: str) -> tuple[str, list[str]]:
    header, *rows = (
        line
        for line in text.splitlines()
        if line and not line.startswith(("Cache key:", "Cache path:"))
    )
    return header, sorted(rows)


@pytest.mark.parametrize("flags", FLAGS)
@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)
def test_a_snapshot_run_writes_the_parquet_the_entry_recorded(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    shape: Callable[[Catalog, Path], Expr],
    flags: tuple[str, ...],
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    entry = catalog.add(shape(catalog, tmp_path), aliases=("subject",))
    recorded = entry.projected_cache_key.key
    cache_dir = tmp_path / "cache"

    _run_cached(runner, catalog_path, "subject", cache_dir, *flags)

    assert _written(cache_dir) == [recorded]


def test_an_entry_ending_in_its_own_snapshot_cache_writes_once(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    """The load relocates the entry's cache to the run's --cache-dir; the run
    keys under it instead of stacking a second cache on top."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = _read(_orders(tmp_path))
    own = tmp_path / "built-with"
    entry = catalog.add(
        t.filter(t.amount > 2).cache(ParquetSnapshotCache.from_kwargs(base_path=own)),
        aliases=("subject",),
    )
    cache_dir = tmp_path / "elsewhere"

    for flags in ((), ("--no-fuse",), ("--share-sessions",)):
        _run_cached(runner, catalog_path, "subject", cache_dir, *flags)
        assert _written(cache_dir) == [entry.projected_cache_key.key]
    assert not own.exists()


def test_a_ttl_over_an_entrys_own_cache_keeps_its_key(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = _read(_orders(tmp_path))
    entry = catalog.add(
        t.filter(t.amount > 2).cache(ParquetSnapshotCache.from_kwargs()),
        aliases=("subject",),
    )
    cache_dir = tmp_path / "cache"

    _run_cached(runner, catalog_path, "subject", cache_dir, "--ttl", "3600")

    assert _written(cache_dir) == [entry.projected_cache_key.key]


def test_the_run_prints_the_key_and_path_it_used(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    entry = catalog.add(_fuses(catalog, tmp_path), aliases=("subject",))
    cache_dir = tmp_path / "cache"

    stderrs = tuple(
        _run_cached(runner, catalog_path, "subject", cache_dir).stderr
        for _ in ("miss", "hit")
    )

    (path,) = cache_dir.rglob("*.parquet")
    for stderr in stderrs:
        assert f"Cache key: {entry.projected_cache_key.key}\n" in stderr
        assert f"Cache path: {path}\n" in stderr


def test_a_run_with_p_prints_the_key_it_used_instead(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    """-p has no recorded key to match; the run says which one it wrote."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    entry = catalog.add(_defaulted_param(catalog, tmp_path), aliases=("subject",))
    cache_dir = tmp_path / "cache"

    result = _run_cached(runner, catalog_path, "subject", cache_dir, "-p", "cut=0")

    (key,) = re.findall(r"^Cache key: (\S+)$", result.stderr, re.MULTILINE)
    assert key != entry.projected_cache_key.key
    assert _written(cache_dir) == [key]


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)
def test_a_snapshot_run_returns_the_rows_a_plain_run_does(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    shape: Callable[[Catalog, Path], Expr],
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    catalog.add(shape(catalog, tmp_path), aliases=("subject",))
    plain = runner.invoke(
        cli, ["--path", catalog_path, "run", "subject", "-o", "-", "-f", "csv"]
    )
    assert plain.exit_code == 0, plain.output
    cache_dir = tmp_path / "cache"
    # A second in-process run over a session table is refused: the first
    # run's session outlives it in this process. Separate runs are separate
    # processes.
    runs = ("miss",) if shape is _duckdb_session_table else ("miss", "hit")

    for _ in runs:
        cached = _run_cached(runner, catalog_path, "subject", cache_dir)
        assert _csv_rows(cached.stdout) == _csv_rows(plain.stdout)


def test_a_build_records_the_basis_of_its_cache_key(
    catalog_path: str, tmp_path: Path
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    entry = catalog.add(_fuses(catalog, tmp_path), aliases=("subject",))

    basis = entry.metadata.cache_key_basis
    assert set(basis) == {
        "dasher_rules_fingerprint",
        "normalize_registry_fingerprint",
    }
    assert all(isinstance(value, str) and value for value in basis.values())
