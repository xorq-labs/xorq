"""A fused run keys each inner cache as the unfused entry does.

Fusing strips the catalog's composition wrappers so the source engine runs
the whole query, which changes the expression under a cache placed above a
composition boundary. Keyed on that, a fused `run` would write names
`catalog pin` and an unfused run never look for.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

import xorq.api as xo
import xorq.catalog.cli as catalog_cli
from xorq.caching import ParquetSnapshotCache
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli
from xorq.catalog.tests.conftest import git_storage_only
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.expr.relations import RemoteTable, pin_cache, unpin_cache
from xorq.ibis_yaml.compiler import build_expr, load_expr
from xorq.ibis_yaml.enums import DumpFiles
from xorq.vendor.ibis.expr.types.core import Expr


pytestmark = git_storage_only


def _orders(tmp_path: Path) -> Expr:
    path = tmp_path / "orders.parquet"
    pd.DataFrame({"shop": ["a", "b", "c"], "amount": [1.0, 20.0, 30.0]}).to_parquet(
        path
    )
    return deferred_read_parquet(path, xo.connect(), table_name="orders")


def _compose(
    catalog: Catalog,
    src: Expr,
    trn: Callable[[Expr], Expr],
    cache_dir: Path | None = None,
) -> Expr:
    catalog.add(src, aliases=("src",))
    u = xo.table(schema=src.schema(), name="u")
    catalog.add(trn(u), aliases=("trn",))
    return catalog_cli._compose_expr(catalog, ("src", "trn"), None, cache_dir=cache_dir)


def _cache_above_the_boundary(catalog: Catalog, tmp_path: Path) -> Expr:
    t = _orders(tmp_path)

    def trn(u: Expr) -> Expr:
        c = u.mutate(y=u.amount * 2).cache(ParquetSnapshotCache.from_kwargs())
        return c.mutate(z=c.y + 1)

    return _compose(catalog, t.filter(t.amount > 2), trn)


def _nested_caches_on_both_sides(catalog: Catalog, tmp_path: Path) -> Expr:
    t = _orders(tmp_path)
    src = t.filter(t.amount > 2).cache(ParquetSnapshotCache.from_kwargs())

    def trn(u: Expr) -> Expr:
        c = u.mutate(y=u.amount * 2).cache(ParquetSnapshotCache.from_kwargs())
        d = c.mutate(z=c.y + 1).cache(ParquetSnapshotCache.from_kwargs())
        return d.mutate(w=d.z - 1)

    return _compose(catalog, src, trn)


def _param_below_a_cache(catalog: Catalog, tmp_path: Path) -> Expr:
    # the param binds at execution, in the expression a fused cache is keyed
    # on as in the one it computes
    t = _orders(tmp_path)

    def trn(u: Expr) -> Expr:
        cut = xo.param("cut", "float64", default=15.0)
        c = u.filter(u.amount > cut).cache(ParquetSnapshotCache.from_kwargs())
        return c.mutate(z=c.amount + 1)

    return _compose(catalog, t.filter(t.amount > 2), trn)


def _nested_caches_over_a_duckdb_source(catalog: Catalog, tmp_path: Path) -> Expr:
    # the source engine (duckdb) is not the local one, so the fused form runs
    # the caches' queries in another engine than the unfused form does
    path = tmp_path / "orders.parquet"
    _orders(tmp_path)
    t = deferred_read_parquet(path, xo.duckdb.connect(), table_name="orders")

    def trn(u: Expr) -> Expr:
        c = u.mutate(y=u.amount * 2).cache(ParquetSnapshotCache.from_kwargs())
        d = c.mutate(z=c.y + 1).cache(ParquetSnapshotCache.from_kwargs())
        return d.mutate(w=d.z - 1)

    return _compose(catalog, t.filter(t.amount > 2), trn)


SHAPES = {
    "cache-above-the-boundary": _cache_above_the_boundary,
    "nested-caches-on-both-sides": _nested_caches_on_both_sides,
    "nested-caches-over-a-duckdb-source": _nested_caches_over_a_duckdb_source,
}

WARM_UPS = {
    "run": ("run",),
    "run-cached": ("run-cached", "--cache-type", "snapshot"),
}


def _parquets(cache_dir: Path) -> list[str]:
    return sorted(p.name for p in cache_dir.rglob("*.parquet"))


def _invoke(runner: CliRunner, catalog_path: str, *args: str) -> None:
    result = runner.invoke(cli, ["--path", catalog_path, *args])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("warm_up", WARM_UPS.values(), ids=WARM_UPS)
@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)
def test_a_fused_run_warms_every_cache_pin_reads(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    shape: Callable[[Catalog, Path], Expr],
    warm_up: tuple[str, ...],
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    catalog.add(shape(catalog, tmp_path), aliases=("subject",))
    cache_dir = str(tmp_path / "cache")
    _invoke(
        runner, catalog_path, *warm_up[:1], "subject", *warm_up[1:],
        "--cache-dir", cache_dir, "-o", "-", "-f", "csv",
    )  # fmt: skip
    written = _parquets(tmp_path / "cache")

    _invoke(runner, catalog_path, "pin", "subject", "--cache-dir", cache_dir)

    assert _parquets(tmp_path / "cache") == written


# An unfused run of the duckdb-source shape fails, as on main: it streams a
# deferred duckdb read while another statement runs on that connection. The
# param shape is compared here and not pinned: `pin` keys a cache above an
# unbound param, so it misses even an unfused run's cache, as on main.
UNFUSED_SHAPES = {
    "cache-above-the-boundary": _cache_above_the_boundary,
    "nested-caches-on-both-sides": _nested_caches_on_both_sides,
    "param-below-a-cache": _param_below_a_cache,
}


# run-cached also compares the cache it places on the whole entry
@pytest.mark.parametrize("command", WARM_UPS.values(), ids=WARM_UPS)
@pytest.mark.parametrize("shape", UNFUSED_SHAPES.values(), ids=UNFUSED_SHAPES)
def test_a_fused_run_writes_the_caches_an_unfused_run_writes(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    shape: Callable[[Catalog, Path], Expr],
    command: tuple[str, ...],
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    catalog.add(shape(catalog, tmp_path), aliases=("subject",))

    def written(*flags: str) -> list[str]:
        cache_dir = tmp_path / ("cache" + "".join(flags))
        _invoke(
            runner, catalog_path, *command[:1], "subject", *command[1:], *flags,
            "--cache-dir", str(cache_dir), "-o", "-", "-f", "csv",
        )  # fmt: skip
        return _parquets(cache_dir)

    assert written() == written("--no-fuse")


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)
def test_a_build_of_a_fused_expression_loads_with_its_keys(
    catalog_path: str, tmp_path: Path, shape: Callable[[Catalog, Path], Expr]
) -> None:
    # the duckdb shape's keyed_on reads a backend its fused parent does not
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    fused = shape(catalog, tmp_path).ls.fused
    keys = [node.to_expr().ls.get_key() for node in fused.ls.cached_nodes]

    loaded = load_expr(build_expr(fused, builds_dir=tmp_path / "builds"))

    assert [node.to_expr().ls.get_key() for node in loaded.ls.cached_nodes] == keys


def test_a_fused_build_numbers_its_profiles_from_zero(
    catalog_path: str, tmp_path: Path
) -> None:
    # connections made first push the session's profile numbers past the
    # build's; the backend only keyed_on reads must be renumbered too
    for _ in range(3):
        xo.connect()
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    fused = _nested_caches_over_a_duckdb_source(catalog, tmp_path).ls.fused

    path = build_expr(fused, builds_dir=tmp_path / "builds")

    numbers = sorted(
        map(
            int,
            re.findall(
                r"^\s*idx: (\d+)$",
                (path / DumpFiles.profiles).read_text(),
                re.MULTILINE,
            ),
        )
    )
    assert numbers == list(range(len(numbers))) and len(numbers) == 3


def test_a_fused_cache_computes_its_rows_from_the_fused_form(
    catalog: Catalog, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = catalog.add(_cache_above_the_boundary(catalog, tmp_path))
    # loaded as `catalog run` loads an entry, its caches under a cache dir
    expr = entry.load_expr(cache_dir=tmp_path / "cache")
    computed = []
    set_default = ParquetSnapshotCache.set_default

    def spy(self, key_expr, default, *args, **kwargs):
        computed.append(default.to_expr())
        return set_default(self, key_expr, default, *args, **kwargs)

    monkeypatch.setattr("xorq.caching.Cache.set_default", spy)
    (unfused,) = (node.to_expr() for node in expr.ls.cached_nodes)
    fused = expr.ls.fused
    fused.execute()
    (cached,) = (node.to_expr() for node in fused.ls.cached_nodes)

    assert computed and not any(e.op().find(RemoteTable) for e in computed)
    assert cached.ls.get_key() == unfused.ls.get_key()
    assert cached.ls.get_cache_path() == unfused.ls.get_cache_path()
    assert cached.ls.cache_exists() and unfused.ls.cache_exists()
    # a warm fused cache pins as it is: nothing executes again
    executed = len(computed)
    assert not pin_cache(fused, ensure_materialized=True).ls.has_cached
    assert len(computed) == executed
    # unpinned again, it keys as before it was pinned
    unpinned = unpin_cache(pin_cache(fused))
    assert all(node.to_expr().ls.cache_exists() for node in unpinned.ls.cached_nodes)
    # fusing a pinned expression leaves what each pinned cache is keyed on
    unpinned = unpin_cache(pin_cache(expr).ls.fused)
    assert all(node.to_expr().ls.cache_exists() for node in unpinned.ls.cached_nodes)
    assert cached.ls.get_cache_path().is_relative_to(tmp_path)
