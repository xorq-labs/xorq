"""`xorq catalog run-cached --cache-type snapshot` writes the parquet an
entry's recorded cache key names.

The run caches the entry as it loads, before fusing or any wrapper, and writes
its fused form; both the run and the build key it with default params bound,
and the build keys itself as loaded. So for a single entry the one parquet a
snapshot run writes is ``cache_keys.key``, whatever the run's fuse choice or
connection sharing, and it is the one a cache the API places over the load
writes.
"""

from __future__ import annotations

import datetime
import re
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pandas as pd
import pytest
from click.testing import CliRunner, Result

import xorq.api as xo
import xorq.catalog.cli as catalog_cli
from xorq.caching import ParquetSnapshotCache, ParquetTTLSnapshotCache
from xorq.caching.storage import ParquetStorage
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli
from xorq.catalog.tests.conftest import git_storage_only
from xorq.common.enums import ProvenanceField
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.common.utils.graph_utils import walk_nodes
from xorq.common.utils.logging_utils import Runs
from xorq.common.utils.provenance_utils import read_parquet_provenance
from xorq.expr.relations import CachedNode, RemoteTable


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


def _composed(catalog: Catalog, tmp_path: Path) -> Expr:
    """A source composed into an unbound transform, as `xorq catalog compose`
    does: the one shape here whose load and fused form differ, so it keys
    differently fused and not."""
    t = _read(_orders(tmp_path))
    catalog.add(t.filter(t.amount > 2), aliases=("src",))
    u = xo.table(schema=t.schema(), name="u")
    catalog.add(u.mutate(z=u.amount + 1), aliases=("trn",))
    return catalog_cli._compose_expr(catalog, ("src", "trn"), None)


def _duckdb_file_table(catalog: Catalog, tmp_path: Path) -> Expr:
    # a file of its own, as the session table has a name of its own: a
    # parallel run found the table already in the file it created
    con = xo.duckdb.connect(str(tmp_path / f"shop_{uuid.uuid4().hex[:12]}.ddb"))
    con.create_table("live", pd.DataFrame({"shop": ["a", "b"], "n": [1, 2]}))
    t = con.table("live")
    return t.filter(t.n > 0)


def _own_ttl_cache(catalog: Catalog, tmp_path: Path) -> Expr:
    t = _read(_orders(tmp_path))
    return t.filter(t.amount > 2).cache(
        ParquetTTLSnapshotCache.from_kwargs(
            base_path=tmp_path / "built-with", ttl=datetime.timedelta(hours=1)
        )
    )


def _shops(tmp_path: Path) -> Path:
    path = tmp_path / "shops.parquet"
    pd.DataFrame({"shop": ["a", "b"], "n": [1, 2]}).to_parquet(path)
    return path


def _read_beside_a_table(catalog: Catalog, tmp_path: Path) -> Expr:
    """A deferred read and a table on one connection the build bundles: the
    build's self-load must key both on one backend, as a run does."""
    con = xo.connect()
    shops = con.read_parquet(
        _shops(tmp_path), table_name=f"shops_{uuid.uuid4().hex[:8]}"
    )
    orders = deferred_read_parquet(_orders(tmp_path), con, table_name="orders")
    return orders.join(shops, "shop")


def _read_beside_a_duckdb_file_table(catalog: Catalog, tmp_path: Path) -> Expr:
    con = xo.duckdb.connect(str(tmp_path / f"shop_{uuid.uuid4().hex[:12]}.ddb"))
    con.create_table("live", pd.DataFrame({"shop": ["a", "b"], "n": [1, 2]}))
    orders = deferred_read_parquet(_orders(tmp_path), con, table_name="orders")
    return orders.join(con.table("live"), "shop")


def _remote_beside_a_duckdb_table(catalog: Catalog, tmp_path: Path) -> Expr:
    con = xo.duckdb.connect()
    name = f"sess_{uuid.uuid4().hex[:12]}"
    con.create_table(name, pd.DataFrame({"shop": ["a", "b"], "n": [1, 2]}))
    orders = deferred_read_parquet(
        _orders(tmp_path), xo.connect(), table_name="orders"
    ).into_backend(con, "moved")
    return orders.join(con.table(name), "shop")


SHAPES = {
    "fuses": _fuses,
    "composed": _composed,
    "composed-same-file": _composed_same_file,
    "duckdb-session-table": _duckdb_session_table,
    "duckdb-file-table": _duckdb_file_table,
    "named-memtable": _named_memtable,
    "defaulted-param": _defaulted_param,
    "own-ttl-cache": _own_ttl_cache,
    "read-beside-a-table": _read_beside_a_table,
    "read-beside-a-duckdb-file-table": _read_beside_a_duckdb_file_table,
    "remote-beside-a-duckdb-table": _remote_beside_a_duckdb_table,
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
    session_table = shape in (
        _duckdb_session_table,
        _read_beside_a_table,
        _remote_beside_a_duckdb_table,
    )
    runs = ("miss",) if session_table else ("miss", "hit")

    for _ in runs:
        cached = _run_cached(runner, catalog_path, "subject", cache_dir)
        assert _csv_rows(cached.stdout) == _csv_rows(plain.stdout)


def test_the_composed_shape_keys_differently_when_fused(
    catalog_path: str, tmp_path: Path
) -> None:
    """Holds the shape to its purpose: were its fused form its load, keying
    the fused form would pass every test above."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    entry = catalog.add(_composed(catalog, tmp_path), aliases=("subject",))
    loaded = entry.load_expr()
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "keys")

    assert cache.project_key(loaded) != cache.project_key(loaded.ls.fused)


def test_a_ttl_over_an_entrys_own_cache_applies_it_where_the_cache_writes(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = _read(_orders(tmp_path))
    catalog.add(
        t.filter(t.amount > 2).cache(
            ParquetSnapshotCache.from_kwargs(relative_path="mine")
        ),
        aliases=("subject",),
    )
    cache_dir = tmp_path / "cache"

    _run_cached(runner, catalog_path, "subject", cache_dir, "--ttl", "3600")

    (path,) = cache_dir.rglob("*.parquet")
    assert path.parent == cache_dir / "mine"
    assert read_parquet_provenance(path)[ProvenanceField.cache_ttl_seconds] == "3600"


def test_a_keyed_run_stamps_its_parquet_with_provenance(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    catalog.add(_fuses(catalog, tmp_path), aliases=("subject",))
    cache_dir = tmp_path / "cache"

    _run_cached(runner, catalog_path, "subject", cache_dir)

    (path,) = cache_dir.rglob("*.parquet")
    provenance = read_parquet_provenance(path)
    assert provenance[ProvenanceField.cache_strategy] == "SnapshotStrategy"
    assert ProvenanceField.expr_hash in provenance


def test_a_keyed_run_renames_the_entrys_params(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    catalog.add(_defaulted_param(catalog, tmp_path), aliases=("subject",))
    cache_dir = tmp_path / "cache"

    result = _run_cached(
        runner,
        catalog_path,
        "subject",
        cache_dir,
        "--rename-params",
        "subject,cut,threshold",
        "-p",
        "threshold=0",
    )

    assert len(_csv_rows(result.stdout)[1]) == 3


def test_an_entry_stacking_its_own_cache_twice_writes_once(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = _read(_orders(tmp_path))
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "built-with")
    entry = catalog.add(
        t.filter(t.amount > 2).cache(cache).cache(cache), aliases=("subject",)
    )
    cache_dir = tmp_path / "cache"

    _run_cached(runner, catalog_path, "subject", cache_dir)

    assert _written(cache_dir) == [entry.projected_cache_key.key]


def test_a_snapshot_miss_is_timed_in_the_run_log(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    catalog.add(_fuses(catalog, tmp_path), aliases=("subject",))
    put = ParquetStorage.put

    def slow_put(self: ParquetStorage, *args: object, **kwargs: object) -> object:
        time.sleep(0.5)
        return put(self, *args, **kwargs)

    elapsed = []
    log = catalog_cli._log_run_metrics

    def spy(
        rl: object, span: object, prefix: str, seconds: float, *rest: object
    ) -> None:
        elapsed.append(seconds)
        return log(rl, span, prefix, seconds, *rest)

    monkeypatch.setattr(ParquetStorage, "put", slow_put)
    monkeypatch.setattr(catalog_cli, "_log_run_metrics", spy)
    _run_cached(runner, catalog_path, "subject", tmp_path / "cache")

    assert elapsed and elapsed[-1] >= 0.5


def _written_values(monkeypatch: pytest.MonkeyPatch) -> list:
    """The values runs hand the cache to write, as they are handed."""
    written = []
    # every snapshot cache inherits it from the base class patched below
    set_default = ParquetSnapshotCache.set_default

    def spy(self: object, expr: object, default: object, **kwargs: object) -> object:
        written.append(default)
        return set_default(self, expr, default, **kwargs)

    monkeypatch.setattr("xorq.caching.Cache.set_default", spy)
    return written


def test_a_keyed_run_writes_the_fused_form_unless_told_not_to(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key is the unfused load's either way; the rows are computed from
    the fused form, whose composition boundaries are gone."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    catalog.add(_composed(catalog, tmp_path), aliases=("subject",))
    written = _written_values(monkeypatch)

    _run_cached(runner, catalog_path, "subject", tmp_path / "fused")
    _run_cached(runner, catalog_path, "subject", tmp_path / "unfused", "--no-fuse")

    fused, unfused = (walk_nodes(RemoteTable, value) for value in written)
    assert not fused
    assert unfused


def test_a_keyed_run_writes_below_the_entrys_own_cache(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not the cached node itself, which would write through the same cache
    again."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = _read(_orders(tmp_path))
    catalog.add(
        t.filter(t.amount > 2).cache(ParquetSnapshotCache.from_kwargs()),
        aliases=("subject",),
    )
    written = _written_values(monkeypatch)

    _run_cached(runner, catalog_path, "subject", tmp_path / "cache")

    (value,) = written
    assert not walk_nodes(CachedNode, value)


def _invoke_logged(
    runner: CliRunner, runs_dir: Path, catalog_path: str, cache_dir: Path, *flags: str
) -> tuple[Result, dict]:
    with patch(
        "xorq.common.utils.logging_utils.get_xorq_runs_dir", return_value=runs_dir
    ):
        result = runner.invoke(
            cli,
            ["--path", catalog_path, "run-cached", "subject", "--cache-type"]
            + ["snapshot", "--cache-dir", str(cache_dir), *flags, "-o", "-"],
        )
    return result, Runs(expr_dir=runs_dir / "subject").runs[0].read_meta()


@pytest.mark.parametrize("own_cache", (False, True), ids=("bare", "own-cache"))
def test_a_keyed_run_records_the_key_it_printed(
    runner: CliRunner, catalog_path: str, tmp_path: Path, own_cache: bool
) -> None:
    """meta.json names the key and parquet the stderr lines do, which are the
    entry's recorded key: the run log and the printed lines observe the same
    cache events."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    expr = _fuses(catalog, tmp_path)
    if own_cache:
        expr = expr.cache(
            ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "built-with")
        )
    entry = catalog.add(expr, aliases=("subject",))
    cache_dir = tmp_path / "cache"

    result, meta = _invoke_logged(
        runner, tmp_path / "runs", catalog_path, cache_dir, "-f", "csv"
    )

    assert result.exit_code == 0, result.output
    (path,) = cache_dir.rglob("*.parquet")
    assert meta["cache_key"] == entry.projected_cache_key.key
    assert meta["cache_path"] == str(path)
    assert f"Cache key: {meta['cache_key']}\n" in result.stderr
    assert f"Cache path: {path}\n" in result.stderr


@pytest.mark.parametrize("side_cache", (False, True), ids=("bare", "side-cache"))
def test_a_failed_keyed_run_records_no_cache_key(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side_cache: bool,
) -> None:
    """A keyed write that fails records no cache node, even after a cache node
    --code materialized at depth 0 while the entry loaded."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    catalog.add(_fuses(catalog, tmp_path), aliases=("subject",))
    cache_dir, side = tmp_path / "cache", tmp_path / "side"
    put = ParquetStorage.put

    def put_fails_in_cache_dir(
        self: ParquetStorage, *args: object, **kwargs: object
    ) -> object:
        if Path(self.base_path).is_relative_to(cache_dir):
            raise OSError("disk full")
        return put(self, *args, **kwargs)

    monkeypatch.setattr(ParquetStorage, "put", put_fails_in_cache_dir)
    code = (
        "source.limit(source.cache(xo.ParquetSnapshotCache.from_kwargs("
        f"base_path={str(side)!r})).count().execute())"
    )
    flags = ("-c", code) if side_cache else ()

    result, meta = _invoke_logged(
        runner, tmp_path / "runs", catalog_path, cache_dir, *flags
    )

    assert result.exit_code != 0
    assert "disk full" in result.output
    assert meta["status"] == "error"
    assert not {"cache_key", "cache_hit", "cache_path"} & set(meta)
    assert bool(list(side.rglob("*.parquet"))) is side_cache


def _literal_cut(catalog: Catalog, tmp_path: Path) -> Expr:
    """The defaulted-param shape with the default written in: every path
    agreed on it before defaults were bound, so it controls for the param."""
    t = _read(_orders(tmp_path))
    return t.filter(t.amount > 15.0)


def _with_own_cache(
    shape: Callable[[Catalog, Path], Expr],
) -> Callable[[Catalog, Path], Expr]:
    def own(catalog: Catalog, tmp_path: Path) -> Expr:
        return shape(catalog, tmp_path).cache(ParquetSnapshotCache.from_kwargs())

    return own


PATH_SHAPES = {
    "defaulted-param": _defaulted_param,
    "literal": _literal_cut,
    "defaulted-param-own-cache": _with_own_cache(_defaulted_param),
    "literal-own-cache": _with_own_cache(_literal_cut),
}

CROSS_PATH_CASES = tuple(
    pytest.param(shape, flags, id=f"{shape_id}-{flags_id}")
    for shape_id, shape in PATH_SHAPES.items()
    for flags_id, flags in (
        ("fused", ()),
        ("no-fuse", ("--no-fuse",)),
        ("p-at-default", ("-p", "cut=15.0")),
    )
    # a literal shape has no param to pass
    if "param" in shape_id or flags_id != "p-at-default"
)


@pytest.mark.parametrize(("shape", "flags"), CROSS_PATH_CASES)
def test_catalog_run_cached_writes_the_key_the_api_writes(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    shape: Callable[[Catalog, Path], Expr],
    flags: tuple[str, ...],
) -> None:
    """A default is bound before keying on every path: `catalog run-cached`,
    with -p at the default or without, writes the recorded key, which is the
    one a cache the API places over the load writes."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    entry = catalog.add(shape(catalog, tmp_path), aliases=("subject",))
    recorded = entry.projected_cache_key.key
    run_dir, api_dir = tmp_path / "run", tmp_path / "api"

    _run_cached(runner, catalog_path, "subject", run_dir, *flags)
    loaded = entry.load_expr(cache_dir=api_dir)
    if not loaded.ls.is_cached:
        loaded = loaded.cache(ParquetSnapshotCache.from_kwargs(base_path=api_dir))
    loaded.execute()

    assert _written(run_dir) == [recorded]
    assert _written(api_dir) == [recorded]


@pytest.mark.parametrize(
    "shape",
    (
        pytest.param(PATH_SHAPES["defaulted-param-own-cache"], id="defaulted-param"),
        pytest.param(PATH_SHAPES["literal-own-cache"], id="literal"),
    ),
)
def test_catalog_run_and_run_cached_fill_one_own_cache(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    shape: Callable[[Catalog, Path], Expr],
) -> None:
    """An entry's own cache is filled by `catalog run` and read back by
    `catalog run-cached`: one parquet, the recorded one."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    entry = catalog.add(shape(catalog, tmp_path), aliases=("subject",))
    cache_dir = tmp_path / "cache"

    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "subject", "--cache-dir", str(cache_dir)]
        + ["-o", "-", "-f", "csv"],
    )
    assert result.exit_code == 0, result.output
    assert _written(cache_dir) == [entry.projected_cache_key.key]

    hit = _run_cached(runner, catalog_path, "subject", cache_dir)
    assert _written(cache_dir) == [entry.projected_cache_key.key]
    assert f"Cache key: {entry.projected_cache_key.key}\n" in hit.stderr


def test_a_modification_time_run_loads_the_entry_wrapped(
    runner: CliRunner,
    catalog_path: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a snapshot run, whose key an entry records, loads the entry bare
    and prints the key it used."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    catalog.add(_fuses(catalog, tmp_path), aliases=("subject",))

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a modification-time run loaded the entry bare")

    monkeypatch.setattr(catalog_cli, "_load_bare_entry", refuse)
    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run-cached", "subject", "--cache-dir"]
        + [str(tmp_path / "cache"), "-o", "-", "-f", "csv"],
    )

    assert result.exit_code == 0, result.output
    assert "Cache key:" not in result.stderr


def test_a_snapshot_run_of_an_unbound_entry_reads_its_input(
    runner: CliRunner, catalog_path: str, tmp_path: Path
) -> None:
    """An unbound entry has no bare load: the run falls back to the wrapped
    one, which reads the piped input."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = _read(_orders(tmp_path))
    catalog.add(t, aliases=("src",))
    u = xo.table(schema=t.schema(), name="u")
    catalog.add(u.mutate(z=u.amount + 1), aliases=("trn",))
    source = runner.invoke(
        cli, ["--path", catalog_path, "run", "src", "-o", "-", "-f", "arrow"]
    )
    assert source.exit_code == 0, source.output

    result = runner.invoke(
        cli,
        ["--path", catalog_path, "run-cached", "trn", "--cache-type", "snapshot"]
        + ["--cache-dir", str(tmp_path / "cache"), "-o", "-", "-f", "csv"],
        input=source.stdout_bytes,
    )

    assert result.exit_code == 0, result.output
    header, rows = _csv_rows(result.stdout)
    assert header == '"shop","amount","z"'
    assert len(rows) == 3
