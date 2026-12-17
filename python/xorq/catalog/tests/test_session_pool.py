"""A ``SessionPool`` logs in once per connection content for a whole run.

A composed entry records one profile per upstream load, so a 24-table join
on one database holds 24 profiles that differ only in ``idx``; without the
pool a run connects 24 times (a snowflake login each). Snowflake is the only
backend that opts in (``supports_shared_sessions``); offline, a file-backed
sqlite opted in by these tests stands in for it, its ``do_connect`` counted
the way a login would be.
"""

from __future__ import annotations

from functools import reduce
from pathlib import Path
from types import SimpleNamespace

import click
import pandas as pd
import pytest
from click.testing import CliRunner, Result

import xorq.api as xo
import xorq.ibis_yaml.compiler as compiler
from xorq.backends.duckdb import Backend as DuckDBBackend
from xorq.backends.sqlite import Backend as SqliteBackend
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import _share_sessions_args, cli
from xorq.cli_options import share_sessions_option
from xorq.common.utils.graph_utils import find_all_sources, walk_nodes
from xorq.expr.relations import Read
from xorq.ibis_yaml.compiler import SessionPool
from xorq.vendor.ibis.backends.profiles import Profile


N_TABLES = 24


@pytest.fixture(autouse=True)
def _cwd_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XORQ_SESSION_POOL", raising=False)


@pytest.fixture
def sqlite_shares(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opt sqlite in, as snowflake is."""
    monkeypatch.setattr(SqliteBackend, "supports_shared_sessions", True)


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


@pytest.fixture
def closes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """``id`` of the connection each sqlite ``disconnect`` actually closed."""
    closed = []
    disconnect = SqliteBackend.disconnect

    def counted(self):
        con = self.con
        disconnect(self)
        if _is_closed(con):
            closed.append(id(con))

    monkeypatch.setattr(SqliteBackend, "disconnect", counted)
    return closed


def _is_closed(con) -> bool:
    try:
        con.execute("select 1")
    except Exception:
        return True
    return False


def _seed(path: Path, names: tuple[str, ...]) -> None:
    seed = SqliteBackend().connect(str(path))
    for i, name in enumerate(names):
        seed.create_table(name, pd.DataFrame({"id": [1, 2], name: [i, i + 10]}))
    seed.disconnect()


@pytest.fixture
def world(catalog: Catalog, tmp_path: Path) -> SimpleNamespace:
    """``composed`` joins ``N_TABLES`` source entries of one sqlite file, each
    loaded on its own connection: one profile content, ``N_TABLES`` idxs."""
    path = tmp_path / "one.sqlite"
    names = tuple(f"t{i}" for i in range(N_TABLES))
    _seed(path, names)
    for name in names:
        catalog.add(xo.sqlite.connect(str(path)).table(name), aliases=(name,))
    local = xo.connect()
    joined = reduce(
        lambda left, right: left.join(right, "id"),
        (catalog.load(name, con=local) for name in names),
    )
    return SimpleNamespace(
        catalog=catalog,
        composed=catalog.add(joined, aliases=("composed",)),
        path=str(path),
        tmp_path=tmp_path,
    )


def _sqlite_sources(expr) -> tuple:
    return tuple(
        backend for backend in find_all_sources(expr) if backend.name == "sqlite"
    )


def run_cached_args(
    world: SimpleNamespace, cache_dir: Path, *flags: str
) -> tuple[str, ...]:
    return (
        "--path",
        str(world.catalog.repo_path),
        "run-cached",
        "composed",
        "--cache-type",
        "snapshot",
        "--cache-dir",
        str(cache_dir),
        "--use-this-venv",
        *flags,
        "-o",
        "-",
        "-f",
        "csv",
    )


def rows(result: Result) -> tuple[str, ...]:
    """The csv lines, header first: an unfused join does not fix the row order."""
    header, *lines = result.output.splitlines()
    return (header, *sorted(lines))


def cache_files(cache_dir: Path) -> tuple[str, ...]:
    return tuple(sorted(path.name for path in cache_dir.rglob("*.parquet")))


def invoke(runner: CliRunner, args, connects: list[str], **kwargs) -> SimpleNamespace:
    del connects[:]
    result = runner.invoke(cli, args, **kwargs)
    assert result.exit_code == 0, result.output
    return SimpleNamespace(rows=rows(result), connects=tuple(connects))


FUSE = pytest.mark.parametrize(
    "fuse_flags", ((), ("--no-fuse",)), ids=("fused", "no-fuse")
)


def test_a_load_without_the_pool_connects_once_per_idx(
    world: SimpleNamespace, connects: list[str], sqlite_shares: None
) -> None:
    """What the tests below rest on: one content, ``N_TABLES`` connections."""
    expr = world.composed.load_expr()
    assert len(connects) == N_TABLES
    assert len({id(b.con) for b in _sqlite_sources(expr)}) == N_TABLES


def test_a_pooled_load_connects_once_and_keeps_a_backend_per_idx(
    world: SimpleNamespace, connects: list[str], sqlite_shares: None
) -> None:
    with SessionPool() as pool:
        expr = world.composed.load_expr(con_cache=pool)
        backends = _sqlite_sources(expr)
        assert connects == [world.path]
        assert len({id(backend) for backend in backends}) == N_TABLES
        assert len({id(backend.con) for backend in backends}) == 1
        # no two compare equal, as with a connection each
        assert len({backend._profile.idx for backend in backends}) == N_TABLES
        assert (
            len(set(map(Profile.content_hash.fget, (b._profile for b in backends))))
            == 1
        )


@FUSE
def test_pooled_run_cached_connects_once_with_the_unpooled_rows_and_cache_file(
    runner: CliRunner,
    world: SimpleNamespace,
    connects: list[str],
    sqlite_shares: None,
    fuse_flags: tuple[str, ...],
) -> None:
    """Miss and hit: one connection, the rows and the snapshot cache file of
    the run without the pool."""
    pooled_dir, plain_dir = world.tmp_path / "pooled", world.tmp_path / "plain"
    pooled = run_cached_args(world, pooled_dir, "--share-sessions", *fuse_flags)
    plain = run_cached_args(world, plain_dir, *fuse_flags)

    pooled_miss = invoke(runner, pooled, connects)
    pooled_hit = invoke(runner, pooled, connects)
    plain_miss = invoke(runner, plain, connects)
    plain_hit = invoke(runner, plain, connects)

    assert pooled_miss.connects == pooled_hit.connects == (world.path,)
    assert len(plain_miss.connects) == len(plain_hit.connects) == N_TABLES
    assert pooled_miss.rows == pooled_hit.rows == plain_miss.rows == plain_hit.rows
    assert pooled_miss.rows[1].startswith("1,0,1,2,")
    assert cache_files(pooled_dir) == cache_files(plain_dir)
    assert len(cache_files(pooled_dir)) == 1


@pytest.mark.parametrize(
    ("env", "flags", "expected"),
    (
        ({}, (), N_TABLES),
        ({"XORQ_SESSION_POOL": "1"}, (), 1),
        ({"XORQ_SESSION_POOL": "0"}, (), N_TABLES),
        ({"XORQ_SESSION_POOL": "1"}, ("--no-share-sessions",), N_TABLES),
        ({}, ("--share-sessions",), 1),
    ),
    ids=("default-off", "env-on", "env-off", "flag-overrides-env", "flag-on"),
)
def test_the_flag_and_env_var_toggle_the_pool(
    runner: CliRunner,
    world: SimpleNamespace,
    connects: list[str],
    sqlite_shares: None,
    env: dict[str, str],
    flags: tuple[str, ...],
    expected: int,
) -> None:
    args = (
        "--path",
        str(world.catalog.repo_path),
        "run",
        "composed",
        "--use-this-venv",
        *flags,
        "-o",
        "-",
        "-f",
        "csv",
    )
    ran = invoke(runner, args, connects, env=env)
    assert len(ran.connects) == expected


def test_the_pool_leaves_a_backend_that_does_not_opt_in_alone(
    world: SimpleNamespace, connects: list[str]
) -> None:
    """sqlite as shipped (and duckdb, postgres, ...): a connection per idx."""
    assert SqliteBackend.supports_shared_sessions is False
    with SessionPool() as pool:
        expr = world.composed.load_expr(con_cache=pool)
        assert len(connects) == N_TABLES
        assert len({id(b.con) for b in _sqlite_sources(expr)}) == N_TABLES
        assert pool._shared == {}


def test_duckdb_connects_per_profile_through_the_pool(tmp_path: Path) -> None:
    assert DuckDBBackend.supports_shared_sessions is False
    profile = xo.duckdb.connect(str(tmp_path / "d.duckdb"))._profile
    with SessionPool() as pool:
        first, second = (pool.get_con(profile) for _ in range(2))
        assert first.con is not second.con
        assert pool._shared == {}


def test_snowflake_opts_in() -> None:
    snowflake = pytest.importorskip("xorq.backends.snowflake")
    assert snowflake.Backend.supports_shared_sessions is True


def test_profiles_reading_different_environment_values_get_two_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    connects: list[str],
    sqlite_shares: None,
) -> None:
    """One profile content, the ``${ENV}`` it names set differently between
    two loads: two connections, each to its own file."""
    profile = Profile(con_name="sqlite", kwargs_tuple=(("database", "${T9JG_DB}"),))
    with SessionPool() as pool:
        monkeypatch.setenv("T9JG_DB", str(tmp_path / "a.sqlite"))
        a, a_again = pool.get_con(profile), pool.get_con(profile)
        monkeypatch.setenv("T9JG_DB", str(tmp_path / "b.sqlite"))
        b = pool.get_con(profile)
        assert a.con is a_again.con
        assert a.con is not b.con
        assert connects == [str(tmp_path / "a.sqlite"), str(tmp_path / "b.sqlite")]


def test_two_databases_get_two_sessions(
    tmp_path: Path, connects: list[str], sqlite_shares: None
) -> None:
    one, two = (
        Profile(con_name="sqlite", kwargs_tuple=(("database", str(tmp_path / f)),))
        for f in ("one.sqlite", "two.sqlite")
    )
    with SessionPool() as pool:
        assert pool.get_con(one).con is not pool.get_con(two).con
        assert len(connects) == 2


def test_computing_a_key_never_connects(
    tmp_path: Path, connects: list[str], sqlite_shares: None
) -> None:
    profile = Profile(
        con_name="sqlite", kwargs_tuple=(("database", str(tmp_path / "k.sqlite")),)
    )
    SessionPool.key(profile)
    assert connects == []


def test_a_lazy_load_does_not_share(
    world: SimpleNamespace, connects: list[str], sqlite_shares: None
) -> None:
    """A lazy backend connects on first use, on its own connection."""
    with SessionPool() as pool:
        world.composed.load_expr(con_cache=pool, lazy=True)
        assert connects == []
        assert pool._shared == {}


def test_a_child_process_does_not_share_or_close_its_parents_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    connects: list[str],
    closes: list[int],
    sqlite_shares: None,
) -> None:
    profile = Profile(
        con_name="sqlite", kwargs_tuple=(("database", str(tmp_path / "f.sqlite")),)
    )
    pool = SessionPool()
    parent = pool.get_con(profile)
    monkeypatch.setattr(compiler.os, "getpid", lambda: -1)
    child = pool.get_con(profile)
    assert child.con is not parent.con
    assert len(connects) == 2
    pool.close()
    assert closes == [id(child.con)]
    assert not _is_closed(parent.con)


def test_leaving_the_pool_closes_each_connection_once(
    tmp_path: Path, closes: list[int], sqlite_shares: None
) -> None:
    one, two = (
        Profile(con_name="sqlite", kwargs_tuple=(("database", str(tmp_path / f)),))
        for f in ("one.sqlite", "two.sqlite")
    )
    with SessionPool() as pool:
        backends = tuple(pool.get_con(profile) for profile in (one, one, two, two))
        shared = {id(backend.con) for backend in backends}
        assert len(shared) == 2
        assert closes == []
    assert sorted(closes) == sorted(shared)
    assert all(_is_closed(backend.con) for backend in backends)
    pool.close()
    assert sorted(closes) == sorted(shared)


def test_disconnecting_a_sharer_leaves_the_session_open_for_the_others(
    tmp_path: Path, sqlite_shares: None
) -> None:
    profile = Profile(
        con_name="sqlite", kwargs_tuple=(("database", str(tmp_path / "s.sqlite")),)
    )
    with SessionPool() as pool:
        first, second = pool.get_con(profile), pool.get_con(profile)
        first.disconnect()
        assert not _is_closed(second.con)
        assert second.raw_sql("select 1").fetchall() == [(1,)]
    assert _is_closed(second.con)


def test_a_reconnected_sharer_holds_and_closes_its_own_connection(
    tmp_path: Path, sqlite_shares: None
) -> None:
    profile = Profile(
        con_name="sqlite", kwargs_tuple=(("database", str(tmp_path / "r.sqlite")),)
    )
    with SessionPool() as pool:
        first, second = pool.get_con(profile), pool.get_con(profile)
        first.reconnect()
        assert first.con is not second.con
        assert not pool.is_sharing(first)
        own = first.con
        first.disconnect()
        assert _is_closed(own)
        assert not _is_closed(second.con)


@pytest.fixture
def read_world(catalog: Catalog, tmp_path: Path) -> SimpleNamespace:
    """``mixed`` joins a sqlite table with a deferred read onto another
    connection to the same file: one profile content, two idxs, one of
    them used by a ``Read``."""
    path = tmp_path / "one.sqlite"
    _seed(path, ("t",))
    parquet = tmp_path / "r.parquet"
    pd.DataFrame({"id": [1, 2], "r": [5, 6]}).to_parquet(parquet)
    catalog.add(xo.sqlite.connect(str(path)).table("t"), aliases=("t",))
    catalog.add(
        xo.deferred_read_parquet(
            str(parquet), xo.sqlite.connect(str(path)), table_name="r"
        ),
        aliases=("r",),
    )
    local = xo.connect()
    joined = catalog.load("t", con=local).join(catalog.load("r", con=local), "id")
    return SimpleNamespace(
        mixed=catalog.add(joined, aliases=("mixed",)), path=str(path)
    )


def test_a_backend_used_by_a_read_gets_a_connection_of_its_own(
    read_world: SimpleNamespace,
    connects: list[str],
    closes: list[int],
    sqlite_shares: None,
) -> None:
    with SessionPool() as pool:
        expr = read_world.mixed.load_expr(con_cache=pool)
        (read,) = walk_nodes(Read, expr)
        tables = tuple(
            backend for backend in _sqlite_sources(expr) if backend is not read.source
        )
        assert tables
        assert all(pool.is_sharing(backend) for backend in tables)
        assert not pool.is_sharing(read.source)
        assert all(read.source.con is not backend.con for backend in tables)
        # one shared connection, one private
        assert connects == [read_world.path, read_world.path]
        assert sorted(expr.execute()["r"]) == [5, 6]
        opened = {id(read.source.con), *(id(backend.con) for backend in tables)}
    assert sorted(closes) == sorted(opened)


@pytest.mark.parametrize(
    ("env", "flags", "expected"),
    (
        ({}, (), ()),
        ({"XORQ_SESSION_POOL": "1"}, (), ()),
        (
            {"XORQ_SESSION_POOL": "1"},
            ("--no-share-sessions",),
            ("--no-share-sessions",),
        ),
        ({}, ("--no-share-sessions",), ()),
        ({}, ("--share-sessions",), ("--share-sessions",)),
    ),
    ids=("default", "env-on", "flag-off-over-env", "flag-off", "flag-on"),
)
def test_the_reinvoked_run_resolves_the_choice_the_outer_one_did(
    env: dict[str, str],
    flags: tuple[str, ...],
    expected: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The re-invoked process inherits ``XORQ_SESSION_POOL``: a flag is
    passed only where it would otherwise resolve differently, so an explicit
    off sticks and a pinned xorq without the option is not handed it."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    captured = {}

    @click.command()
    @share_sessions_option
    @click.pass_context
    def cmd(ctx, share_sessions):
        captured["args"] = _share_sessions_args(ctx)

    result = CliRunner().invoke(cmd, list(flags))
    assert result.exit_code == 0, result.output
    assert captured["args"] == expected
