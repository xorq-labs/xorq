"""A ``SessionPool`` connects once per connection content for a whole run.

A composed entry records one profile per upstream load, so a 24-table join
on one database holds 24 profiles that differ only in ``idx``; without the
pool a run connects 24 times (a login each, on snowflake). Every backend
shares by default; file-backed sqlite and duckdb take part here as shipped,
their ``do_connect`` counted the way a login would be.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import os
import sqlite3
import uuid
from functools import reduce
from pathlib import Path
from types import SimpleNamespace

import click
import pandas as pd
import pytest
from click.testing import CliRunner, Result

import xorq.api as xo
import xorq.catalog.cli as catalog_cli
import xorq.ibis_yaml.compiler as compiler
import xorq.ibis_yaml.packager as packager
from xorq.backends.sqlite import Backend as SqliteBackend
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import _share_sessions_env, cli
from xorq.cli_options import share_sessions_option
from xorq.common.utils.graph_utils import find_all_sources, walk_nodes
from xorq.expr.relations import Read
from xorq.ibis_yaml.compiler import SessionPool
from xorq.ibis_yaml.enums import ExprKind
from xorq.vendor.ibis.backends import BaseBackend
from xorq.vendor.ibis.backends.profiles import Profile


N_TABLES = 24


def _pool_env(
    env_overrides: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    """The session-pool choice among a re-invoke's environment overrides, which
    also carry the parent run's ID for the child's run record."""
    return tuple(pair for pair in env_overrides if pair[0] == "XORQ_SESSION_POOL")


def importable(name: str) -> bool:
    """Whether ``name`` imports: a minimal wheel ships without duckdb."""
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


needs_duckdb = pytest.mark.skipif(
    not importable("duckdb"), reason="duckdb is not installed"
)
# file-backed backends that take part as shipped, by profile con_name
BACKENDS = {
    "sqlite": SqliteBackend,
    **(
        {"duckdb": importlib.import_module("xorq.backends.duckdb").Backend}
        if importable("duckdb")
        else {}
    ),
}
FILE_KINDS = (
    pytest.param("sqlite", id="sqlite"),
    pytest.param("duckdb", id="duckdb", marks=needs_duckdb),
)
KINDS = pytest.mark.parametrize("kind", FILE_KINDS)


@pytest.fixture(autouse=True)
def _cwd_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XORQ_SESSION_POOL", raising=False)


@pytest.fixture
def connects(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """``(backend, database)`` of every sqlite and duckdb connection opened."""
    seen = []

    def counting(backend_cls):
        do_connect = backend_cls.do_connect

        # wraps: the pool reads do_connect's signature to key a profile
        @functools.wraps(do_connect)
        def counted(self, *args, **kwargs):
            database = args[0] if args else kwargs.get("database")
            seen.append((backend_cls.name, str(database)))
            return do_connect(self, *args, **kwargs)

        return counted

    for backend_cls in BACKENDS.values():
        monkeypatch.setattr(backend_cls, "do_connect", counting(backend_cls))
    return seen


@pytest.fixture
def disconnects(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """``id`` of the connection each sqlite/duckdb ``disconnect`` closed."""
    closed = []

    def counting(backend_cls):
        disconnect = backend_cls.disconnect

        def counted(self):
            con = self.con
            disconnect(self)
            if is_closed(con):
                closed.append(id(con))

        return counted

    for backend_cls in BACKENDS.values():
        monkeypatch.setattr(backend_cls, "disconnect", counting(backend_cls))
    return closed


def is_closed(con) -> bool:
    try:
        con.execute("select 1")
    except Exception:
        return True
    return False


def connect(kind: str, path: Path) -> BaseBackend:
    return getattr(xo, kind).connect(str(path))


def file_profile(kind: str, path: Path) -> Profile:
    return Profile(con_name=kind, kwargs_tuple=(("database", str(path)),))


def unique_database(tmp_path: Path, kind: str) -> Path:
    """A database file no earlier test used. duckdb caches a database per
    path while any connection to it is open, and a run without the pool
    leaves its connections open; pytest reuses a deleted tmp dir's name."""
    return tmp_path / f"{uuid.uuid4().hex}.{kind}"


def seed(kind: str, path: Path, names: tuple[str, ...]) -> None:
    con = BACKENDS[kind]().connect(str(path))
    for i, name in enumerate(names):
        con.create_table(name, pd.DataFrame({"id": [1, 2], name: [i, i + 10]}))
    con.disconnect()


@pytest.fixture
def world(request: pytest.FixtureRequest, catalog: Catalog, tmp_path: Path):
    """``composed`` joins ``N_TABLES`` source entries of one database file,
    each loaded on its own connection: one profile content, ``N_TABLES``
    idxs."""
    kind = request.param
    path = unique_database(tmp_path, kind)
    names = tuple(f"t{i}" for i in range(N_TABLES))
    seed(kind, path, names)
    for name in names:
        catalog.add(connect(kind, path).table(name), aliases=(name,))
    local = xo.connect()
    joined = reduce(
        lambda left, right: left.join(right, "id"),
        (catalog.load(name, con=local) for name in names),
    )
    return SimpleNamespace(
        kind=kind,
        catalog=catalog,
        composed=catalog.add(joined, aliases=("composed",)),
        database=str(path),
        tmp_path=tmp_path,
    )


WORLDS = pytest.mark.parametrize("world", FILE_KINDS, indirect=True)


def pooled_sources(expr, kind: str) -> tuple[BaseBackend, ...]:
    return tuple(backend for backend in find_all_sources(expr) if backend.name == kind)


def run_cached_args(world, cache_dir: Path, *flags: str) -> tuple[str, ...]:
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


def invoke(runner: CliRunner, args, connects: list, **kwargs) -> SimpleNamespace:
    del connects[:]
    result = runner.invoke(cli, args, **kwargs)
    assert result.exit_code == 0, result.output
    return SimpleNamespace(rows=rows(result), connects=tuple(connects))


FUSE = pytest.mark.parametrize(
    "fuse_flags", ((), ("--no-fuse",)), ids=("fused", "no-fuse")
)


@WORLDS
def test_a_load_without_the_pool_connects_once_per_idx(world, connects) -> None:
    """What the tests below rest on: one content, ``N_TABLES`` connections."""
    expr = world.composed.load_expr()
    assert len(connects) == N_TABLES
    assert len({id(b.con) for b in pooled_sources(expr, world.kind)}) == N_TABLES


@WORLDS
def test_a_pooled_load_connects_once_and_keeps_a_backend_per_idx(
    world, connects
) -> None:
    """One connection; a backend object per idx, none equal to another.
    sqlite's share the connection itself, duckdb's take a cursor each."""
    with SessionPool() as pool:
        expr = world.composed.load_expr(con_cache=pool)
        backends = pooled_sources(expr, world.kind)
        assert connects == [(world.kind, world.database)]
        assert len({id(backend) for backend in backends}) == N_TABLES
        assert len({backend._profile.idx for backend in backends}) == N_TABLES
        assert all(pool.is_sharing(backend) for backend in backends)
        handles = {id(backend.con) for backend in backends}
        assert len(handles) == {"sqlite": 1, "duckdb": N_TABLES}[world.kind]


@WORLDS
@FUSE
def test_pooled_run_cached_connects_once_with_the_unpooled_rows_and_cache_file(
    runner: CliRunner, world, connects, fuse_flags: tuple[str, ...]
) -> None:
    """Miss and hit: one connection, the rows and the snapshot cache file of
    the run without the pool. Unfused, the ``N_TABLES`` streams interleave
    on that one connection."""
    pooled_dir, plain_dir = world.tmp_path / "pooled", world.tmp_path / "plain"
    pooled = run_cached_args(world, pooled_dir, "--share-sessions", *fuse_flags)
    plain = run_cached_args(world, plain_dir, *fuse_flags)

    pooled_miss = invoke(runner, pooled, connects)
    pooled_hit = invoke(runner, pooled, connects)
    plain_miss = invoke(runner, plain, connects)
    plain_hit = invoke(runner, plain, connects)

    one = ((world.kind, world.database),)
    assert pooled_miss.connects == pooled_hit.connects == one
    assert len(plain_miss.connects) == len(plain_hit.connects) == N_TABLES
    assert pooled_miss.rows == pooled_hit.rows == plain_miss.rows == plain_hit.rows
    assert pooled_miss.rows[1].startswith("1,0,1,2,")
    assert cache_files(pooled_dir) == cache_files(plain_dir)
    assert len(cache_files(pooled_dir)) == 1


@pytest.mark.parametrize("world", ("sqlite",), indirect=True)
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
    runner: CliRunner, world, connects, env, flags, expected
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


@needs_duckdb
def test_duckdb_streams_of_two_sharers_interleave(tmp_path: Path) -> None:
    """duckdb serves one pending result per connection: on the connection
    itself, a statement from one sharer would silently cut another's open
    stream short. Each sharer runs on a cursor of its own."""
    with SessionPool() as pool:
        profile = file_profile("duckdb", unique_database(tmp_path, "duckdb"))
        first, second = pool.get_con(profile), pool.get_con(profile)
        # a TEMP view streams on the connection, not on a fresh cursor
        first.raw_sql("create temp view v as select * from range(50000)")
        stream = first.to_pyarrow_batches(first.table("v"), chunk_size=1000)
        assert stream.read_next_batch().num_rows == 1000
        assert second.raw_sql("select 42").fetchall() == [(42,)]
        assert 1000 + sum(batch.num_rows for batch in stream) == 50000


@pytest.mark.parametrize(
    "connect_session",
    (
        pytest.param(
            lambda: xo.duckdb.connect(), id="duckdb-memory", marks=needs_duckdb
        ),
        pytest.param(lambda: xo.sqlite.connect(), id="sqlite-memory"),
        pytest.param(lambda: xo.connect(), id="xorq-datafusion"),
        pytest.param(lambda: xo.pandas.connect(), id="pandas"),
    ),
)
def test_a_session_held_profile_keeps_a_session_per_idx(connect_session) -> None:
    """Two in-memory sessions of one config are two databases: never pooled."""
    profile = connect_session()._profile
    with SessionPool() as pool:
        first, second = pool.get_con(profile), pool.get_con(profile)
        assert first is not second
        assert getattr(first, "con", first) is not getattr(second, "con", second)
        assert pool._shared == {}


@pytest.fixture
def memory_world(catalog: Catalog) -> SimpleNamespace:
    """``composed`` joins two in-memory duckdb source entries."""
    for name, value in (("a", 0), ("b", 10)):
        con = xo.duckdb.connect()
        con.create_table(name, pd.DataFrame({"id": [1, 2], name: [value, value + 1]}))
        catalog.add(con.table(name), aliases=(name,))
    local = xo.connect()
    joined = catalog.load("a", con=local).join(catalog.load("b", con=local), "id")
    return SimpleNamespace(
        catalog=catalog, composed=catalog.add(joined, aliases=("composed",))
    )


@needs_duckdb
@FUSE
def test_in_memory_duckdb_runs_as_without_the_pool(
    runner: CliRunner, memory_world, connects, fuse_flags
) -> None:
    """The pool never puts two loads' streams on one in-memory connection
    (the --no-fuse failure a shared in-memory duckdb had)."""

    def args(*flags):
        return (
            "--path",
            str(memory_world.catalog.repo_path),
            "run",
            "composed",
            "--use-this-venv",
            *flags,
            *fuse_flags,
            "-o",
            "-",
            "-f",
            "csv",
        )

    pooled = invoke(runner, args("--share-sessions"), connects)
    plain = invoke(runner, args(), connects)
    assert pooled.rows == plain.rows == ('"id","a","b"', "1,0,10", "2,1,11")
    assert pooled.connects == plain.connects


@needs_duckdb
@FUSE
def test_a_single_in_memory_duckdb_entry_runs_as_without_the_pool(
    runner: CliRunner,
    memory_world: SimpleNamespace,
    connects: list,
    fuse_flags: tuple[str, ...],
) -> None:
    """A load of one in-memory duckdb entry is wrapped on a host connection,
    not on the connection its payload streams from."""

    def args(*flags):
        return (
            "--path",
            str(memory_world.catalog.repo_path),
            "run",
            "a",
            "--use-this-venv",
            *flags,
            *fuse_flags,
            "-o",
            "-",
            "-f",
            "csv",
        )

    pooled = invoke(runner, args("--share-sessions"), connects)
    plain = invoke(runner, args(), connects)
    assert pooled.rows == plain.rows == ('"id","a"', "1,0", "2,1")


@needs_duckdb
def test_a_pooled_in_memory_duckdb_load_streams_and_the_pool_closes_its_host(
    memory_world: SimpleNamespace,
) -> None:
    with SessionPool() as pool:
        expr = memory_world.catalog.load("a", con_cache=pool)
        host = expr._find_backend()
        assert sum(batch.num_rows for batch in expr.to_pyarrow_batches()) == 2
        assert not is_closed(host.con)
    assert is_closed(host.con)


def test_a_backend_that_opts_out_connects_per_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connects: list
) -> None:
    """``supports_shared_sessions = False`` (postgres, redshift) keeps the
    pool out; postgres's own setting is pinned in its backend's tests."""
    monkeypatch.setattr(SqliteBackend, "supports_shared_sessions", False)
    profile = file_profile("sqlite", tmp_path / "o.sqlite")
    with SessionPool() as pool:
        first, second = pool.get_con(profile), pool.get_con(profile)
        assert first.con is not second.con
        assert len(connects) == 2
        assert pool._shared == {}


def test_snowflake_shares() -> None:
    snowflake = pytest.importorskip("xorq.backends.snowflake")
    assert snowflake.Backend.supports_shared_sessions is True


def test_profiles_reading_different_environment_values_get_two_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connects
) -> None:
    """One profile content, the ``${ENV}`` it names set differently between
    two loads: two connections, each to its own file."""
    profile = Profile(
        con_name="sqlite", kwargs_tuple=(("database", "${SESSION_POOL_TEST_DB}"),)
    )
    with SessionPool() as pool:
        monkeypatch.setenv("SESSION_POOL_TEST_DB", str(tmp_path / "a.sqlite"))
        a, a_again = pool.get_con(profile), pool.get_con(profile)
        monkeypatch.setenv("SESSION_POOL_TEST_DB", str(tmp_path / "b.sqlite"))
        b = pool.get_con(profile)
        assert a.con is a_again.con
        assert a.con is not b.con
        assert [database for _, database in connects] == [
            str(tmp_path / "a.sqlite"),
            str(tmp_path / "b.sqlite"),
        ]


@KINDS
def test_two_databases_get_two_sessions(tmp_path: Path, connects, kind) -> None:
    one, two = (file_profile(kind, unique_database(tmp_path, kind)) for _ in range(2))
    with SessionPool() as pool:
        for profile in (one, one, two):
            pool.get_con(profile)
        assert len(connects) == 2
        assert len(pool._shared) == 2


def test_a_pool_is_equal_only_to_itself_and_hashable() -> None:
    first, second = SessionPool(), SessionPool()
    assert first != second
    assert first == first
    assert len({first, second}) == 2


def test_a_backend_holding_its_connection_elsewhere_connects_per_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connects: list
) -> None:
    """With no ``.con`` (bigquery ``.client``, pyiceberg ``.catalog``) the
    pool cannot tell what to share: each profile connects as without it."""
    do_connect = SqliteBackend.do_connect

    @functools.wraps(do_connect)
    def elsewhere(self, *args, **kwargs):
        do_connect(self, *args, **kwargs)
        self.client = vars(self).pop("con")

    monkeypatch.setattr(SqliteBackend, "do_connect", elsewhere)
    profile = file_profile("sqlite", tmp_path / "e.sqlite")
    with SessionPool() as pool:
        first, second = pool.get_con(profile), pool.get_con(profile)
        assert first.client is not second.client
        assert len(connects) == 2
        assert pool._shared == {}


def test_computing_a_key_never_connects(tmp_path: Path, connects) -> None:
    SessionPool.key(file_profile("sqlite", tmp_path / "k.sqlite"))
    assert connects == []


@pytest.mark.parametrize("world", ("sqlite",), indirect=True)
def test_a_lazy_load_does_not_share(world, connects) -> None:
    """A lazy backend connects on first use, on its own connection."""
    with SessionPool() as pool:
        world.composed.load_expr(con_cache=pool, lazy=True)
        assert connects == []
        assert pool._shared == {}


def test_a_child_process_does_not_share_or_close_its_parents_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connects, disconnects
) -> None:
    profile = file_profile("sqlite", tmp_path / "f.sqlite")
    pool = SessionPool()
    parent = pool.get_con(profile)
    monkeypatch.setattr(compiler.os, "getpid", lambda: -1)
    child = pool.get_con(profile)
    assert child.con is not parent.con
    assert len(connects) == 2
    pool.close()
    assert disconnects == [id(child.con)]
    assert not is_closed(parent.con)


@KINDS
def test_leaving_the_pool_closes_each_connection_once(
    tmp_path: Path, disconnects, kind
) -> None:
    one, two = (file_profile(kind, unique_database(tmp_path, kind)) for _ in range(2))
    with SessionPool() as pool:
        backends = tuple(pool.get_con(profile) for profile in (one, one, two, two))
        primaries = tuple(pool._shared.values())
        assert disconnects == []
    assert sorted(disconnects) == sorted(id(primary.con) for primary in primaries)
    assert all(is_closed(backend.con) for backend in backends)
    pool.close()
    assert len(disconnects) == 2


def test_leaving_the_pool_closes_each_handle_on_share_took(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handle ``_on_share`` takes is the pool's to close, even one that
    closing its connection would not close (a duckdb cursor closes with
    its connection; another driver's handle may not)."""
    path = unique_database(tmp_path, "sqlite")

    def own_handle(self):
        self.con = sqlite3.connect(str(path))

    monkeypatch.setattr(SqliteBackend, "_on_share", own_handle)
    with SessionPool() as pool:
        handles = tuple(
            pool.get_con(file_profile("sqlite", path)).con for _ in range(2)
        )
        assert not any(map(is_closed, handles))
    assert all(map(is_closed, handles))


@KINDS
def test_disconnecting_a_sharer_leaves_the_session_open_for_the_others(
    tmp_path: Path, kind
) -> None:
    profile = file_profile(kind, unique_database(tmp_path, kind))
    with SessionPool() as pool:
        first, second = pool.get_con(profile), pool.get_con(profile)
        first.disconnect()
        assert not is_closed(second.con)
        assert second.raw_sql("select 1").fetchall() == [(1,)]
    assert is_closed(second.con)


@KINDS
def test_a_reconnected_sharer_holds_and_closes_its_own_connection(
    tmp_path: Path, kind
) -> None:
    profile = file_profile(kind, unique_database(tmp_path, kind))
    with SessionPool() as pool:
        first, second = pool.get_con(profile), pool.get_con(profile)
        first.reconnect()
        assert not pool.is_sharing(first)
        own = first.con
        first.disconnect()
        assert is_closed(own)
        assert not is_closed(second.con)


@pytest.fixture
def read_world(request: pytest.FixtureRequest, catalog: Catalog, tmp_path: Path):
    """``mixed`` joins a table with a deferred read onto another connection
    to the same file: one profile content, two idxs, one used by a Read."""
    kind = request.param
    path = unique_database(tmp_path, kind)
    seed(kind, path, ("t",))
    parquet = tmp_path / "r.parquet"
    pd.DataFrame({"id": [1, 2], "r": [5, 6]}).to_parquet(parquet)
    catalog.add(connect(kind, path).table("t"), aliases=("t",))
    catalog.add(
        xo.deferred_read_parquet(str(parquet), connect(kind, path), table_name="r"),
        aliases=("r",),
    )
    local = xo.connect()
    joined = catalog.load("t", con=local).join(catalog.load("r", con=local), "id")
    return SimpleNamespace(
        kind=kind,
        mixed=catalog.add(joined, aliases=("mixed",)),
        database=str(path),
    )


@pytest.mark.parametrize("read_world", ("sqlite",), indirect=True)
def test_a_backend_used_by_a_read_gets_a_connection_of_its_own(
    read_world, connects, disconnects
) -> None:
    """On the pooled connection itself, a Read's temporary table could meet
    another of the same name: its backend reconnects on its own."""
    with SessionPool() as pool:
        expr = read_world.mixed.load_expr(con_cache=pool)
        (read,) = walk_nodes(Read, expr)
        tables = tuple(
            backend
            for backend in pooled_sources(expr, read_world.kind)
            if backend is not read.source
        )
        assert tables
        assert all(pool.is_sharing(backend) for backend in tables)
        assert not pool.is_sharing(read.source)
        # one pooled connection, one private
        assert connects == [(read_world.kind, read_world.database)] * 2
        assert sorted(expr.execute()["r"]) == [5, 6]
        private = read.source.con
    assert id(private) in disconnects
    assert is_closed(private)


@pytest.mark.parametrize("world", (pytest.param("sqlite", id="sqlite"),), indirect=True)
@pytest.mark.parametrize(
    ("env", "flags", "has_pool", "route"),
    (
        pytest.param({}, ("--share-sessions",), True, "reinvoke", id="share"),
        pytest.param({}, (), True, "archive", id="default"),
        pytest.param({"XORQ_SESSION_POOL": "1"}, (), True, "reinvoke", id="env-on"),
        pytest.param({"XORQ_SESSION_POOL": "0"}, (), True, "archive", id="env-off"),
        pytest.param(
            {"XORQ_SESSION_POOL": "1"},
            ("--no-share-sessions",),
            True,
            "archive",
            id="flag-overrides-env",
        ),
        pytest.param(
            {}, ("--share-sessions",), False, "archive-warns", id="share-old-pin"
        ),
        pytest.param(
            {"XORQ_SESSION_POOL": "1"}, (), False, "archive-warns", id="env-on-old-pin"
        ),
    ),
)
def test_a_pooled_single_entry_run_reinvokes_instead_of_the_archive_path(
    world: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    flags: tuple[str, ...],
    has_pool: bool,
    route: str,
) -> None:
    """A single unmodified entry runs from its archive, where ``xorq run``
    has no pool; once the pool is chosen and the entry's pinned xorq has it,
    it re-invokes in the pinned env with the choice as
    ``XORQ_SESSION_POOL=1`` and its output options forwarded (a plain
    ``CliRunner``: the ``runner`` fixture adds --use-this-venv).
    Otherwise it keeps the archive path and warns with the probe's reason.
    The pinned env is probed only when the pool is chosen. That the re-invoked
    ``run --use-this-venv`` then connects once is
    ``test_the_flag_and_env_var_toggle_the_pool``."""
    ran, reinvoked, probed = [], [], []
    monkeypatch.setattr(packager.PackagedRunner, "run", lambda self: ran.append(self))

    def fake_probe(catalog, entries):
        probed.append(entries)
        return None if has_pool else "REASON"

    monkeypatch.setattr(catalog_cli, "_pinned_xorq_pool_absence", fake_probe)

    @contextlib.contextmanager
    def fake_reinvoke(catalog, entries, *inner_args, **uv_kwargs):
        reinvoked.append((inner_args, uv_kwargs))
        yield None, None

    monkeypatch.setattr(catalog_cli, "_uv_reinvoke_xorq_cli", fake_reinvoke)
    out = str(world.tmp_path / "out.csv")
    args = (
        *("--path", str(world.catalog.repo_path), "run", "composed", *flags),
        *("-o", out, "-f", "csv"),
    )
    result = CliRunner().invoke(cli, args, env=env)
    assert result.exit_code == 0, result.output
    match route:
        case "reinvoke":
            assert probed == [("composed",)]
            assert "warning" not in result.stderr
            assert ran == []
            ((inner_args, uv_kwargs),) = reinvoked
            assert _pool_env(uv_kwargs["env_overrides"]) == (
                ("XORQ_SESSION_POOL", "1"),
            )
            assert "--share-sessions" not in inner_args
            assert "--use-this-venv" in inner_args
            pairs = set(zip(inner_args, inner_args[1:]))
            assert "composed" in inner_args
            assert pairs & {("-o", out), ("--output-path", out)}
            assert pairs & {("-f", "csv"), ("--format", "csv")}
        case "archive-warns":
            assert probed == [("composed",)]
            assert "has no effect: REASON" in result.stderr
            assert len(ran) == 1
            assert reinvoked == []
        case "archive":
            assert probed == []
            assert "warning" not in result.stderr
            assert len(ran) == 1
            assert reinvoked == []


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "expected"),
    (
        pytest.param(0, "  --share-sessions / --no-share-sessions", "", None, id="has"),
        pytest.param(0, "  --limit INTEGER", "", "has no session pool", id="lacks"),
        pytest.param(
            2,
            "  --share-sessions",
            "resolving\nerror: no xorq==9.9",
            "exited 2: error: no xorq==9.9); it runs",
            id="failed",
        ),
        pytest.param(1, "", "", "could not tell", id="failed-rc1-no-stderr"),
    ),
)
def test_the_pinned_pool_probe_reads_the_inner_run_help(
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: str,
    stderr: str,
    expected: str | None,
) -> None:
    """The probe runs ``xorq catalog run --help`` in the entries' pinned env,
    captured and unchecked, and finds the pool from the flag's presence; a
    failed probe says it could not tell, with uv's last stderr line, rather
    than reading as no pool."""
    calls = []

    @contextlib.contextmanager
    def fake_reinvoke(catalog, entries, *inner_args, **uv_kwargs):
        calls.append((entries, inner_args, uv_kwargs))
        result = SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)
        yield result, None

    monkeypatch.setattr(catalog_cli, "_uv_reinvoke_xorq_cli", fake_reinvoke)
    absence = catalog_cli._pinned_xorq_pool_absence(None, ("e",))
    match expected:
        case None:
            assert absence is None
        case _:
            assert expected in absence
            assert ("could not tell" in absence) == (returncode != 0)
    assert calls == [
        (
            ("e",),
            ("xorq", "catalog", "run", "--help"),
            {"capture_output": True, "check": False},
        )
    ]


@pytest.mark.parametrize("world", (pytest.param("sqlite", id="sqlite"),), indirect=True)
def test_a_pooled_unbound_entry_reinvokes_without_a_probe(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unbound entry always re-invokes, so the pool choice does not probe
    its pinned env first."""
    probed, reinvoked = [], []
    monkeypatch.setattr(
        catalog_cli,
        "_get_catalog_entry",
        lambda catalog, entry: SimpleNamespace(kind=ExprKind.UnboundExpr),
    )
    monkeypatch.setattr(
        catalog_cli,
        "_pinned_xorq_pool_absence",
        lambda catalog, entries: probed.append(entries),
    )

    @contextlib.contextmanager
    def fake_reinvoke(catalog, entries, *inner_args, **uv_kwargs):
        reinvoked.append(inner_args)
        yield None, None

    monkeypatch.setattr(catalog_cli, "_uv_reinvoke_xorq_cli", fake_reinvoke)
    args = ("--path", str(world.catalog.repo_path), "run", "t0", "--share-sessions")
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert probed == []
    assert len(reinvoked) == 1


@pytest.mark.parametrize("world", (pytest.param("sqlite", id="sqlite"),), indirect=True)
def test_a_pooled_single_entry_load_wraps_on_its_pooled_backend(
    world: SimpleNamespace, connects: list
) -> None:
    del connects[:]
    with SessionPool() as pool:
        expr = world.catalog.load("t0", con_cache=pool)
        assert pool.is_sharing(expr._find_backend())
        assert connects == [(world.kind, world.database)]


@needs_duckdb
def test_a_child_process_does_not_close_its_parents_host(
    memory_world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = SessionPool()
    host = memory_world.catalog.load("a", con_cache=pool)._find_backend()
    assert any(host is pooled for pooled in pool._hosts.values())
    monkeypatch.setattr(compiler.os, "getpid", lambda: -1)
    pool.close()
    assert not is_closed(host.con)


@needs_duckdb
def test_a_child_process_does_not_close_its_parents_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = file_profile("duckdb", unique_database(tmp_path, "duckdb"))
    pool = SessionPool()
    handle = pool.get_con(profile).con
    monkeypatch.setattr(compiler.os, "getpid", lambda: -1)
    pool.close()
    assert not is_closed(handle)


@pytest.mark.parametrize(
    "read_world", (pytest.param("sqlite", id="sqlite"),), indirect=True
)
def test_a_child_process_does_not_close_its_parents_private_connections(
    read_world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = SessionPool()
    expr = read_world.mixed.load_expr(con_cache=pool)
    (read,) = walk_nodes(Read, expr)
    assert not pool.is_sharing(read.source)
    monkeypatch.setattr(compiler.os, "getpid", lambda: -1)
    pool.close()
    assert not is_closed(read.source.con)


@needs_duckdb
def test_duckdb_sharers_keep_their_own_record_batch_reader_state(
    tmp_path: Path,
) -> None:
    profile = file_profile("duckdb", unique_database(tmp_path, "duckdb"))
    with SessionPool() as pool:
        first, second = pool.get_con(profile), pool.get_con(profile)
        (primary,) = pool._shared.values()
        states = tuple(
            backend._record_batch_readers_consumed
            for backend in (primary, first, second)
        )
        assert len(set(map(id, states))) == 3


REINVOKE_CHOICES = pytest.mark.parametrize(
    ("env", "flags", "expected"),
    (
        ({}, (), ()),
        ({"XORQ_SESSION_POOL": "1"}, (), (("XORQ_SESSION_POOL", "1"),)),
        (
            {"XORQ_SESSION_POOL": "1"},
            ("--no-share-sessions",),
            (("XORQ_SESSION_POOL", "0"),),
        ),
        ({}, ("--no-share-sessions",), (("XORQ_SESSION_POOL", "0"),)),
        ({}, ("--share-sessions",), (("XORQ_SESSION_POOL", "1"),)),
    ),
    ids=("nothing", "env-on", "flag-off-over-env", "flag-off", "flag-on"),
)


@REINVOKE_CHOICES
def test_the_choice_reaches_a_reinvoked_run_as_an_environment_override(
    env, flags, expected, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    captured = {}

    @click.command()
    @share_sessions_option
    @click.pass_context
    def cmd(ctx, share_sessions):
        captured["env"] = _share_sessions_env(ctx)

    result = CliRunner().invoke(cmd, list(flags))
    assert result.exit_code == 0, result.output
    assert captured["env"] == expected


@pytest.mark.parametrize("nix", (False, True), ids=("plain", "nix"))
def test_uv_tool_run_sets_overrides_on_a_copy_of_the_environment(
    nix: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packager, "in_nix_shell", lambda: nix)
    monkeypatch.setenv("XORQ_SESSION_POOL", "1")
    monkeypatch.setenv("SESSION_POOL_TEST_KEPT", "yes")
    seen = {}

    def fake_run(args, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(packager.subprocess, "run", fake_run)
    packager.uv_tool_run("xorq", env_overrides=(("XORQ_SESSION_POOL", "0"),))
    assert seen["env"]["XORQ_SESSION_POOL"] == "0"
    assert seen["env"]["SESSION_POOL_TEST_KEPT"] == "yes"
    assert os.environ["XORQ_SESSION_POOL"] == "1"  # xorq-style: disable=os-environ


@pytest.mark.parametrize("world", ("sqlite",), indirect=True)
@REINVOKE_CHOICES
def test_a_reinvoked_run_cached_pools_by_the_environment_alone(
    world, connects, env, flags, expected, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --use-this-venv, run-cached re-invokes the entry's pinned
    xorq. The re-invoked command never carries the flag, which a pinned
    xorq older than the option would refuse; the choice travels in the
    environment, and an inner process of this xorq (run here in-process,
    in the environment it would get) pools by it alone."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    inner = []

    def run_inner(*args, env_overrides=(), **kwargs):
        assert args[:2] == ("xorq", "catalog")
        del connects[:]
        result = CliRunner().invoke(cli, list(args[2:]), env=dict(env_overrides))
        inner.append(SimpleNamespace(args=args, env=env_overrides, result=result))
        inner[-1].connects = tuple(connects)
        return SimpleNamespace(returncode=result.exit_code, stdout="", stderr="")

    monkeypatch.setattr(packager, "uv_tool_run", run_inner)
    # no --use-this-venv: the re-invoke path
    outer = CliRunner().invoke(
        cli,
        [
            "--path",
            str(world.catalog.repo_path),
            "run-cached",
            "composed",
            "--cache-type",
            "snapshot",
            "--cache-dir",
            str(world.tmp_path / "cache"),
            *flags,
            "-o",
            "-",
            "-f",
            "csv",
        ],
    )
    assert outer.exit_code == 0, outer.output
    (ran,) = inner
    assert ran.result.exit_code == 0, ran.result.output
    assert not {"--share-sessions", "--no-share-sessions"} & set(ran.args)
    assert _pool_env(ran.env) == expected
    pooled = expected == (("XORQ_SESSION_POOL", "1"),)
    assert len(ran.connects) == (1 if pooled else N_TABLES)


@needs_duckdb
@pytest.mark.parametrize("read_world", ("duckdb",), indirect=True)
def test_a_read_on_a_duckdb_cursor_keeps_sharing(read_world, connects) -> None:
    """A duckdb sharer's TEMP objects live on its own cursor, so its Read
    creates nothing another sharer sees: no private connection needed."""
    with SessionPool() as pool:
        expr = read_world.mixed.load_expr(con_cache=pool)
        backends = pooled_sources(expr, read_world.kind)
        assert len(backends) == 2
        assert all(pool.is_sharing(backend) for backend in backends)
        assert connects == [(read_world.kind, read_world.database)]
        assert sorted(expr.execute()["r"]) == [5, 6]
