import asyncio
import itertools
from pathlib import Path

import pandas as pd
import pytest
from attrs import frozen

import xorq.api as xo
import xorq.vendor.ibis.expr.operations as ops
import xorq.vendor.ibis.expr.schema as sch
from xorq.backends._lazy import LazyBackend
from xorq.backends.sqlite import Backend as SqliteBackend
from xorq.caching.strategy import SnapshotStrategy, snapshot_normalize_read
from xorq.common.exceptions import XorqError
from xorq.common.utils.caching_utils import (
    _bind_connect_arguments,
    _ConnectConfig,
    _profile_order,
    database_key,
    find_backend,
    get_xorq_cache_dir,
)
from xorq.common.utils.dasher import with_caches
from xorq.common.utils.dasher._opaque import (
    _expr_normalize_memo,
    _parent_token_memo,
)
from xorq.common.utils.dasher._relations import _dt_normalize_memo, _normalize_read_xorq
from xorq.common.utils.session_utils import is_in_memory_duckdb
from xorq.common.utils.tests._test_helpers import FakeRead
from xorq.config import default_backend
from xorq.flight.backend import Backend as FlightBackend
from xorq.ibis_yaml.compiler import _clone_backend_with_profile
from xorq.vendor.ibis.backends.profiles import Profile


def test_default_caching_dir():
    actual_dir = get_xorq_cache_dir()
    assert actual_dir is not None
    assert isinstance(actual_dir, Path)

    assert actual_dir.match("**/.cache/xorq/")


# --- database_key / find_backend -------------------------------------------


@pytest.fixture
def sqlite_file(tmp_path):
    """A sqlite file holding tables ``l`` and ``r``."""
    path = str(tmp_path / "one.sqlite")
    seed = xo.sqlite.connect(path)
    seed.create_table("l", pd.DataFrame({"id": [1], "v": [10]}))
    seed.create_table("r", pd.DataFrame({"id": [1], "w": [20]}))
    return path


def test_database_key_shared_by_connections_to_one_file(sqlite_file):
    first, second = (xo.sqlite.connect(sqlite_file) for _ in range(2))
    assert first is not second
    assert database_key(first) == database_key(second)


# Spellings of one sqlite file; ``relative`` assumes the cwd is the file's dir.
CONNECTION_FORMS = {
    "positional": lambda path: xo.sqlite.connect(path),
    "keyword": lambda path: xo.sqlite.connect(database=path),
    "path-object": lambda path: xo.sqlite.connect(Path(path)),
    "relative": lambda path: xo.sqlite.connect(Path(path).name),
    "profile-get-con": lambda path: xo.sqlite.connect(path)._profile.get_con(),
    "lazy-profile-get-con": lambda path: xo.sqlite.connect(path)._profile.get_con(
        lazy=True
    ),
}


@pytest.mark.parametrize("form", tuple(CONNECTION_FORMS))
def test_one_sqlite_file_is_one_database_however_connected(
    sqlite_file, monkeypatch, form
):
    """One file named positionally, by keyword, as a Path, relatively or
    through its profile is one database: same key, and a join runs."""
    monkeypatch.chdir(Path(sqlite_file).parent)
    reference = xo.sqlite.connect(sqlite_file)
    other = CONNECTION_FORMS[form](sqlite_file)

    assert database_key(other) == database_key(reference)
    expr = reference.table("l").join(other.table("r"), "id")
    assert find_backend(expr.op())[0] is min(
        (reference, other), key=lambda con: con._profile.idx
    )
    if form != "path-object":  # a Path in a profile does not tokenize (pre-existing)
        assert expr.to_pyarrow().to_pylist() == [{"id": 1, "v": 10, "w": 20}]


def test_database_key_leaves_a_lazy_backend_unconnected(sqlite_file):
    lazy = xo.sqlite.connect(sqlite_file)._profile.get_con(lazy=True)
    assert database_key(lazy) == database_key(xo.sqlite.connect(sqlite_file))
    assert not lazy.is_connected


@pytest.mark.parametrize("same_file", (True, False), ids=("same-file", "two-files"))
def test_database_key_resolves_env_references(
    sqlite_file, tmp_path, monkeypatch, same_file
):
    """Profiles keep ``${ENV}`` references; the key uses what they resolve to."""
    other_file = sqlite_file if same_file else str(tmp_path / "other.sqlite")
    monkeypatch.setenv("XORQ_TEST_DB_ONE", sqlite_file)
    monkeypatch.setenv("XORQ_TEST_DB_TWO", other_file)
    one, two = (
        Profile(con_name="sqlite", kwargs_tuple=(("database", ref),)).get_con(lazy=True)
        for ref in ("${XORQ_TEST_DB_ONE}", "${XORQ_TEST_DB_TWO}")
    )
    assert (database_key(one) == database_key(two)) is same_file
    assert database_key(one) == database_key(xo.sqlite.connect(sqlite_file))
    assert not (one.is_connected or two.is_connected)


def test_database_key_reads_a_string_port_as_its_profile_does():
    """connect_env passes ``port="8080"``; Profile.from_con records 8080, so a
    catalog-loaded connection passes an int. Both are one database."""
    pytest.importorskip("trino")
    trino_backend = pytest.importorskip("xorq.backends.trino").Backend
    # constructing a backend object records its arguments without connecting
    live = trino_backend(host="h", port="8080", user="u", database="c", schema="s")
    from_profile = live._profile.get_con(lazy=True)

    assert database_key(live) == database_key(from_profile)
    assert not from_profile.is_connected


@frozen
class _FrozenHoldingList:
    items: list


def test_database_key_hashes_arguments_that_claim_to_be_hashable(sqlite_file):
    """A frozen attrs class holding a list passes isinstance(_, Hashable) yet
    fails to hash; find_backend puts keys in a frozenset."""
    lazy = Profile(
        con_name="sqlite",
        kwargs_tuple=(
            ("database", sqlite_file),
            ("type_map", _FrozenHoldingList(["x"])),
        ),
    ).get_con(lazy=True)
    assert hash(database_key(lazy))
    assert not lazy.is_connected


def test_database_key_names_a_missing_env_variable_only(monkeypatch):
    monkeypatch.delenv("XORQ_TEST_UNSET_DB", raising=False)
    lazy = Profile(
        con_name="sqlite",
        kwargs_tuple=(("database", "${XORQ_TEST_UNSET_DB}"), ("type_map", None)),
    ).get_con(lazy=True)
    with pytest.raises(XorqError, match="'XORQ_TEST_UNSET_DB'.* not set"):
        database_key(lazy)


def test_connect_config_repr_hides_resolved_secrets(monkeypatch):
    monkeypatch.setenv("XORQ_TEST_SECRET", "s3cret-value")
    lazy = Profile(
        con_name="snowflake",
        kwargs_tuple=(
            ("account", "acct"),
            ("user", "u"),
            ("password", "${XORQ_TEST_SECRET}"),
        ),
    ).get_con(lazy=True)
    config = _ConnectConfig.from_backend(lazy)
    assert ("password", "s3cret-value") in config.kwargs_tuple
    assert "s3cret-value" not in repr(config)
    assert "s3cret-value" not in str(config)


def test_database_key_of_from_connection_backends_is_their_connection():
    """from_connection records no connect arguments, so every trino backend
    built from a connection had one key; each is now its own connection.
    Trino stores the connection without using it, so a stand-in will do."""
    pytest.importorskip("trino")
    trino_backend = pytest.importorskip("xorq.backends.trino").Backend

    first, second = (trino_backend.from_connection(object()) for _ in range(2))
    assert database_key(first) != database_key(second)
    assert database_key(first)[0] == "session"


@pytest.mark.parametrize(
    ("change", "same"),
    (((), True), ((("role", "OTHER"),), False), ((("warehouse", "OTHER"),), False)),
    ids=("same-config", "other-role", "other-warehouse"),
)
def test_database_key_separates_roles_and_warehouses(change, same):
    """By design, one database through another role or warehouse
    is another key; computing it neither connects nor calls the network."""
    base = {
        "account": "acct",
        "user": "u",
        "database": "DB",
        "schema": "S",
        "warehouse": "WH",
        "role": "R",
    }
    first, second = (
        Profile(con_name="snowflake", kwargs_tuple=tuple(kwargs.items())).get_con(
            lazy=True
        )
        for kwargs in (base, base | dict(change))
    )
    assert (database_key(first) == database_key(second)) is same
    assert not (first.is_connected or second.is_connected)


def test_database_key_differs_across_sessions():
    """A session-held backend holds its own tables: same config, different key."""
    first, second = xo.connect(), xo.connect()
    assert database_key(first) != database_key(second)


def test_find_backend_raises_on_two_databases(sqlite_file, tmp_path):
    other_path = str(tmp_path / "two.sqlite")
    xo.sqlite.connect(other_path).create_table(
        "r", pd.DataFrame({"id": [1], "w": [-1]})
    )
    expr = (
        xo.sqlite.connect(sqlite_file)
        .table("l")
        .join(xo.sqlite.connect(other_path).table("r"), "id")
    )
    with pytest.raises(XorqError, match="2 different databases"):
        find_backend(expr.op())


@pytest.mark.parametrize("order", tuple(itertools.permutations(range(3))))
def test_find_backend_picks_min_idx_connection_of_one_database(sqlite_file, order):
    """Connections to one database are interchangeable; the earliest profile
    wins whatever order the expression reads them in."""
    cons = tuple(xo.sqlite.connect(sqlite_file) for _ in range(3))
    first, second, third = (cons[i] for i in order)
    expr = (
        first.table("l")
        .join(second.table("r"), "id")
        .join(third.table("l").select("id", z="v"), "id")
    )
    backend, has_unbound = find_backend(expr.op())
    assert backend is min(cons, key=lambda con: con._profile.idx)
    assert backend is cons[0]
    assert not has_unbound


def test_database_key_repr_hides_resolved_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key itself, not only the config inside it, keeps secrets out of its
    repr: a failing key comparison prints both keys."""
    monkeypatch.setenv("XORQ_TEST_SECRET", "s3cret-value")
    lazy = Profile(
        con_name="snowflake",
        kwargs_tuple=(
            ("account", "acct"),
            ("user", "u"),
            ("password", "${XORQ_TEST_SECRET}"),
        ),
    ).get_con(lazy=True)
    assert "s3cret-value" not in repr(database_key(lazy))


# Each opens a database private to its connection.
IN_MEMORY_FORMS = {
    "sqlite-default": lambda: xo.sqlite.connect(),
    "sqlite-empty": lambda: xo.sqlite.connect(""),
    "sqlite-memory": lambda: xo.sqlite.connect(":memory:"),
    "sqlite-uri-memory": lambda: xo.sqlite.connect("file::memory:", uri=True),
    "duckdb-default": lambda: xo.duckdb.connect(),
    "duckdb-memory": lambda: xo.duckdb.connect(":memory:"),
}


@pytest.mark.parametrize("form", tuple(IN_MEMORY_FORMS))
def test_database_key_keeps_in_memory_databases_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """Two in-memory sqlite or duckdb connections hold different tables under
    one config, so each is its own session, never one file in the cwd."""
    monkeypatch.chdir(tmp_path)
    first, second = (IN_MEMORY_FORMS[form]() for _ in range(2))
    first_key, second_key = database_key(first), database_key(second)
    assert first_key[0] == second_key[0] == "session"
    assert first_key != second_key


@pytest.mark.parametrize(
    "database",
    (pytest.param(":memory:", id="str"), pytest.param(Path(":memory:"), id="path")),
)
def test_is_in_memory_duckdb_reads_a_path_by_its_string(database: str | Path) -> None:
    profile = Profile(con_name="duckdb", kwargs_tuple=(("database", database),))
    assert is_in_memory_duckdb(profile)


def test_find_backend_raises_on_no_backends_without_a_default() -> None:
    with pytest.raises(XorqError, match=r"^Expression depends on no backends$"):
        find_backend(xo.literal(1).op())


def test_find_backend_returns_the_default_for_no_backends_when_asked() -> None:
    assert find_backend(xo.literal(1).op(), use_default=True) == (
        default_backend(),
        False,
    )


def test_find_backend_runs_over_profile_less_backends_of_one_database() -> None:
    """Two flight backends with one config are one database and have no
    profile: find_backend picks one of them rather than raising."""
    schema = sch.Schema({"id": "int64"})
    one, two = FlightBackend(), FlightBackend()
    left, right = (
        ops.DatabaseTable(
            name=name, schema=schema, source=con, namespace=ops.Namespace()
        ).to_expr()
        for con, name in ((one, "l"), (two, "r"))
    )
    backend, has_unbound = find_backend(left.join(right, "id").op())
    assert backend is one or backend is two
    assert not has_unbound


def test_profile_order_puts_a_profile_less_backend_last(sqlite_file: str) -> None:
    """Profile.from_con records no profile for a flight backend."""
    flight = FlightBackend()
    assert flight._profile is None
    profiled = xo.sqlite.connect(sqlite_file)
    assert _profile_order(flight) > _profile_order(profiled)


def test_database_key_reads_a_string_port_as_an_int() -> None:
    """connect_env passes ``port="8080"``, a catalog-loaded profile 8080."""
    pytest.importorskip("trino")
    trino_backend = pytest.importorskip("xorq.backends.trino").Backend
    as_str, as_int = (
        trino_backend(host="h", port=port, user="u", database="c", schema="s")
        for port in ("8080", 8080)
    )
    assert database_key(as_str) == database_key(as_int)


def test_database_key_shared_by_a_clone_of_a_session() -> None:
    """A clone shares its original's ``con``, so its session and its tables."""
    original = xo.connect()
    clone = _clone_backend_with_profile(original, original._profile)
    assert clone is not original
    assert database_key(clone) == database_key(original)


class _NoKwargsBackend:
    def do_connect(self, database: str | None = None) -> None:
        pass


def test_bind_connect_arguments_keeps_arguments_do_connect_rejects() -> None:
    """Arguments that do not bind are keyed as passed, not raised on."""
    assert _bind_connect_arguments(_NoKwargsBackend, (), {"bogus": 1}) == {
        "args": (),
        "bogus": 1,
    }


def test_database_key_resolves_env_references_in_positional_arguments(
    sqlite_file: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XORQ_TEST_DB_ONE", sqlite_file)
    lazy = LazyBackend(SqliteBackend().connect, "${XORQ_TEST_DB_ONE}")
    assert database_key(lazy) == database_key(xo.sqlite.connect(sqlite_file))
    assert not lazy.is_connected


def test_database_key_follows_a_symlink_to_the_file(
    sqlite_file: str, tmp_path: Path
) -> None:
    link = tmp_path / "link.sqlite"
    link.symlink_to(sqlite_file)
    assert database_key(xo.sqlite.connect(str(link))) == database_key(
        xo.sqlite.connect(sqlite_file)
    )


# --- SnapshotStrategy.normalize_backend ------------------------------------


@pytest.mark.parametrize("name", ["pandas", "duckdb", "datafusion", "xorq_datafusion"])
def test_snapshot_normalize_backend_in_memory(name):
    """In-memory backends get structure-only (name, None) normalization."""

    class InMemoryBackend:
        pass

    InMemoryBackend.name = name
    assert SnapshotStrategy.normalize_backend(InMemoryBackend()) == (name, None)


def test_snapshot_normalize_backend_remote_falls_through():
    """Remote backends are NOT whitelisted — they fall through to
    data-sensitive HASHER.normalize so different connections produce
    distinct tokens.  We verify the fall-through happened (i.e. the
    fast-path early-return for in-memory backends did NOT fire) rather
    than coupling to xorq_dasher's specific error wording.
    """

    class RemoteBackend:
        name = "postgres"

    # If the in-memory whitelist matched, normalize_backend would return a
    # ``(name, None)`` tuple here.  Falling through to HASHER.normalize on
    # an unregistered fake class raises *some* exception — we accept any.
    with pytest.raises(Exception):  # noqa: B017, PT011
        SnapshotStrategy.normalize_backend(RemoteBackend())


# --- _normalize_read_xorq / snapshot_normalize_read ------------------------


def test_normalize_read_xorq_multi_element_paths(tmp_path):
    """_normalize_read_xorq should handle multi-element path lists the
    same way snapshot_normalize_read does, without raising.
    """
    f1 = tmp_path / "a.parquet"
    f2 = tmp_path / "b.parquet"
    f1.write_bytes(b"data-a")
    f2.write_bytes(b"data-b")

    def fake_normalize_method(p):
        return (("file", str(p)),)

    read = FakeRead([str(f1), str(f2)], normalize_method=fake_normalize_method)

    snap_result = snapshot_normalize_read(read)
    assert snap_result[0] == "snapshot_normalize_read"

    result = _normalize_read_xorq(read)
    assert result[0] == "xorq.Read"
    assert len(result[2]) == 2


def test_normalize_read_xorq_single_path(tmp_path):
    """Single-element path lists already work — regression guard."""
    f = tmp_path / "test.parquet"
    f.write_bytes(b"data")
    path_str = str(f)

    def fake_normalize_method(p):
        return (("file", str(p)),)

    read = FakeRead([path_str], normalize_method=fake_normalize_method)

    snap_result = snapshot_normalize_read(read)
    assert ("path", path_str) in snap_result[2]

    result = _normalize_read_xorq(read)
    assert result[0] == "xorq.Read"


# --- normalization_context installs per-call dasher memos -------------------


def test_normalization_context_installs_per_call_memos():
    """normalization_context must install the three per-call dasher memos
    (_parent_token_memo, _expr_normalize_memo, _dt_normalize_memo) so
    callers that bypass @with_caches still get memoized tokenization."""
    assert _parent_token_memo.get() is None
    assert _expr_normalize_memo.get() is None
    assert _dt_normalize_memo.get() is None

    t = xo.memtable({"a": [1, 2, 3]})
    strategy = SnapshotStrategy()

    with strategy.normalization_context(t) as local:
        assert _parent_token_memo.get() is not None
        assert _expr_normalize_memo.get() is not None
        assert _dt_normalize_memo.get() is not None

        local.tokenize(t)

        assert len(_parent_token_memo.get()) > 0 or len(_expr_normalize_memo.get()) > 0

    assert _parent_token_memo.get() is None
    assert _expr_normalize_memo.get() is None
    assert _dt_normalize_memo.get() is None


# --- with_caches generator / coroutine support ------------------------------


def test_with_caches_sync_generator():
    """with_caches must keep memos alive across yield in sync generators."""

    @with_caches
    def _gen():
        yield 42

    assert _parent_token_memo.get() is None
    items = []
    for item in _gen():
        assert _parent_token_memo.get() is not None
        items.append(item)
    assert items == [42]
    assert _parent_token_memo.get() is None


def test_with_caches_async_generator():
    """with_caches must keep memos alive across yield in async generators."""

    @with_caches
    async def _async_gen():
        yield 42

    async def _run():
        assert _parent_token_memo.get() is None
        items = []
        async for item in _async_gen():
            assert _parent_token_memo.get() is not None
            items.append(item)
        assert items == [42]
        assert _parent_token_memo.get() is None

    asyncio.run(_run())


def test_with_caches_coroutine():
    """with_caches must install memos for plain async def coroutines."""

    @with_caches
    async def _coro():
        assert _parent_token_memo.get() is not None
        return 42

    async def _run():
        assert _parent_token_memo.get() is None
        result = await _coro()
        assert result == 42
        assert _parent_token_memo.get() is None

    asyncio.run(_run())
