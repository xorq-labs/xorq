"""``normalize_profiles`` clones a backend without opening a connection."""

from __future__ import annotations

import copy as copy_module
from copy import copy
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import xorq.api as xo
from xorq.backends._lazy import LazyBackend
from xorq.backends.sqlite import Backend as SqliteBackend
from xorq.common.utils.graph_utils import replace_sources
from xorq.common.utils.provenance_utils import get_expr_hash
from xorq.ibis_yaml.compiler import _clone_backend_with_profile, normalize_profiles
from xorq.vendor.ibis.backends import BaseBackend


def reconnecting_clone(backend: BaseBackend, profile: Any) -> BaseBackend:
    """The clone before this change: ``copy`` connects, then ``.con`` is replaced."""
    cloned = copy(backend)
    cloned._profile = profile
    cloned.con = backend.con
    return cloned


def sqlite_file(tmp_path: Path) -> BaseBackend:
    con = xo.sqlite.connect(str(tmp_path / "db.sqlite"))
    con.create_table("t", pd.DataFrame({"a": [1, 2]}))
    return con


def with_table(con: BaseBackend) -> BaseBackend:
    con.create_table("t", pd.DataFrame({"a": [1, 2]}))
    return con


def duckdb_memory(tmp_path: Path) -> BaseBackend:
    """duckdb is an extra: without it, its cases skip rather than fail to collect."""
    pytest.importorskip("duckdb")
    return with_table(xo.duckdb.connect())


MAKE_CON = pytest.mark.parametrize(
    "make_con",
    (
        sqlite_file,
        lambda tmp_path: with_table(xo.sqlite.connect()),
        duckdb_memory,
        lambda tmp_path: with_table(xo.connect()),
    ),
    ids=("sqlite-file", "sqlite-memory", "duckdb", "xorq"),
)
# backends whose disconnect() closes ``.con``
MAKE_CLOSABLE_CON = pytest.mark.parametrize(
    "make_con", (sqlite_file, duckdb_memory), ids=("sqlite-file", "duckdb")
)


@pytest.fixture
def sqlite_connects(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The database of every sqlite ``do_connect``, the call a lazy backend
    makes on first use."""
    seen = []
    do_connect = SqliteBackend.do_connect

    def counted(self, database=None, **kwargs):
        seen.append(database)
        return do_connect(self, database, **kwargs)

    monkeypatch.setattr(SqliteBackend, "do_connect", counted)
    return seen


@pytest.fixture
def copied(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every object ``copy.copy`` is called on."""
    seen = []
    monkeypatch.setattr(copy_module, "copy", lambda x: seen.append(x) or copy(x))
    return seen


def lazy_sqlite(tmp_path: Path) -> LazyBackend:
    """An unconnected lazy backend whose profile is known before it connects,
    as ``Profile.get_con(lazy=True)`` makes one."""
    return sqlite_file(tmp_path)._profile.get_con(lazy=True)


@pytest.fixture
def connects(monkeypatch: pytest.MonkeyPatch) -> list[BaseBackend]:
    """Every backend that connects, whatever its class."""
    seen = []
    reconnect = BaseBackend.reconnect

    def counted(self):
        seen.append(self)
        return reconnect(self)

    monkeypatch.setattr(BaseBackend, "reconnect", counted)
    return seen


@MAKE_CON
def test_clone_shares_the_connection_and_opens_none(
    make_con, tmp_path: Path, connects: list[BaseBackend]
) -> None:
    con = make_con(tmp_path)
    profile = con._profile.clone(idx=con._profile.idx + 7)
    del connects[:]

    cloned = _clone_backend_with_profile(con, profile)

    assert connects == []
    assert type(cloned) is type(con)
    assert cloned is not con
    assert cloned.con is con.con
    assert cloned._profile == profile
    assert con._profile != profile
    assert "t" in cloned.list_tables()
    assert cloned.list_tables() == con.list_tables()


@MAKE_CON
def test_clone_hashes_as_the_reconnecting_clone_did(make_con, tmp_path: Path) -> None:
    """The build hash does not move: a backend's token reads ``.con`` or its
    profile, and both clones carry the same ones."""
    con = make_con(tmp_path)
    expr = con.table("t").mutate(b=1)
    # idx 0 is canonical for a single backend, so hashing clones nothing more
    profile = con._profile.clone(idx=0)
    before, after = (
        get_expr_hash(replace_sources({id(con): clone(con, profile)}, expr))
        for clone in (reconnecting_clone, _clone_backend_with_profile)
    )
    assert before == after


@MAKE_CON
def test_a_table_created_on_the_clone_is_seen_by_the_original(
    make_con, tmp_path: Path
) -> None:
    con = make_con(tmp_path)
    cloned = _clone_backend_with_profile(con, con._profile.clone(idx=3))

    cloned.create_table("u", pd.DataFrame({"b": [1]}))

    assert "u" in con.list_tables()


@MAKE_CLOSABLE_CON
def test_disconnecting_the_clone_closes_the_shared_connection(
    make_con, tmp_path: Path
) -> None:
    con = make_con(tmp_path)
    cloned = _clone_backend_with_profile(con, con._profile.clone(idx=3))

    cloned.disconnect()

    with pytest.raises(Exception, match="(?i)closed"):
        con.con.execute("SELECT 1")


def test_normalize_profiles_opens_no_connection(
    tmp_path: Path, connects: list[BaseBackend]
) -> None:
    con = sqlite_file(tmp_path)
    expr = con.table("t")
    assert con._profile.idx != 0
    del connects[:]

    normalized = normalize_profiles(expr)

    (cloned,) = normalized.ls.backends
    assert cloned._profile.idx == 0
    assert cloned.con is con.con
    assert connects == []


def test_snowflake_clone_does_not_log_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snowflake's ``do_connect`` is the login. A backend that never connected
    stands in for a live one: the clone must not reach ``do_connect`` at all."""
    # The module imports without the snowflake extra (it imports the connector
    # inside functions, not at module level), so this test runs there too;
    # nothing here
    # connects. importorskip covers an install that cannot import it at all.
    SnowflakeBackend = pytest.importorskip("xorq.backends.snowflake").Backend

    logins = []
    monkeypatch.setattr(
        SnowflakeBackend, "do_connect", lambda self, **kwargs: logins.append(kwargs)
    )
    con = SnowflakeBackend(account="acct", user="me")
    con.con = session = object()

    cloned = _clone_backend_with_profile(con, con._profile.clone(idx=3))

    assert logins == []
    assert type(cloned) is SnowflakeBackend
    assert cloned.con is session
    assert cloned._profile.idx == 3


def test_backend_without_con_is_still_rebuilt(copied: list[Any]) -> None:
    """Unchanged: pandas holds no ``.con``, so its clone is the reconstruction
    ``copy`` makes."""
    con = xo.pandas.connect({"t": pd.DataFrame({"a": [1]})})
    cloned = _clone_backend_with_profile(con, con._profile.clone(idx=5))

    assert copied == [con]
    assert type(cloned) is type(con)
    assert cloned is not con
    assert cloned._profile.idx == 5
    assert cloned.dictionary is con.dictionary


def test_connected_lazy_clone_wraps_a_clone_sharing_the_connection(
    tmp_path: Path, sqlite_connects: list[str], copied: list[Any]
) -> None:
    lazy = lazy_sqlite(tmp_path)
    lazy.list_tables()
    original = lazy._profile
    profile = original.clone(idx=original.idx + 4)
    del sqlite_connects[:]

    cloned = _clone_backend_with_profile(lazy, profile)

    assert sqlite_connects == []
    assert copied == []
    assert type(cloned) is LazyBackend
    assert cloned is not lazy
    assert cloned.is_connected
    assert cloned.con is lazy.con
    assert cloned._profile == profile
    assert lazy._profile == original
    assert cloned.list_tables() == lazy.list_tables()


def test_unconnected_lazy_clone_stays_unconnected_until_used(
    tmp_path: Path, sqlite_connects: list[str], copied: list[Any]
) -> None:
    lazy = lazy_sqlite(tmp_path)
    original = lazy._profile
    profile = original.clone(idx=original.idx + 4)
    del sqlite_connects[:]

    cloned = _clone_backend_with_profile(lazy, profile)

    assert sqlite_connects == []
    assert copied == []
    assert type(cloned) is LazyBackend
    assert not cloned.is_connected
    assert not lazy.is_connected
    assert cloned._profile == profile
    assert lazy._profile == original

    assert "t" in cloned.list_tables()
    assert len(sqlite_connects) == 1
    assert cloned._profile == profile
    assert not lazy.is_connected
    assert lazy._profile == original


def test_the_counter_sees_the_reconnecting_clone(
    tmp_path: Path, connects: list[BaseBackend]
) -> None:
    """Guards the counter: the clone this replaces does show up in it."""
    con = sqlite_file(tmp_path)
    del connects[:]
    cloned = reconnecting_clone(con, con._profile.clone(idx=9))
    assert len(connects) == 1
    assert isinstance(cloned, SqliteBackend)
