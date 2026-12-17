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
from xorq.backends.duckdb import Backend as DuckDBBackend
from xorq.backends.snowflake import Backend as SnowflakeBackend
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


MAKE_CON = pytest.mark.parametrize(
    "make_con",
    (
        sqlite_file,
        lambda tmp_path: with_table(xo.sqlite.connect()),
        lambda tmp_path: with_table(xo.duckdb.connect()),
        lambda tmp_path: with_table(xo.connect()),
    ),
    ids=("sqlite-file", "sqlite-memory", "duckdb", "xorq"),
)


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


def test_backend_without_con_is_still_rebuilt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchanged (xorq#m1e6): pandas holds no ``.con``, so its clone is the
    reconstruction ``copy`` makes."""
    copied = []
    monkeypatch.setattr(copy_module, "copy", lambda x: copied.append(x) or copy(x))
    con = xo.pandas.connect({"t": pd.DataFrame({"a": [1]})})
    cloned = _clone_backend_with_profile(con, con._profile.clone(idx=5))

    assert copied == [con]
    assert type(cloned) is type(con)
    assert cloned is not con
    assert cloned._profile.idx == 5
    assert cloned.dictionary is con.dictionary


def test_lazy_backend_is_still_copied(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unchanged: a ``LazyBackend`` holds no ``.con`` of its own (its
    ``__class__`` reports the wrapped backend's), so it goes through ``copy``."""
    copied = []
    monkeypatch.setattr(copy_module, "copy", lambda x: copied.append(x) or copy(x))
    lazy = LazyBackend(DuckDBBackend().connect, database=":memory:")
    lazy.list_tables()
    assert "con" not in vars(lazy)

    cloned = _clone_backend_with_profile(lazy, lazy._profile.clone(idx=4))

    assert copied == [lazy]
    assert type(cloned) is LazyBackend
    assert cloned is not lazy
    assert cloned.con is lazy.con
    assert cloned._profile.idx == 4


def test_the_counter_sees_the_reconnecting_clone(
    tmp_path: Path, connects: list[BaseBackend]
) -> None:
    """Guards the counter: the clone this replaces does show up in it."""
    con = sqlite_file(tmp_path)
    del connects[:]
    cloned = reconnecting_clone(con, con._profile.clone(idx=9))
    assert len(connects) == 1
    assert isinstance(cloned, SqliteBackend)
