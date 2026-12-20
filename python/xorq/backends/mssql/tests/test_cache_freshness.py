"""The data-sensitive cache key of a SQL Server table, live (kata 6wbd).

The key is the table's change-tracking state (see ``_FRESHNESS_QUERY`` in
``xorq.common.utils.mssql_utils``). These tests run in a database of their
own, created with change tracking on and dropped afterwards, so the shared
``ibis_testing`` database is never altered.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pyarrow as pa
import pytest

import xorq.api as xo
from xorq.backends.mssql import Backend
from xorq.caching import ParquetCache, SourceCache
from xorq.caching.storage import ParquetStorage, SourceStorage
from xorq.common.utils.dasher import HASHER
from xorq.common.utils.mssql_utils import MSSQLFreshnessUnavailable
from xorq.vendor.ibis import util
from xorq.vendor.ibis.expr import types as ir


@pytest.fixture(scope="module")
def tracked_database(con: Backend) -> Iterator[str]:
    name = util.gen_name("xorq_ct")
    con.raw_sql(f"CREATE DATABASE [{name}]").close()
    con.raw_sql(
        f"ALTER DATABASE [{name}] SET CHANGE_TRACKING = ON "
        f"(CHANGE_RETENTION = 2 DAYS, AUTO_CLEANUP = ON)"
    ).close()
    yield name
    con.raw_sql(
        f"ALTER DATABASE [{name}] SET SINGLE_USER WITH ROLLBACK IMMEDIATE; "
        f"DROP DATABASE [{name}]"
    ).close()


@pytest.fixture(scope="module")
def tcon(mssql_settings: dict, tracked_database: str) -> Iterator[Backend]:
    tcon = xo.mssql.connect(**(mssql_settings | {"database": tracked_database}))
    yield tcon
    tcon.disconnect()


def run(con: Backend, *statements: str) -> None:
    for statement in statements:
        con.raw_sql(statement).close()


@pytest.fixture
def make_tracked(tcon: Backend) -> Callable[..., ir.Table]:
    """A fresh ``(id int PRIMARY KEY, x int)`` table holding ``rows``, with
    change tracking enabled after the rows are loaded, unless ``tracked`` is
    False."""

    def make(rows=((1, 1), (2, 2), (3, 3)), tracked: bool = True) -> ir.Table:
        name = util.gen_name("ct")
        run(tcon, f"CREATE TABLE [{name}] (id int PRIMARY KEY, x int)")
        if rows:
            values = ", ".join(f"({i}, {x})" for i, x in rows)
            run(tcon, f"INSERT INTO [{name}] VALUES {values}")
        if tracked:
            run(tcon, f"ALTER TABLE [{name}] ENABLE CHANGE_TRACKING")
        return tcon.table(name)

    return make


def key(table: ir.Table) -> str:
    return HASHER.tokenize(table.op())


@pytest.mark.parametrize(
    "statement",
    (
        pytest.param("INSERT INTO [{t}] VALUES (4, 4)", id="insert"),
        pytest.param("UPDATE [{t}] SET x = 10 WHERE id = 1", id="update"),
        pytest.param("DELETE FROM [{t}] WHERE id = 3", id="delete"),
        pytest.param("TRUNCATE TABLE [{t}]", id="truncate"),
        pytest.param(
            "MERGE [{t}] AS d USING (SELECT 2 AS id) AS s ON d.id = s.id "
            "WHEN MATCHED THEN UPDATE SET x = 20;",
            id="merge",
        ),
    ),
)
def test_a_write_changes_the_key(
    tcon: Backend, make_tracked: Callable, statement: str
) -> None:
    """Right after ENABLE CHANGE_TRACKING, so min-valid = current version: the
    TRUNCATE case is the one the version counters alone miss."""
    t = make_tracked()
    before = key(t)
    run(tcon, statement.format(t=t.op().name))
    assert key(t) != before


def test_a_write_after_other_writes_changes_the_key(
    tcon: Backend, make_tracked: Callable
) -> None:
    t = make_tracked()
    name = t.op().name
    keys = [key(t)]
    for statement in (
        f"INSERT INTO [{name}] VALUES (4, 4)",
        f"UPDATE [{name}] SET x = 10 WHERE id = 1",
        f"DELETE FROM [{name}] WHERE id = 3",
        f"TRUNCATE TABLE [{name}]",
        f"INSERT INTO [{name}] VALUES (1, 1), (2, 2), (3, 3)",
    ):
        run(tcon, statement)
        keys.append(key(t))
    # the last state holds the same rows as the first; a fresh key anyway
    assert len(set(keys)) == len(keys)


def test_a_bulk_load_changes_the_key(tcon: Backend, make_tracked: Callable) -> None:
    """The path xorq itself writes with: ADBC bulk ingest."""
    t = make_tracked()
    before = key(t)
    tcon.read_record_batches(
        pa.table({"id": [7, 8], "x": [7, 8]}), t.op().name, mode="append"
    )
    assert key(t) != before


def test_a_read_does_not_change_the_key(make_tracked: Callable) -> None:
    t = make_tracked()
    before = key(t)
    assert len(t.execute()) == 3
    assert t.x.sum().execute() == 6
    assert key(t) == before


def test_a_rolled_back_write_does_not_change_the_key(
    tcon: Backend, make_tracked: Callable
) -> None:
    t = make_tracked()
    before = key(t)
    run(tcon, f"BEGIN TRAN; INSERT INTO [{t.op().name}] VALUES (9, 9); ROLLBACK")
    assert key(t) == before


def test_a_write_while_tracking_was_off_changes_the_key(
    tcon: Backend, make_tracked: Callable
) -> None:
    """Disable, write, re-enable: neither version moves; modify_date does."""
    t = make_tracked()
    name = t.op().name
    before = key(t)
    run(
        tcon,
        f"ALTER TABLE [{name}] DISABLE CHANGE_TRACKING",
        f"UPDATE [{name}] SET x = 99",
        f"ALTER TABLE [{name}] ENABLE CHANGE_TRACKING",
    )
    assert key(t) != before


def test_a_dropped_and_recreated_table_gets_a_new_key(
    tcon: Backend, make_tracked: Callable
) -> None:
    t = make_tracked()
    name = t.op().name
    before = key(t)
    run(
        tcon,
        f"DROP TABLE [{name}]",
        f"CREATE TABLE [{name}] (id int PRIMARY KEY, x int)",
        f"INSERT INTO [{name}] VALUES (1, 1), (2, 2), (3, 3)",
        f"ALTER TABLE [{name}] ENABLE CHANGE_TRACKING",
    )
    assert key(tcon.table(name)) != before


def test_a_table_in_another_database_is_keyed_in_its_own(
    con: Backend, tcon: Backend, tracked_database: str, make_tracked: Callable
) -> None:
    """Read from ``ibis_testing`` with a three-part name: the change-tracking
    version is per database, so the probe runs in the table's."""
    name = make_tracked().op().name
    t = con.table(name, database=(tracked_database, "dbo"))
    before = key(t)
    run(tcon, f"INSERT INTO [{name}] VALUES (4, 4)")
    assert key(t) != before


def test_an_untracked_table_is_refused(make_tracked: Callable) -> None:
    t = make_tracked(tracked=False)
    with pytest.raises(MSSQLFreshnessUnavailable, match="change tracking is not"):
        key(t)


def test_a_view_is_refused(tcon: Backend, make_tracked: Callable) -> None:
    t = make_tracked()
    view = util.gen_name("ct_view")
    run(tcon, f"CREATE VIEW [{view}] AS SELECT * FROM [{t.op().name}]")
    with pytest.raises(MSSQLFreshnessUnavailable, match="not a user table"):
        key(tcon.table(view))


def _counting_puts(monkeypatch: pytest.MonkeyPatch, cls: type) -> list[str]:
    puts = []
    real_put = cls.put

    def put(self, key, value, parquet_metadata=None):
        puts.append(key)
        return real_put(self, key, value, parquet_metadata=parquet_metadata)

    monkeypatch.setattr(cls, "put", put)
    return puts


@pytest.mark.parametrize(
    ("make_cache", "storage_cls"),
    (
        pytest.param(
            lambda tcon, tmp_path: ParquetCache.from_kwargs(relative_path=tmp_path),
            ParquetStorage,
            id="ParquetCache",
        ),
        pytest.param(
            lambda tcon, tmp_path: SourceCache.from_kwargs(source=tcon),
            SourceStorage,
            id="SourceCache",
        ),
    ),
)
def test_a_freshness_cache_hits_until_the_table_changes(
    tcon: Backend,
    make_tracked: Callable,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_cache: Callable,
    storage_cls: type,
) -> None:
    puts = _counting_puts(monkeypatch, storage_cls)
    t = make_tracked()
    cached = t.x.sum().name("total").as_table().cache(make_cache(tcon, tmp_path))
    assert cached.execute()["total"].item() == 6
    assert cached.execute()["total"].item() == 6
    assert len(puts) == 1
    run(tcon, f"UPDATE [{t.op().name}] SET x = 10 WHERE id = 1")
    assert cached.execute()["total"].item() == 15
    assert len(puts) == 2
