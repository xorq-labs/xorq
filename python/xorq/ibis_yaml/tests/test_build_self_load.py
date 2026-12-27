"""A build loads itself to record the cache key a run of it computes.

The load reuses the build's own connections, except one holding a table the
build bundles, which the load would rehydrate that table on. A build that
cannot load itself records the key of the expression it was handed, with a
warning.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import xorq.api as xo
import xorq.ibis_yaml.compiler as compiler
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.ibis_yaml.compiler import build_expr


def _orders(tmp_path: Path) -> Path:
    path = tmp_path / "orders.parquet"
    pd.DataFrame({"shop": ["a", "b", "c"], "amount": [1.0, 20.0, 30.0]}).to_parquet(
        path
    )
    return path


@pytest.mark.parametrize(
    "database", (pytest.param("file", id="file"), pytest.param(":memory:", id="memory"))
)
def test_a_build_leaves_the_callers_duckdb_table_as_it_was(
    tmp_path: Path, database: str
) -> None:
    """The build loads itself to record its key, and a load rehydrates a
    bundled table as a view of the bundle on the connection it loads with:
    never the caller's."""
    con = xo.duckdb.connect(str(tmp_path / "x.ddb") if database == "file" else database)
    con.create_table("live", pd.DataFrame({"n": [1, 2]}))
    t = con.table("live")

    build_expr(t.filter(t.n > 0), builds_dir=tmp_path / "builds")

    kinds = con.raw_sql(
        "select table_type from information_schema.tables where table_name = 'live'"
    ).fetchall()
    assert kinds == [("BASE TABLE",)]
    con.raw_sql("insert into live values (3)")
    assert t.count().execute() == 3


def test_a_build_that_cannot_load_itself_warns_and_records_no_basis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key is then the handed expression's, under no stated basis."""
    t = deferred_read_parquet(_orders(tmp_path), xo.connect(), table_name="orders")

    def refuse(self: compiler.ExprLoader, **kwargs: object) -> None:
        raise RuntimeError("no loading here")

    monkeypatch.setattr(compiler.ExprLoader, "load_expr", refuse)
    with pytest.warns(
        UserWarning, match="Recording the cache key of the expression as built"
    ):
        path = build_expr(t.filter(t.amount > 2), builds_dir=tmp_path / "builds")
    monkeypatch.undo()

    metadata = json.loads((path / "expr_metadata.json").read_text())
    assert metadata["cache_keys"]["key"].startswith("xorq_cache-snapshot-")
    assert "cache_key_basis" not in metadata


def test_a_build_loads_itself_on_its_own_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The self-load is handed connections rather than opening its own for every
    source; this pins only that some are handed, not which ones."""
    con = xo.connect()
    t = deferred_read_parquet(_orders(tmp_path), con, table_name="orders")
    handed = []
    hydrate = compiler.hydrate_cons

    def spy(*args: object, cons: dict | None = None, **kwargs: object) -> dict:
        handed.append(cons or {})
        return hydrate(*args, cons=cons, **kwargs)

    monkeypatch.setattr(compiler, "hydrate_cons", spy)
    build_expr(t.filter(t.amount > 2), builds_dir=tmp_path / "builds")

    assert any(handed)
