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
from xorq.vendor.ibis.expr.types.core import ExprMetadata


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


def test_a_build_that_cannot_load_itself_records_the_key_as_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It warns, and the key is then the handed expression's: for two reads of
    one file, which bundling merges on load, not the loaded form's."""
    orders = _orders(tmp_path)
    left, right = (
        deferred_read_parquet(orders, xo.connect(), table_name="orders")
        for _ in range(2)
    )
    expr = left.join(right, "shop", rname="{name}_r")
    loaded = build_expr(expr, builds_dir=tmp_path / "loaded")
    loaded_key = json.loads((loaded / "expr_metadata.json").read_text())["cache_keys"]
    keyed = []
    from_expr = ExprMetadata.from_expr

    def spy(expr: object, key_expr: object = None) -> ExprMetadata:
        keyed.append((expr, key_expr))
        return from_expr(expr, key_expr=key_expr)

    def refuse(self: compiler.ExprLoader, **kwargs: object) -> None:
        raise RuntimeError("no loading here")

    monkeypatch.setattr(compiler.ExprLoader, "load_expr", refuse)
    monkeypatch.setattr(ExprMetadata, "from_expr", staticmethod(spy))
    with pytest.warns(
        UserWarning, match="Recording the cache key of the expression as built"
    ):
        path = build_expr(expr, builds_dir=tmp_path / "builds")
    monkeypatch.undo()

    recorded = json.loads((path / "expr_metadata.json").read_text())["cache_keys"]
    ((as_built, key_expr),) = keyed
    assert key_expr is None
    assert recorded["key"] == from_expr(as_built).projected_cache_key.key
    assert recorded["key"] != loaded_key["key"]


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
