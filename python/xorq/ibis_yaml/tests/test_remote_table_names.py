from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
import yaml12

import xorq.api as xo
import xorq.vendor.ibis.expr.operations as ops
from xorq.caching.strategy import SnapshotStrategy
from xorq.common.utils.node_utils import find_by_expr_hash
from xorq.common.utils.provenance_utils import get_expr_hash
from xorq.ibis_yaml.compiler import build_expr, load_expr
from xorq.ibis_yaml.enums import DumpFiles


pytestmark = pytest.mark.sqlite


Pair = tuple[xo.Table, xo.Table]


@pytest.fixture
def database(tmp_path: Path) -> str:
    path = str(tmp_path / "t.db")
    xo.sqlite.connect(path).create_table(
        "t", pd.DataFrame({"a": (1, 2, 3, 3), "b": (2, 3, 1, 9)})
    )
    return path


def _on_one_connection(database: str) -> Pair:
    # two into_backend calls of one table: two RemoteTables, one token
    con, into = xo.sqlite.connect(database), xo.connect()
    return tuple(con.table("t").into_backend(into) for _ in range(2))


def _on_two_connections(database: str) -> Pair:
    # the shape of an entry composed from two loads of one upstream
    into = xo.connect()
    return tuple(
        xo.sqlite.connect(database).table("t").into_backend(into) for _ in range(2)
    )


PAIRS = (
    pytest.param(_on_one_connection, id="one-connection"),
    pytest.param(_on_two_connections, id="two-connections"),
)

CORRELATED = (
    pytest.param(
        lambda left, right: left.filter((right.b == left.a).any()), id="exists"
    ),
    pytest.param(
        lambda left, right: left.filter(right.filter(right.b == left.a).count() > 0),
        id="count",
    ),
)


def _rows(expr: xo.Expr) -> tuple[tuple, ...]:
    return tuple(sorted(map(tuple, expr.execute().to_numpy().tolist())))


def _remote_table_names(build_path: Path) -> tuple[str, ...]:
    nodes = yaml12.parse_yaml((build_path / DumpFiles.expr).read_text())["definitions"][
        "nodes"
    ]
    return tuple(
        node["table"] for node in nodes.values() if node["op"] == "RemoteTable"
    )


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("correlate", CORRELATED)
def test_a_correlated_subquery_between_two_remote_tables_loads_its_rows(
    pair: Callable[[str], Pair],
    correlate: Callable[[xo.Table, xo.Table], xo.Expr],
    database: str,
    tmp_path: Path,
) -> None:
    # named by token alone, the two loaded as one table and the subquery
    # compared each row with itself: no rows
    expr = correlate(*pair(database))
    live = _rows(expr)
    assert live
    assert _rows(load_expr(build_expr(expr, builds_dir=tmp_path / "b"))) == live


@pytest.mark.parametrize("pair", PAIRS)
def test_two_remote_tables_of_one_token_rebuild_alike(
    pair: Callable[[str], Pair], database: str, tmp_path: Path
) -> None:
    left, right = pair(database)
    expr = left.filter((right.b == left.a).any())
    first = build_expr(expr, builds_dir=tmp_path / "first")
    second = build_expr(load_expr(first), builds_dir=tmp_path / "second")
    # the build tokenizes its normalized expression, so read the token back
    (token, ordinal) = _remote_table_names(first)
    assert ordinal == f"{token}_1"
    assert (second / DumpFiles.expr).read_text() == (first / DumpFiles.expr).read_text()
    assert get_expr_hash(expr) == first.name == second.name


@pytest.mark.parametrize(
    "searched",
    (
        pytest.param(lambda expr, build_path: expr, id="live"),
        pytest.param(lambda expr, build_path: load_expr(build_path), id="loaded"),
    ),
)
def test_a_hash_from_expr_yaml_finds_a_node_over_the_second_remote_table(
    searched: Callable[[xo.Expr, Path], xo.Expr], database: str, tmp_path: Path
) -> None:
    # the ordinal counts the whole expression, and a node hashed on its own
    # has no first twin: a node_hash holding the ordinal found nothing
    left, right = _on_one_connection(database)
    over_second = right.filter(right.b > 1)
    expr = left.join(over_second, left.a == over_second.b)
    build_path = build_expr(expr, builds_dir=tmp_path / "b")
    nodes = yaml12.parse_yaml((build_path / DumpFiles.expr).read_text())["definitions"][
        "nodes"
    ]
    (node_hash,) = (
        node["node_hash"] for node in nodes.values() if node["op"] == "Filter"
    )
    found = find_by_expr_hash(
        searched(expr, build_path),
        node_hash,
        typs=(ops.Filter,),
        strategy=SnapshotStrategy(),
    )
    assert isinstance(found, ops.Filter)


def test_a_self_join_of_one_remote_table_keeps_one_name(
    database: str, tmp_path: Path
) -> None:
    left, _ = _on_one_connection(database)
    expr = left.join(left.view(), "a")
    build_path = build_expr(expr, builds_dir=tmp_path / "b")
    (name,) = _remote_table_names(build_path)
    assert "_" not in name
    assert _rows(load_expr(build_path)) == _rows(expr)
