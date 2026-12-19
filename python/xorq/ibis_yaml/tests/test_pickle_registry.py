from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pytest
import yaml12

import xorq.api as xo
import xorq.expr.datatypes as dt
import xorq.expr.udf as udf
import xorq.ibis_yaml.common as common
from xorq.ibis_yaml.compiler import build_expr, load_expr
from xorq.ibis_yaml.enums import DumpFiles, RegistryEnum


# where expr.yaml keeps a pickle: a Callable's, a ScalarUDF's
PICKLE_KEYS = {"Callable": "pickled_fn", "ScalarUDF": "pickle"}


def _table() -> xo.Table:
    return xo.memtable({"a": (1.0, 2.0, 3.0), "b": (4.0, 5.0, 6.0)}, name="t")


def _scalar_udf_twice() -> xo.Expr:
    @xo.udf.scalar.pyarrow
    def double(x: dt.float64) -> dt.float64:
        return pc.multiply(x, 2.0)

    t = _table()
    return t.mutate(x=double(t.a), y=double(t.b))


def _expr_udf_twice() -> xo.Expr:
    # roc's shape: one ExprScalarUDF over two relations, its fn and
    # post_process_fn written in each node's meta
    t = _table()
    scale = udf.make_pandas_expr_udf(
        computed_kwargs_expr=udf.agg.pandas_df(
            lambda df: udf.wrap_model(df["a"].sum()),
            schema=t.schema(),
            return_type=dt.binary,
            name="sum_a",
        ).on_expr(t),
        fn=lambda model, df: df["b"] * model["model"],
        schema=t.schema(),
        return_type=dt.float64,
        name="scale_b",
    )
    above = t.filter(t.a > 1)
    return t.mutate(v=scale.on_expr(t)).union(above.mutate(v=scale.on_expr(above)))


REPEATING = (
    pytest.param(_scalar_udf_twice, id="scalar-udf"),
    pytest.param(_expr_udf_twice, id="expr-udf"),
)


def _document(build_path: Path) -> dict:
    return yaml12.parse_yaml((build_path / DumpFiles.expr).read_text())


def _pickle_values(obj) -> Iterator[str]:
    match obj:
        case dict():
            if (key := PICKLE_KEYS.get(obj.get("op"))) is not None:
                yield obj[key]
            yield from (
                value for child in obj.values() for value in _pickle_values(child)
            )
        case list():
            yield from (value for child in obj for value in _pickle_values(child))
        case _:
            return


def _node_pickles(build_path: Path) -> tuple[str, ...]:
    return tuple(
        _pickle_values(_document(build_path)["definitions"][RegistryEnum.nodes])
    )


def _rows(expr: xo.Expr) -> pd.DataFrame:
    return expr.execute().sort_values(list(expr.columns)).reset_index(drop=True)


@pytest.fixture
def inline_build(monkeypatch: pytest.MonkeyPatch) -> Callable[[xo.Expr, Path], Path]:
    """A build that writes each pickle where its node uses it, as builds
    made before the registry held them did."""

    def build(expr: xo.Expr, builds_dir: Path) -> Path:
        with monkeypatch.context() as patch:
            patch.setattr(common, "register_pickled", lambda pickled, context: pickled)
            return build_expr(expr, builds_dir=builds_dir)

    return build


@pytest.mark.parametrize("make_expr", REPEATING)
def test_a_callable_in_many_nodes_is_stored_once(
    make_expr: Callable[[], xo.Expr], inline_build, tmp_path: Path
) -> None:
    expr = make_expr()
    inline = _node_pickles(inline_build(expr, tmp_path / "inline"))
    build_path = build_expr(expr, builds_dir=tmp_path / "registry")
    refs = _node_pickles(build_path)
    pickles = _document(build_path)["definitions"][RegistryEnum.pickles]
    # each node names its pickle, and each pickle is stored once
    assert len(refs) == len(inline) > len(set(inline))
    assert set(refs) == set(pickles)
    assert sorted(pickles.values()) == sorted(set(inline))
    pd.testing.assert_frame_equal(_rows(load_expr(build_path)), _rows(expr))


@pytest.mark.parametrize("make_expr", REPEATING)
def test_the_registry_moves_no_hash(
    make_expr: Callable[[], xo.Expr], inline_build, tmp_path: Path
) -> None:
    expr = make_expr()
    inline = inline_build(expr, tmp_path / "inline")
    registry = build_expr(expr, builds_dir=tmp_path / "registry")

    def node_hashes(build_path: Path) -> dict[str, str]:
        nodes = _document(build_path)["definitions"][RegistryEnum.nodes]
        return {ref: node["node_hash"] for ref, node in nodes.items()}

    assert registry.name == inline.name
    assert node_hashes(registry) == node_hashes(inline)


@pytest.mark.parametrize("make_expr", REPEATING)
def test_a_build_with_its_pickles_inline_still_loads(
    make_expr: Callable[[], xo.Expr], inline_build, tmp_path: Path
) -> None:
    expr = make_expr()
    build_path = inline_build(expr, tmp_path / "inline")
    assert RegistryEnum.pickles not in _document(build_path)["definitions"]
    pd.testing.assert_frame_equal(_rows(load_expr(build_path)), _rows(expr))


def test_a_build_without_callables_writes_no_pickles(tmp_path: Path) -> None:
    t = _table()
    build_path = build_expr(t.mutate(c=t.a + t.b), builds_dir=tmp_path / "b")
    assert RegistryEnum.pickles not in _document(build_path)["definitions"]
