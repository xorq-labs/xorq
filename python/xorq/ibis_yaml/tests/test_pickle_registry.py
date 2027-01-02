from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.compute as pc
import pytest
import yaml12

import xorq.api as xo
import xorq.expr.datatypes as dt
import xorq.expr.udf as udf
from xorq.backends.xorq_datafusion import connect as xo_connect
from xorq.expr.relations import FlightExpr, flight_udxf
from xorq.flight import FlightServer
from xorq.ibis_yaml.build_format import parse_build_format_version
from xorq.ibis_yaml.common import (
    PICKLE_REF_PREFIX,
    Pickled,
    Registry,
    TranslationContext,
    deserialize_callable,
    translate_from_yaml,
    translate_to_yaml,
    unpickled_callable,
)
from xorq.ibis_yaml.compiler import build_expr, load_expr
from xorq.ibis_yaml.enums import DumpFiles, RegistryEnum


# where expr.yaml keeps a pickle, by op
PICKLE_KEYS = {
    "Callable": ("pickled_fn",),
    "ScalarUDF": ("pickle",),
    "FlightUDXF": ("udxf", "make_server", "make_connection"),
    "FlightExpr": ("make_server", "make_connection"),
}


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


def _add_c(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(c=df.a + df.b)


def _exchange(table: xo.Table) -> xo.Expr:
    schema = _table().schema()
    return flight_udxf(
        table,
        process_df=_add_c,
        maybe_schema_in=schema,
        maybe_schema_out=schema | xo.schema({"c": "float64"}),
        name="add_c",
    )


def _flight_udxf_once() -> xo.Expr:
    return _exchange(_table())


def _flight_udxf_twice() -> xo.Expr:
    # each call makes an exchanger of its own; its server and connection
    # makers are one in both nodes
    t = _table()
    return _exchange(t).union(_exchange(t.filter(t.a > 1)))


def _serve(table: xo.Table, **makers: Callable) -> xo.Expr:
    unbound = xo.table(_table().schema(), name="unbound")
    return FlightExpr.from_exprs(
        table, unbound.mutate(c=unbound.a + 1), name="plus_one", **makers
    ).to_expr()


# FlightExpr.from_exprs makes a missing server or connection maker
# FlightServer or xo_connect, so a load that drops the pickled ones still
# yields callables: these name what the build wrote
def _make_server(*args: Any, **kwargs: Any) -> FlightServer:
    return FlightServer(*args, **kwargs)


def _make_connection(*args: Any, **kwargs: Any) -> Any:
    return xo_connect(*args, **kwargs)


def _flight_expr_twice() -> xo.Expr:
    t = _table()
    return _serve(t).union(_serve(t.filter(t.a > 1)))


# expressions that repeat a pickle, checked as written: two flight_udxf
# over one memtable, and a FlightExpr in a union, do not run live
REPEATING = (
    pytest.param(_scalar_udf_twice, id="scalar-udf"),
    pytest.param(_expr_udf_twice, id="expr-udf"),
    pytest.param(_flight_udxf_twice, id="flight-udxf"),
    pytest.param(_flight_expr_twice, id="flight-expr"),
)

# expressions run after a load
RUNNING = (
    pytest.param(_scalar_udf_twice, id="scalar-udf"),
    pytest.param(_expr_udf_twice, id="expr-udf"),
    pytest.param(_flight_udxf_once, id="flight-udxf"),
)


def _document(build_path: Path) -> dict:
    return yaml12.parse_yaml((build_path / DumpFiles.expr).read_text())


def _pickle_values(obj) -> Iterator[str]:
    match obj:
        case dict():
            yield from (obj[key] for key in PICKLE_KEYS.get(obj.get("op"), ()))
            yield from (
                value for child in obj.values() for value in _pickle_values(child)
            )
        case list():
            yield from (value for child in obj for value in _pickle_values(child))
        case _:
            return


def _node_pickles(build_path: Path) -> tuple[str, ...]:
    # a node may sit inline: a Flight op in a RemoteTable's remote expression,
    # or in the root expression
    document = _document(build_path)
    return tuple(
        _pickle_values(
            [document["definitions"][RegistryEnum.nodes], document["expression"]]
        )
    )


def _rows(expr: xo.Expr) -> pd.DataFrame:
    return expr.execute().sort_values(list(expr.columns)).reset_index(drop=True)


@pytest.fixture
def inline_build(monkeypatch: pytest.MonkeyPatch) -> Callable[[xo.Expr, Path], Path]:
    """A build that writes each pickle where its node uses it, as builds
    made before the registry held them did."""

    def build(expr: xo.Expr, builds_dir: Path) -> Path:
        with monkeypatch.context() as patch:
            patch.setattr(Registry, "register_pickle", lambda self, pickled: pickled)
            return build_expr(expr, builds_dir=builds_dir)

    return build


@pytest.mark.parametrize("make_expr", REPEATING)
def test_a_callable_in_many_nodes_is_stored_once(
    make_expr: Callable[[], xo.Expr], inline_build, tmp_path: Path
) -> None:
    expr = make_expr()
    # A build loads itself to record its cache key, and unpickling a class
    # pickled by value updates that class in this process, so a callable's
    # pickle can differ between the first build and later ones (the build id
    # does not). Build once first, so the two compared builds pickle alike.
    build_expr(expr, builds_dir=tmp_path / "first")
    inline = _node_pickles(inline_build(expr, tmp_path / "inline"))
    build_path = build_expr(expr, builds_dir=tmp_path / "registry")
    refs = _node_pickles(build_path)
    pickles = _document(build_path)["definitions"][RegistryEnum.pickles]
    # each node names its pickle, and each pickle is stored once
    assert len(refs) == len(inline) > len(set(inline))
    assert set(refs) == set(pickles)
    assert sorted(pickles.values()) == sorted(set(inline))


@pytest.mark.parametrize("make_expr", RUNNING)
def test_a_build_with_its_pickles_stored_once_loads(
    make_expr: Callable[[], xo.Expr], tmp_path: Path
) -> None:
    expr = make_expr()
    build_path = build_expr(expr, builds_dir=tmp_path / "registry")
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


@pytest.mark.parametrize("make_expr", RUNNING)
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


# the first build format whose reader resolves definitions.pickles
PICKLES_FORMAT_VERSION = 2


def test_a_build_with_pickles_records_a_format_that_reads_them(
    tmp_path: Path,
) -> None:
    build_path = build_expr(_scalar_udf_twice(), builds_dir=tmp_path / "b")
    assert RegistryEnum.pickles in _document(build_path)["definitions"]
    metadata = (build_path / DumpFiles.build_metadata).read_bytes()
    assert parse_build_format_version(metadata) >= PICKLES_FORMAT_VERSION


def test_a_flight_expr_build_loads_its_callables(tmp_path: Path) -> None:
    # its rows would come back the same through the default makers too, so
    # the load is checked by the makers it resolves. No test here runs a loaded
    # FlightExpr (RUNNING has none), so an edit to flight_expr_from_yaml that
    # keeps the makers but mangles its expressions passes this file;
    # test_flight_udxf.py's test_flight_expr runs one loaded by from_yaml, but
    # none runs one loaded from a build on disk or with its pickles inline
    expr = _serve(_table(), make_server=_make_server, make_connection=_make_connection)
    op = load_expr(build_expr(expr, builds_dir=tmp_path / "b")).op()
    assert op.make_server.__qualname__ == _make_server.__qualname__
    assert op.make_connection.__qualname__ == _make_connection.__qualname__


@pytest.mark.parametrize(
    "make_context",
    (
        pytest.param(TranslationContext, id="context"),
        pytest.param(lambda: None, id="none"),
    ),
)
def test_a_dangling_pickle_ref_raises_as_other_refs_do(
    make_context: Callable[[], TranslationContext | None],
) -> None:
    context = make_context()
    with pytest.raises(
        ValueError,
        match="ref pickle_deadbeef not found in definitions for which=pickles",
    ):
        unpickled_callable("pickle_deadbeef", context)


def test_a_callable_translated_without_a_context_stays_inline() -> None:
    def add_one(x: int) -> int:
        return x + 1

    pickled_fn = translate_to_yaml(add_one, None)["pickled_fn"]
    assert not pickled_fn.startswith(PICKLE_REF_PREFIX)
    assert deserialize_callable(pickled_fn)(1) == 2
    # hashed as a context's ref is: tuplify reads the content_hash
    ref = translate_to_yaml(add_one, TranslationContext())["pickled_fn"]
    assert isinstance(pickled_fn, Pickled)
    assert pickled_fn.content_hash == ref.content_hash


def test_a_callable_translated_without_a_context_reads_without_one() -> None:
    def add_one(x: int) -> int:
        return x + 1

    loaded = translate_from_yaml(translate_to_yaml(add_one, None), None)
    assert loaded(1) == 2
