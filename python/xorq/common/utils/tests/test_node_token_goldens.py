"""Golden node_token per op type: a yaml handler edit that rehashes an op fails here.

A node's identity is its handler's output (``xorq.common.utils.content_hash``),
so adding, renaming or reordering a key in any ``*_to_yaml`` handler rehashes
that op and every ancestor. Each case below builds an expression holding the
op and pins ``content_hash`` (the ``node_hash`` view) of every node of that
type in it, less subtypes that have their own case, one golden file per case.
Values whose handler no node case reaches (numpy scalars, a RandomState, an
sklearn estimator, ...) are pinned directly, as the token of their translation
(``VALUES``).

Every op type with its own ``translate_to_yaml`` handler has a case
(``test_every_dedicated_handler_has_a_golden``), and every registered handler
but the refusing fallback runs under some case
(``test_every_handler_is_reached_by_a_case``). Every line and branch of
those handlers, and of the helpers in ``HELPERS``, runs under some case, less
refusals and the statements in ``UNCOVERED``
(``test_every_handler_path_runs_under_a_case``, branch coverage: a path that
runs is reached, not thereby pinned, and a decision inside one line is not
seen: an untaken arm of a conditional expression, an or-pattern alternative,
a boolean operator's short circuit, a comprehension filter). The generic
``ops.Node`` handler is covered by a sample of the ops it serializes. Cases avoid machine-local values (absolute
paths, tmp dirs) in what reaches a token.

The ops in ``PER_PYTHON`` keep one golden per Python version, and
``--snapshot-update`` rewrites only the running version's file. Regenerate
deliberately, only when a rehash is the point of the change, on every
supported version::

    for v in 3.10 3.11 3.12 3.13; do
        uv run --isolated --python "$v" --group test pytest \
            python/xorq/common/utils/tests/test_node_token_goldens.py --snapshot-update
    done

A version with no file fails until one is generated on it.
"""

from __future__ import annotations

import ast
import datetime
import decimal
import functools
import inspect
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import coverage
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pytest
import toolz

import xorq.api as xo
import xorq.expr.datatypes as dt
import xorq.ibis_yaml.common
import xorq.ibis_yaml.translate  # registers the yaml handlers
import xorq.ibis_yaml.utils
import xorq.vendor.ibis.expr.operations as ops
from xorq.caching import (
    ParquetCache,
    ParquetSnapshotCache,
    ParquetTTLSnapshotCache,
    SourceCache,
    SourceSnapshotCache,
)
from xorq.common.utils.content_hash import content_hash
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.common.utils.graph_utils import walk_nodes
from xorq.common.utils.inspect_utils import get_python_version_no_dot
from xorq.expr import udf
from xorq.expr.operations import NamedScalarParameter
from xorq.expr.relations import (
    CachedNode,
    CacheTag,
    FlightExpr,
    FlightUDXF,
    HashingTag,
    PyIcebergTable,
    Read,
    RemoteTable,
    Tag,
    TeeNode,
    flight_expr,
    flight_udxf,
)
from xorq.ibis_yaml.common import TranslationContext, node_token, translate_to_yaml
from xorq.vendor import ibis
from xorq.vendor.ibis.common.collections import FrozenDict
from xorq.writes import (
    BackendWriteThrough,
    ParquetWriteThrough,
    ThreadedBackendWriteThrough,
    WritePrimaryWriteThrough,
)


if TYPE_CHECKING:
    from pytest_snapshot.plugin import Snapshot


SCHEMA = {"a": "int64", "b": "string", "c": "float64", "d": "date"}


def _t() -> ibis.Expr:
    return ibis.table(SCHEMA, name="t")


def _df() -> pd.DataFrame:
    return pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})


def _db_table() -> ibis.Expr:
    return xo.connect().create_table("db", _df())


def _remote_twins() -> ibis.Expr:
    table, into = _db_table(), xo.connect()
    return table.into_backend(into).union(table.into_backend(into))


def _tt() -> ibis.Expr:
    return ibis.table({"tm": "time"}, name="tt")


# The UDF goldens also pin this module's name and the helpers' qualnames
# (the UDF handler writes op.__module__, and the callable is tokenized):
# renaming or moving this file, or renaming a helper, moves them.
@xo.udf.scalar.pyarrow
def _add_two(x: dt.int64) -> dt.int64:
    return pc.add(x, 2)


def _agg_udf() -> ibis.Expr:
    t = _db_table()

    @udf.agg.pandas_df(schema=t.schema(), return_type=dt.int64, name="my_sum")
    def my_sum(frame):
        return frame["a"].sum()

    return t.aggregate(s=my_sum.on_expr(t))


def _expr_scalar_udf() -> ibis.Expr:
    base = xo.memtable(pd.DataFrame({"x": [1.0, 2.0]}), name="base")
    other = xo.memtable(pd.DataFrame({"x": [1.0, 2.0]}), name="other")

    @udf.agg.pandas_df(schema=other.schema(), return_type=dt.float64, name="my_sum")
    def my_sum(frame):
        return frame["x"].astype(float).sum()

    predict = udf.make_pandas_expr_udf(
        computed_kwargs_expr=my_sum.on_expr(other).name("my_sum").as_table(),
        fn=lambda value, frame, **kw: frame["x"] + float(value),
        schema=base.schema(),
        name="add_sum",
        return_type=dt.float64,
        post_process_fn=toolz.identity,
    )
    return base.mutate(out=predict.on_expr(base))


def _join() -> ibis.Expr:
    t = _t()
    u = ibis.table({"a": "int64", "e": "string"}, name="u")
    return t.join(u, "a")


def _cache_tag() -> ibis.Expr:
    # a pinned cache: built directly, as pinning needs a materialized cache
    t = _db_table()
    cache = ParquetCache.from_kwargs(relative_path="cache", source=xo.connect())
    return CacheTag(
        schema=t.schema(), parent=t.op(), uncached=t.op(), cache=cache
    ).to_expr()


def _bundled_read() -> ibis.Expr:
    expr = deferred_read_parquet(
        "s3://bucket/r.parquet",
        con=xo.connect(),
        table_name="r",
        schema=xo.schema({"a": "int64"}),
    )
    read_kwargs = dict(expr.op().read_kwargs) | {
        "hash_path": "/build/database_tables/r.parquet",
        "read_path": "database_tables/r.parquet",
        "relocatable": True,
    }
    return expr.op().copy(read_kwargs=tuple(read_kwargs.items())).to_expr()


def _window() -> ibis.Expr:
    t = _t()
    return t.mutate(s=t.a.sum().over(group_by=t.b, order_by=t.c, rows=(-2, 0)))


# (id, op type, builder): the id names the op; one golden file per id
CORPUS: tuple[tuple[str, type, Callable[[], ibis.Expr]], ...] = (
    # --- leaves ---
    ("UnboundTable", ops.UnboundTable, _t),
    (
        "InMemoryTable",
        ops.InMemoryTable,
        lambda: xo.memtable(_df(), name="m"),
    ),
    ("DatabaseTable", ops.DatabaseTable, _db_table),
    # a snapshot pin, built directly: binding one needs no iceberg catalog
    (
        "DatabaseTable-snapshot",
        ops.DatabaseTable,
        lambda: PyIcebergTable(
            name="ice",
            schema=xo.schema({"a": "int64"}),
            source=xo.connect(),
            namespace=ops.Namespace(),
            snapshot_id=7,
        ).to_expr(),
    ),
    (
        "Read",
        Read,
        lambda: deferred_read_parquet(
            "s3://bucket/r.parquet",
            con=xo.connect(),
            table_name="r",
            schema=xo.schema({"a": "int64"}),
        ),
    ),
    # bundled into a build: the registry writes read_path over hash_path, so
    # the machine-local hash_path does not reach the token
    ("Read-bundled", Read, _bundled_read),
    # --- relations ---
    ("Filter", ops.Filter, lambda: _t().filter(_t().a > 1)),
    ("Project", ops.Project, lambda: _t().select("a", y=_t().c * 2)),
    (
        "Aggregate",
        ops.Aggregate,
        lambda: _t().aggregate(by="b", n=_t().a.sum()),
    ),
    ("JoinChain", ops.JoinChain, _join),
    ("JoinReference", ops.JoinReference, _join),
    ("SelfReference", ops.SelfReference, lambda: _t().view()),
    ("DropColumns", ops.DropColumns, lambda: _t().drop("b")),
    ("Union", ops.Union, lambda: _t().union(_t())),
    ("Intersection", ops.Intersection, lambda: _t().intersect(_t())),
    ("Difference", ops.Difference, lambda: _t().difference(_t())),
    ("Sort", ops.Sort, lambda: _t().order_by(_t().a.desc())),
    ("Limit", ops.Limit, lambda: _t().limit(5, offset=1)),
    ("Distinct", ops.Distinct, lambda: _t().distinct()),
    # reaches the float handler through its fraction
    ("Sample", ops.Sample, lambda: _t().sample(0.25, seed=1)),
    # --- tags, caches, side effects ---
    ("Tag", Tag, lambda: _t().tag("v1", extra="x")),
    ("HashingTag", HashingTag, lambda: _t().hashing_tag("v1")),
    (
        "CachedNode",
        CachedNode,
        lambda: _db_table().cache(
            ParquetCache.from_kwargs(relative_path="cache", source=xo.connect())
        ),
    ),
    ("CacheTag", CacheTag, _cache_tag),
    (
        "CachedNode-SourceCache",
        CachedNode,
        lambda: _db_table().cache(SourceCache.from_kwargs(source=xo.connect())),
    ),
    (
        "CachedNode-ParquetSnapshotCache",
        CachedNode,
        lambda: _db_table().cache(
            ParquetSnapshotCache.from_kwargs(relative_path="cache", source=xo.connect())
        ),
    ),
    (
        "CachedNode-ParquetTTLSnapshotCache",
        CachedNode,
        lambda: _db_table().cache(
            ParquetTTLSnapshotCache.from_kwargs(
                relative_path="cache",
                source=xo.connect(),
                ttl=datetime.timedelta(hours=1),
            )
        ),
    ),
    (
        "CachedNode-SourceSnapshotCache",
        CachedNode,
        lambda: _db_table().cache(SourceSnapshotCache.from_kwargs(source=xo.connect())),
    ),
    (
        "TeeNode",
        TeeNode,
        lambda: _db_table().tee(ParquetWriteThrough(path="out.parquet")),
    ),
    (
        "TeeNode-BackendWriteThrough",
        TeeNode,
        lambda: _db_table().tee(
            BackendWriteThrough(con=xo.connect(), table_name="sink")
        ),
    ),
    (
        "TeeNode-ThreadedBackendWriteThrough",
        TeeNode,
        lambda: _db_table().tee(
            ThreadedBackendWriteThrough(con=xo.connect(), table_name="sink")
        ),
    ),
    (
        "TeeNode-WritePrimaryWriteThrough",
        TeeNode,
        lambda: _db_table().tee(
            WritePrimaryWriteThrough(inner=ParquetWriteThrough(path="out.parquet"))
        ),
    ),
    (
        "RemoteTable",
        RemoteTable,
        lambda: _db_table().into_backend(xo.connect(), "moved"),
    ),
    # two into_backend calls of one table on one backend share a token: the
    # second is named apart by an OrdinalName, which the node_hash of the
    # node above both leaves out (each RemoteTable alone never meets one)
    ("RemoteTable-twins", ops.Union, _remote_twins),
    (
        "FlightExpr",
        FlightExpr,
        lambda: flight_expr(
            _db_table(), xo.table(_db_table().schema(), name="u"), con=xo.connect()
        ),
    ),
    (
        "FlightUDXF",
        FlightUDXF,
        lambda: flight_udxf(
            _db_table(),
            process_df=toolz.identity,
            maybe_schema_in=lambda schema: True,
            maybe_schema_out=toolz.identity,
            con=xo.connect(),
        ),
    ),
    # --- values with a dedicated handler ---
    ("Field", ops.Field, lambda: _t().select("a")),
    ("Literal", ops.Literal, lambda: _t().filter(_t().b == "x")),
    ("Literal-null", ops.Literal, lambda: _t().mutate(y=ibis.null("int64"))),
    (
        "Literal-decimal",
        ops.Literal,
        lambda: _t().mutate(y=ibis.literal(decimal.Decimal("1.5"))),
    ),
    (
        "Literal-date",
        ops.Literal,
        lambda: _t().filter(_t().d == datetime.date(2020, 1, 2)),
    ),
    (
        "Literal-time",
        ops.Literal,
        lambda: _t().mutate(y=ibis.literal(datetime.time(1, 2, 3))),
    ),
    ("Literal-array", ops.Literal, lambda: _t().mutate(y=ibis.literal([1, 2]))),
    ("Literal-map", ops.Literal, lambda: _t().mutate(y=ibis.literal({"k": 1}))),
    (
        "Literal-array-struct",
        ops.Literal,
        lambda: _t().mutate(y=ibis.literal([{"k": 1}], type="array<struct<k: int64>>")),
    ),
    (
        # struct members stay raw in the yaml; the token spells date, time
        # and decimal
        "Literal-array-struct-temporal",
        ops.Literal,
        lambda: _t().mutate(
            y=ibis.literal(
                [
                    {
                        "d": datetime.date(2020, 1, 2),
                        "t": datetime.time(1, 2, 3),
                        "x": decimal.Decimal("1.5"),
                    }
                ],
                type="array<struct<d: date, t: time, x: decimal(5, 2)>>",
            )
        ),
    ),
    ("Literal-binary", ops.Literal, lambda: _t().mutate(y=ibis.literal(b"ab"))),
    (
        "InSubquery",
        ops.InSubquery,
        lambda: _t().filter(_t().a.isin(ibis.table({"a": "int64"}, name="u").a)),
    ),
    ("WindowFunction", ops.WindowFunction, _window),
    (
        "WindowFunction-bare",
        ops.WindowFunction,
        lambda: _t().mutate(s=_t().a.sum().over()),
    ),
    ("WindowBoundary", ops.WindowBoundary, _window),
    ("Lag", ops.Lag, lambda: _t().mutate(p=_t().a.lag(1))),
    ("Lag-no-offset", ops.Lag, lambda: _t().mutate(p=_t().a.lag())),
    ("Lag-default", ops.Lag, lambda: _t().mutate(p=_t().a.lag(1, default=0))),
    (
        "NamedScalarParameter",
        NamedScalarParameter,
        lambda: _t().filter(_t().c > xo.param("threshold", "float64", default=0.5)),
    ),
    (
        "Argument",
        ops.Argument,
        lambda: ibis.table({"xs": "array<int64>"}, name="arr").select(
            ys=xo._.xs.map(lambda x: x + 1)
        ),
    ),
    ("ScalarUDF", ops.ScalarUDF, lambda: _t().mutate(y=_add_two(_t().a))),
    ("AggUDF", ops.AggUDF, _agg_udf),
    ("ExprScalarUDF", udf.ExprScalarUDF, _expr_scalar_udf),
    # --- values through the generic ops.Node handler (a sample) ---
    ("Add", ops.Add, lambda: _t().mutate(y=_t().a + 1)),
    ("Greater", ops.Greater, lambda: _t().filter(_t().a > 1)),
    ("And", ops.And, lambda: _t().mutate(y=(_t().a > 1) & (_t().c < 2.0))),
    ("Cast", ops.Cast, lambda: _t().mutate(y=_t().a.cast("float64"))),
    ("IsNull", ops.IsNull, lambda: _t().filter(_t().b.isnull())),
    ("IfElse", ops.IfElse, lambda: _t().mutate(y=(_t().a > 1).ifelse("hi", "lo"))),
    (
        "SearchedCase",
        ops.SearchedCase,
        lambda: _t().mutate(
            y=ibis.cases((_t().a > 1, "hi"), (_t().a < 0, "neg"), else_="lo")
        ),
    ),
    ("StringLength", ops.StringLength, lambda: _t().mutate(y=_t().b.length())),
    ("Lowercase", ops.Lowercase, lambda: _t().mutate(y=_t().b.lower())),
    ("ExtractYear", ops.ExtractYear, lambda: _t().mutate(y=_t().d.year())),
    ("DateTruncate", ops.DateTruncate, lambda: _t().mutate(y=_t().d.truncate("M"))),
    ("Sum", ops.Sum, lambda: _t().aggregate(s=_t().a.sum())),
    ("Mean", ops.Mean, lambda: _t().aggregate(m=_t().c.mean())),
    ("CountStar", ops.CountStar, lambda: _t().aggregate(n=_t().count())),
    ("CountDistinct", ops.CountDistinct, lambda: _t().aggregate(n=_t().b.nunique())),
    ("SortKey", ops.SortKey, lambda: _t().order_by(_t().a.desc())),
    # each reaches a handler for a non-Node argument: a unit
    (
        "TimestampFromUNIX",
        ops.TimestampFromUNIX,
        lambda: _t().mutate(y=_t().a.as_timestamp("s")),
    ),
    ("TimeTruncate", ops.TimeTruncate, lambda: _tt().mutate(y=_tt().tm.truncate("m"))),
    (
        "IntervalFromInteger",
        ops.IntervalFromInteger,
        lambda: _t().mutate(y=_t().a.as_interval("D")),
    ),
    (
        "IntervalFromInteger-time",
        ops.IntervalFromInteger,
        lambda: _t().mutate(y=_t().a.as_interval("h")),
    ),
    # Statements no case runs are listed in UNCOVERED, each with its reason.
)


def _sklearn_estimator() -> Any:
    # StandardScaler: three params, long stable across sklearn releases.
    # Without scikit-learn this case and both handler-coverage tests skip
    # rather than fail; every CI job that runs this module installs it.
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    return preprocessing.StandardScaler(with_mean=False)


# (id, builder) for values of a type no node case reaches (most arrive as
# sklearn estimator params): each golden is the token of the value's yaml
VALUES: tuple[tuple[str, Callable[[], Any]], ...] = (
    ("float16", lambda: np.float16(1.5)),
    ("float32", lambda: np.float32(1.5)),
    ("bool_", lambda: np.bool_(True)),
    ("integer", lambda: np.int64(3)),
    ("RandomState", lambda: np.random.RandomState(0)),
    ("FrozenDict", lambda: FrozenDict({"k": 1})),
    ("dict", lambda: {"k": 1}),
    ("bytes", lambda: b"ab"),
    ("SklearnEstimator", _sklearn_estimator),
)


def _tokens(op_type: type, expr: ibis.Expr) -> list[str]:
    # a subtype with its own case is left to it (Read is a DatabaseTable,
    # HashingTag a Tag); one without (each UDF is its own class) stays here
    others = tuple(
        other
        for _, other, _ in CORPUS
        if other is not op_type and issubclass(other, op_type)
    )
    nodes = [node for node in walk_nodes(op_type, expr) if not isinstance(node, others)]
    assert nodes, f"the {op_type.__name__} case builds no {op_type.__name__}"
    return sorted({content_hash(node) for node in nodes})


# the ops whose token differs between Python versions, each one carrying a
# Python callable (a UDF's function, a Flight exchanger): one golden per version
PER_PYTHON = frozenset(
    ("FlightExpr", "FlightUDXF", "ScalarUDF", "AggUDF", "ExprScalarUDF")
)


@pytest.mark.parametrize(
    ("name", "op_type", "build"),
    [pytest.param(*case, id=case[0]) for case in CORPUS],
)
# A golden directory no case names (a case renamed or removed) is not
# detected: delete it with its case.
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_node_token_golden(
    name: str, op_type: type, build: Callable, snapshot: Snapshot
) -> None:
    tokens = _tokens(op_type, build())
    filename = (
        f"node_token-py{get_python_version_no_dot()}.txt"
        if name in PER_PYTHON
        else "node_token.txt"
    )
    snapshot.assert_match("\n".join(tokens) + "\n", filename)


# the goldens the window cases had before build format 2 recorded a window's
# frame kind: the node_hash a format 1 build recorded for each
FORMAT_1_WINDOWS: tuple[tuple[str, Callable[[], ibis.Expr], str], ...] = (
    ("WindowFunction", _window, "271f2f51f863327f256dcd813bde111e"),
    (
        "WindowFunction-bare",
        lambda: _t().mutate(s=_t().a.sum().over()),
        "5c22bbe347acf3d1fefd5c2e83730af6",
    ),
)


def _format_1_window_token(expr: ibis.Expr) -> str:
    (node,) = walk_nodes(ops.WindowFunction, expr)
    return content_hash(node, build_format_version=1)


@pytest.mark.parametrize(
    ("build", "token"),
    [pytest.param(build, token, id=name) for name, build, token in FORMAT_1_WINDOWS],
)
def test_format_1_window_token(build: Callable, token: str) -> None:
    assert _format_1_window_token(build()) == token


def _value_token(value: Any) -> str:
    context = TranslationContext()
    return node_token(
        context.translate_to_yaml(value), context.registry.see_through_hash
    )


@pytest.mark.parametrize(
    ("name", "build"),
    [pytest.param(*case, id=case[0]) for case in VALUES],
)
def test_value_token_golden(name: str, build: Callable, snapshot: Snapshot) -> None:
    snapshot.assert_match(_value_token(build()) + "\n", "value_token.txt")


def test_per_python_names_are_cases() -> None:
    assert PER_PYTHON <= {name for name, _, _ in CORPUS}


def test_corpus_ids_are_unique() -> None:
    names = [name for name, _, _ in CORPUS]
    assert len(names) == len(set(names))
    values = [name for name, _ in VALUES]
    assert len(values) == len(set(values))


def test_every_dedicated_handler_has_a_golden() -> None:
    # a new op handler, or a node type moved onto its own handler, needs a case
    handled = {
        cls
        for cls in translate_to_yaml.registry
        if isinstance(cls, type) and issubclass(cls, ops.Node) and cls is not ops.Node
    }
    assert handled - {op_type for _, op_type, _ in CORPUS} == set()


def _reached_handlers() -> set[type]:
    # wrap every registered handler to record its type, run every case, and
    # restore the registry whatever happens
    dispatcher = translate_to_yaml.__wrapped__
    handlers = dict(dispatcher.registry)
    reached = set()

    def recording(cls: type, handler: Callable) -> Callable:
        @functools.wraps(handler)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            reached.add(cls)
            return handler(*args, **kwargs)

        return wrapper

    translate_to_yaml.cache_clear()
    try:
        for cls, handler in handlers.items():
            dispatcher.register(cls, recording(cls, handler))
        for _, op_type, build in CORPUS:
            _tokens(op_type, build())
        for _, build in VALUES:
            _value_token(build())
    finally:
        for cls, handler in handlers.items():
            dispatcher.register(cls, handler)
        translate_to_yaml.cache_clear()
    return reached


def test_every_handler_is_reached_by_a_case() -> None:
    # a handler no case runs can change without moving a golden; the refusing
    # fallback (object, and np.timedelta64 sent back to it) has nothing to pin
    handlers = translate_to_yaml.__wrapped__.registry
    refusal = handlers[object]
    pinnable = {cls for cls, handler in handlers.items() if handler is not refusal}
    assert pinnable - _reached_handlers() == set()


# helpers whose arms decide a node's yaml or token, held to the same rule as
# the handlers wherever they are defined. The list is hand-picked: a helper
# not named here is not gated, existing ones included (serialize_normalize_method's
# no-method arm runs under no case).
HELPERS = (
    xorq.ibis_yaml.translate.translate_writer,
    xorq.ibis_yaml.translate._translate_literal_value,
    xorq.ibis_yaml.translate._snapshot_pin_to_yaml,
    xorq.ibis_yaml.utils.translate_cache,
    xorq.ibis_yaml.common.Registry.register_node,
    xorq.ibis_yaml.common.tuplify,
)

# (function, first line of a statement): a branch no case takes from that
# line is exempt, and so is the statement itself when none of it runs. A
# listed statement every path of which some case takes fails the test. An
# entry matches by the line's text: another statement in that function with
# the same first line is exempt with it, and a listed header stays exempt
# whichever of its branches goes untaken.
UNCOVERED = frozenset(
    (
        # a generated name: building one reads the file, and its identity is
        # undecided
        ("_read_to_yaml", "if prefix := get_uid_prefix(table_name):"),
        # unreachable: a Field's args are (rel, name)
        (
            "_field_to_yaml",
            "if op.args and len(op.args) >= 2 and isinstance(op.args[1], str):",
        ),
        ("_field_to_yaml", "if underlying_name != op.name:"),
        # unreachable: every IntervalUnit is a date or a time unit
        ("_interval_unit_to_yaml", 'unit_name = "IntervalUnit"'),
        # unreachable: a SelfReference's args are (parent, identifier)
        ("_self_reference_to_yaml", "if op.args:"),
        # unreachable: get_state() gives MT19937's 5-tuple or a dict
        (
            "_random_state_to_yaml",
            "case bit_generator, key, pos, has_gauss, cached_gaussian:",
        ),
        # refuses or passes, computing no token: a ref met a second time
        # raises a session-table collision or falls through to setdefault.
        # test_session_table_collision.py takes both paths
        (
            "register_node",
            "if (existing := self.nodes.get(node_ref)) is not None:",
        ),
    )
)


def _line_functions() -> list[Callable]:
    # every registered handler defined in xorq.ibis_yaml, but the refusing
    # fallback, plus HELPERS wherever they are defined
    package = Path(xorq.ibis_yaml.translate.__file__).parent
    handlers = translate_to_yaml.__wrapped__.registry
    functions = {
        function
        for function in (
            inspect.unwrap(handler)
            for handler in handlers.values()
            if handler is not handlers[object]
        )
        if Path(function.__code__.co_filename).parent == package
    } | set(HELPERS)
    return sorted(functions, key=lambda function: function.__qualname__)


def _definition(function: Callable, tree: ast.Module) -> ast.FunctionDef:
    # by name and first line (a decorator's, where it has one): a method or a
    # same-named function elsewhere in the file is not mistaken for it
    (definition,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == function.__name__
        and min((d.lineno for d in node.decorator_list), default=node.lineno)
        == function.__code__.co_firstlineno
    )
    return definition


def _statements(node: ast.AST) -> Iterator[ast.AST]:
    for child in ast.walk(node):
        if isinstance(child, (ast.stmt, ast.match_case)):
            yield child


def _first_line(node: ast.AST) -> int:
    return node.pattern.lineno if isinstance(node, ast.match_case) else node.lineno


def _lines(node: ast.AST) -> set[int]:
    # a compound statement's body only: its header runs whether or not its
    # body does (a match arm's pattern line runs only when the arm is tried)
    if isinstance(node, ast.stmt) and hasattr(node, "body"):
        return set(range(node.body[0].lineno, node.body[-1].end_lineno + 1))
    last = node.body[-1] if isinstance(node, ast.match_case) else node
    return set(range(_first_line(node), last.end_lineno + 1))


def _is_refusal(node: ast.AST) -> bool:
    # a raise, or a match arm that only raises: nothing to pin. Nothing tests
    # that this is not too wide: made always true, the gate passes vacuously.
    return isinstance(node, ast.Raise) or (
        isinstance(node, ast.match_case)
        and all(isinstance(stmt, ast.Raise) for stmt in node.body)
    )


def _unrun_paths() -> tuple[dict[str, list[str]], set[tuple[str, str]]]:
    # (unrun lines and branches by function, UNCOVERED entries found and still
    # partly unrun), with every case run under branch coverage. A dtype in a
    # schema translates through the process-wide cache (context=None), so a
    # line reached only that way could be served by an earlier run in this
    # process; none is today.
    functions = _line_functions()
    files = {function.__code__.co_filename for function in functions}
    cov = coverage.Coverage(
        data_file=None, config_file=False, include=sorted(files), branch=True
    )
    cov.start()
    try:
        for _, op_type, build in CORPUS:
            _tokens(op_type, build())
        for _, build in VALUES:
            _value_token(build())
        for _, build, _ in FORMAT_1_WINDOWS:
            _format_1_window_token(build())
    finally:
        cov.stop()
    unrun = {}
    exempted = set()
    for function in functions:
        name, filename = function.__qualname__, function.__code__.co_filename
        source = Path(filename).read_text()
        lines = source.splitlines()
        definition = _definition(function, ast.parse(source))
        # coverage's own analysis, for branches (coverage is pinned in the
        # test group)
        analysis = cov._analyze(filename)
        missing = set(analysis.missing)
        ran = set(analysis.statements) - missing
        body = set(range(definition.body[0].lineno, definition.end_lineno + 1))
        branches = {
            (src, dst)
            for src, dsts in analysis.missing_branch_arcs().items()
            if src in body
            for dst in dsts
        }
        exempt, exempt_headers = set(), set()
        for stmt in _statements(definition):
            header = _first_line(stmt)
            key = (function.__name__, lines[header - 1].strip())
            if key in UNCOVERED:
                unrun_body = not _lines(stmt) & ran
                if unrun_body or any(src == header for src, _ in branches):
                    exempted.add(key)
                exempt_headers.add(header)
                if unrun_body:
                    exempt |= _lines(stmt)
            elif _is_refusal(stmt):
                exempt |= _lines(stmt)
        found = [
            lines[line - 1].strip() for line in sorted(missing & body - exempt)
        ] + [
            f"{lines[src - 1].strip()} -> {f'line {dst}' if dst > 0 else 'exit'}"
            for src, dst in sorted(branches)
            if src not in exempt | exempt_headers and dst not in exempt
        ]
        if found:
            unrun[name] = found
    return unrun, exempted


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_every_handler_path_runs_under_a_case() -> None:
    # a line or branch no case takes can change without moving a golden: add
    # a case that takes it, or list it in UNCOVERED with the reason
    assert set(HELPERS) <= set(_line_functions())
    unrun, exempted = _unrun_paths()
    assert unrun == {}
    assert exempted == UNCOVERED
