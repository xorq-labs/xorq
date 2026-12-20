"""The operation inventory for the vendored ``MSSQLCompiler``.

Every ibis operation the compiler cannot translate is listed here with a tag
and a reason, and ``test_unsupported_ops_match_the_inventory`` fails when the
live set and the list disagree in either direction. An ibis bump that adds an
op, a compiler change that starts or stops supporting one, or a stray edit to
``UNSUPPORTED_OPS`` therefore lands as a named failure someone has to classify,
the way ``test_redshift_dialect_inventory.py`` does for the Redshift dialect.

"Cannot translate" is the backend's own ``has_operation`` test
(``vendor/ibis/backends/sql/__init__.py``): the op is not in the compiler's
``extra_supported_ops`` and its ``visit_<Op>`` is ``visit_Undefined``. Abstract
op base classes are listed apart (``ABSTRACT_BASES``); they are never
instantiated.

Tags:

``ABSENT``
    SQL Server 2025 has no equivalent function or type; raising is correct.
``LOWERABLE``
    SQL Server 2025 has a way to express it; nobody has written the lowering.
    The note says how, so a later change can pick it up.
``NOT_SQL``
    Not a SQL construct (a vectorized Python UDF); raising is correct.

The file also pins ``DIALECT_TRANSFORMS``: the sqlglot ``TRANSFORMS`` entries
xorq's ``MSSQL`` dialect (``vendor/ibis/backends/sql/dialects.py``) adds to or
overrides on sqlglot's ``TSQL``.

Pure class introspection: no server, no ``xorq.backends.mssql`` import.
"""

from __future__ import annotations

import inspect

import pytest
from sqlglot.dialects import TSQL

import xorq.api as xo
import xorq.vendor.ibis.expr.operations as ops
from xorq.expr.api import to_sql
from xorq.vendor.ibis.backends.sql.compilers.base import ALL_OPERATIONS
from xorq.vendor.ibis.backends.sql.compilers.mssql import MSSQLCompiler


ABSENT = "absent"
LOWERABLE = "lowerable"
NOT_SQL = "not-sql"

_NO_ARRAYS = "SQL Server has no array, map or struct type."
_NO_INTERVAL = (
    "SQL Server has no interval type for the result; DATEDIFF/DATEADD cover "
    "the delta and add/sub ops, which compile."
)
_GEO = (
    "Geospatial: SQL Server's geometry/geography types use method syntax "
    "(col.STArea()), and no lowering exists. Not probed."
)
_URL = "SQL Server has no URL-parsing functions."
_REGEX = (
    "SQL Server 2025 adds REGEXP_LIKE / REGEXP_SUBSTR / REGEXP_REPLACE / "
    "REGEXP_SPLIT_TO_TABLE (kata 9v19)."
)
_UNWRAP_JSON = (
    "JSON_VALUE(col, '$') with a TRY_CAST to the target type; needs json "
    "columns mapped first (kata za8t)."
)
_VECTORIZED = "A pandas UDF; it runs in Python, never in SQL."

# Ops the compiler names in UNSUPPORTED_OPS.
EXPLICITLY_UNSUPPORTED: dict[str, tuple[str, str]] = {
    "ApproxMedian": (
        LOWERABLE,
        "APPROX_PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x), the form "
        "visit_ApproxQuantile already emits.",
    ),
    "ArgMax": (ABSENT, "No ARG_MAX; would need a window and a self-join."),
    "ArgMin": (ABSENT, "No ARG_MIN; would need a window and a self-join."),
    "Array": (ABSENT, _NO_ARRAYS),
    "ArrayDistinct": (ABSENT, _NO_ARRAYS),
    "ArrayFlatten": (ABSENT, _NO_ARRAYS),
    "ArrayMap": (ABSENT, _NO_ARRAYS),
    "ArraySort": (ABSENT, _NO_ARRAYS),
    "ArrayUnion": (ABSENT, _NO_ARRAYS),
    "BitAnd": (ABSENT, "No bitwise aggregate functions."),
    "BitOr": (ABSENT, "No bitwise aggregate functions."),
    "BitXor": (ABSENT, "No bitwise aggregate functions."),
    "Covariance": (
        LOWERABLE,
        "No COVAR_SAMP/COVAR_POP; expressible as SUM/COUNT arithmetic.",
    ),
    "CountDistinctStar": (
        ABSENT,
        "COUNT(DISTINCT a, b) is not T-SQL; would need a DISTINCT subquery.",
    ),
    "DateDiff": (ABSENT, _NO_INTERVAL),
    "IntervalAdd": (ABSENT, _NO_INTERVAL),
    "IntervalSubtract": (ABSENT, _NO_INTERVAL),
    "IntervalMultiply": (ABSENT, _NO_INTERVAL),
    "IntervalFloorDivide": (ABSENT, _NO_INTERVAL),
    "IsInf": (ABSENT, "SQL Server FLOAT cannot hold an infinity."),
    "IsNan": (ABSENT, "SQL Server FLOAT cannot hold a NaN."),
    "Levenshtein": (
        LOWERABLE,
        "SQL Server 2025 has EDIT_DISTANCE, but only as a preview feature "
        "(ALTER DATABASE SCOPED CONFIGURATION SET PREVIEW_FEATURES = ON).",
    ),
    "Map": (ABSENT, _NO_ARRAYS),
    "Median": (
        LOWERABLE,
        "No MEDIAN aggregate; PERCENTILE_CONT(0.5) exists only as a window "
        "function, so it needs a subquery.",
    ),
    "Mode": (ABSENT, "No MODE aggregate."),
    "NthValue": (ABSENT, "No NTH_VALUE window function."),
    "RegexExtract": (LOWERABLE, _REGEX),
    "RegexReplace": (LOWERABLE, _REGEX),
    "RegexSearch": (LOWERABLE, _REGEX),
    "RegexSplit": (LOWERABLE, _REGEX),
    "RowID": (ABSENT, "No ROWID pseudo-column."),
    "StringSplit": (
        ABSENT,
        "STRING_SPLIT returns rows, not an array, and there is no array type.",
    ),
    "StringToDate": (
        ABSENT,
        "No strptime-style parse: CONVERT takes style numbers, not formats.",
    ),
    "StringToTimestamp": (
        ABSENT,
        "No strptime-style parse: CONVERT takes style numbers, not formats.",
    ),
    "StructColumn": (ABSENT, _NO_ARRAYS),
    "TimestampDiff": (ABSENT, _NO_INTERVAL),
    "Unnest": (ABSENT, _NO_ARRAYS),
}

# Ops the compiler cannot translate only because nothing defines a visitor.
IMPLICITLY_UNSUPPORTED: dict[str, tuple[str, str]] = {
    "ApproxMultiQuantile": (
        ABSENT,
        "Returns an array; fails as 'MS SQL does not support complex types'.",
    ),
    "Arbitrary": (
        LOWERABLE,
        "No ANY_VALUE; MIN or MAX gives a valid arbitrary value.",
    ),
    "BaseConvert": (ABSENT, "No CONV / base-conversion function."),
    "BetweenTime": (
        LOWERABLE,
        "CAST(ts AS TIME) BETWEEN lower AND upper.",
    ),
    "Correlation": (
        LOWERABLE,
        "No CORR; expressible as SUM/COUNT arithmetic.",
    ),
    "ExtractIsoYear": (
        LOWERABLE,
        "No ISO-year datepart; derivable from ISO_WEEK and the year.",
    ),
    "FindInSet": (LOWERABLE, "A CASE over the literal set, as other backends do."),
    "First": (
        ABSENT,
        "No FIRST aggregate. In window position it compiles to FIRST_VALUE "
        "(snapshot window_first_last).",
    ),
    "Last": (
        ABSENT,
        "No LAST aggregate. In window position it compiles to LAST_VALUE "
        "(snapshot window_first_last).",
    ),
    "ScalarParameter": (
        ABSENT,
        "Substituted from params= at compile time; compiling without params "
        "raises, as on every backend.",
    ),
    "TypeOf": (
        LOWERABLE,
        "SQL_VARIANT_PROPERTY(CAST(x AS sql_variant), 'BaseType').",
    ),
    "WindowAggregate": (ABSENT, "Not emitted for SQL backends."),
    "IntegerRange": (ABSENT, _NO_ARRAYS),
    "TimestampRange": (ABSENT, _NO_ARRAYS),
    "TableUnnest": (ABSENT, _NO_ARRAYS),
    "ToJSONArray": (ABSENT, _NO_ARRAYS),
    "ToJSONMap": (ABSENT, _NO_ARRAYS),
    "UnwrapJSONBoolean": (LOWERABLE, _UNWRAP_JSON),
    "UnwrapJSONFloat64": (LOWERABLE, _UNWRAP_JSON),
    "UnwrapJSONInt64": (LOWERABLE, _UNWRAP_JSON),
    "UnwrapJSONString": (LOWERABLE, _UNWRAP_JSON),
    "AnalyticVectorizedUDF": (NOT_SQL, _VECTORIZED),
    "ElementWiseVectorizedUDF": (NOT_SQL, _VECTORIZED),
    "ReductionVectorizedUDF": (NOT_SQL, _VECTORIZED),
    **dict.fromkeys(
        (
            "ArrayAll",
            "ArrayAny",
            "ArrayCollect",
            "ArrayFilter",
            "ArrayIndex",
            "ArrayIntersect",
            "ArrayMax",
            "ArrayMean",
            "ArrayMin",
            "ArrayPosition",
            "ArrayRemove",
            "ArrayRepeat",
            "ArraySlice",
            "ArraySum",
            "ArrayZip",
            "MapContains",
            "MapGet",
            "MapKeys",
            "MapLength",
            "MapMerge",
            "MapValues",
        ),
        (ABSENT, _NO_ARRAYS),
    ),
    **dict.fromkeys(
        (
            "ExtractAuthority",
            "ExtractFile",
            "ExtractFragment",
            "ExtractHost",
            "ExtractPath",
            "ExtractProtocol",
            "ExtractQuery",
            "ExtractUserInfo",
        ),
        (ABSENT, _URL),
    ),
    **dict.fromkeys(
        (
            "GeoArea",
            "GeoAsBinary",
            "GeoAsEWKB",
            "GeoAsEWKT",
            "GeoAsText",
            "GeoAzimuth",
            "GeoBuffer",
            "GeoCentroid",
            "GeoContains",
            "GeoContainsProperly",
            "GeoConvert",
            "GeoCoveredBy",
            "GeoCovers",
            "GeoCrosses",
            "GeoDFullyWithin",
            "GeoDWithin",
            "GeoDifference",
            "GeoDisjoint",
            "GeoDistance",
            "GeoEndPoint",
            "GeoEnvelope",
            "GeoEquals",
            "GeoFlipCoordinates",
            "GeoGeometryN",
            "GeoGeometryType",
            "GeoIntersection",
            "GeoIntersects",
            "GeoIsValid",
            "GeoLength",
            "GeoLineLocatePoint",
            "GeoLineMerge",
            "GeoLineSubstring",
            "GeoMaxDistance",
            "GeoNPoints",
            "GeoNRings",
            "GeoOrderingEquals",
            "GeoOverlaps",
            "GeoPerimeter",
            "GeoPoint",
            "GeoPointN",
            "GeoSRID",
            "GeoSetSRID",
            "GeoSimplify",
            "GeoStartPoint",
            "GeoTouches",
            "GeoTransform",
            "GeoUnaryUnion",
            "GeoUnion",
            "GeoWithin",
            "GeoX",
            "GeoXMax",
            "GeoXMin",
            "GeoY",
            "GeoYMax",
            "GeoYMin",
        ),
        (ABSENT, _GEO),
    ),
}

# Abstract op base classes: never instantiated, so never compiled.
ABSTRACT_BASES: frozenset[str] = frozenset(
    {
        "Analytic",
        "ArrayAgg",
        "Binary",
        "BitwiseBinary",
        "Comparison",
        "Constant",
        "ExpandingMathUnary",
        "ExtractDateField",
        "ExtractTemporalField",
        "ExtractTimeField",
        "ExtractURLField",
        "Filterable",
        "FuzzySearch",
        "GeoSpatialBinOp",
        "GeoSpatialUnOp",
        "Impure",
        "IntervalBinary",
        "Logarithm",
        "LogicalBinary",
        "MathUnary",
        "MultiQuantile",
        "NumericBinary",
        "PhysicalTable",
        "Quantile",
        "QuantileBase",
        "Range",
        "RankBase",
        "Reduction",
        "Reference",
        "Relation",
        "Set",
        "ShiftBase",
        "Simple",
        "StringUnary",
        "Subquery",
        "TemporalDelta",
        "TrigonometricBinary",
        "TrigonometricUnary",
        "Unary",
        "Value",
        "VarianceBase",
        "VectorizedUDF",
    }
)

# Ops ``has_operation`` reports as unsupported that compile anyway, because a
# rewrite in ``SQLGlotCompiler.rewrites`` replaces them before any visitor runs.
# ``test_rewritten_ops_compile`` holds each to that.
HANDLED_BY_REWRITES: frozenset[str] = frozenset(
    {"Alias", "Distinct", "DropNull", "FillNull"}
)

# xorq's MSSQL dialect over sqlglot's TSQL: every TRANSFORMS key it adds or
# re-implements, with what it emits.
DIALECT_TRANSFORMS: dict[str, str] = {
    "ApproxDistinct": "APPROX_COUNT_DISTINCT",
    "Ceil": "CEILING",
    "DateFromParts": "DATEFROMPARTS",
    "Stddev": "STDEVP",
    "StddevPop": "STDEVP",
    "StddevSamp": "STDEV",
    "Variance": "VAR",
    "VariancePop": "VARP",
}


def _supported(op: type[ops.Node]) -> bool:
    """``has_operation`` from ``vendor/ibis/backends/sql/__init__.py``."""
    if op in MSSQLCompiler.extra_supported_ops:
        return True
    method = getattr(MSSQLCompiler, f"visit_{op.__name__}", None)
    return method not in (
        None,
        MSSQLCompiler.visit_Undefined,
        MSSQLCompiler.visit_Unsupported,
    )


def live_unsupported() -> set[str]:
    # Vendored ibis ops only: ALL_OPERATIONS is gathered when the compiler
    # module is imported, so whether it holds xorq's own ops (expr/relations)
    # depends on import order.
    return {
        op.__name__
        for op in ALL_OPERATIONS
        if op.__module__.startswith("xorq.vendor.ibis.")
        if not _supported(op)
    }


def test_unsupported_ops_match_the_inventory() -> None:
    """Every op the compiler rejects is classified, and nothing else is."""
    live = live_unsupported() - HANDLED_BY_REWRITES - ABSTRACT_BASES
    recorded = set(EXPLICITLY_UNSUPPORTED) | set(IMPLICITLY_UNSUPPORTED)
    unclassified = sorted(live - recorded)
    assert not unclassified, (
        "MSSQLCompiler rejects ops nobody has classified; tag each in "
        f"EXPLICITLY_UNSUPPORTED or IMPLICITLY_UNSUPPORTED: {unclassified}"
    )
    stale = sorted(recorded - live)
    assert not stale, (
        f"the inventory lists ops MSSQLCompiler now translates; remove them: {stale}"
    )


def test_rewritten_ops_compile() -> None:
    t = xo.table({"a": "int64", "s": "string"}, name="t")
    exprs = {
        "Alias": t.select(b=t.a),
        "Distinct": t.distinct(),
        "DropNull": t.drop_null(),
        "FillNull": t.fill_null({"s": "z"}),
    }
    assert set(exprs) == HANDLED_BY_REWRITES
    assert HANDLED_BY_REWRITES <= live_unsupported()
    for expr in exprs.values():
        assert to_sql(expr, compiler=MSSQLCompiler())


def test_explicit_list_is_unsupported_ops() -> None:
    """``EXPLICITLY_UNSUPPORTED`` is exactly ``MSSQLCompiler.UNSUPPORTED_OPS``."""
    assert {op.__name__ for op in MSSQLCompiler.UNSUPPORTED_OPS} == set(
        EXPLICITLY_UNSUPPORTED
    )
    assert not set(EXPLICITLY_UNSUPPORTED) & set(IMPLICITLY_UNSUPPORTED)


def test_abstract_bases_are_abstract() -> None:
    """Each name in ``ABSTRACT_BASES`` is a vendored op with a subclass."""
    by_name = {op.__name__: op for op in ALL_OPERATIONS}
    for name in ABSTRACT_BASES:
        op = by_name[name]
        assert inspect.isabstract(op) or op.__subclasses__(), name
        assert name in live_unsupported(), name


def test_inventory_is_not_degenerate() -> None:
    """Guards the computation: an empty live set would match an empty list."""
    assert len(live_unsupported()) > 100
    assert _supported(ops.Project) and _supported(ops.Sum)


@pytest.mark.parametrize(
    "entry",
    sorted({**EXPLICITLY_UNSUPPORTED, **IMPLICITLY_UNSUPPORTED}.items()),
    ids=lambda entry: entry[0],
)
def test_every_entry_has_a_known_tag_and_a_reason(entry: tuple) -> None:
    _, (tag, reason) = entry
    assert tag in (ABSENT, LOWERABLE, NOT_SQL)
    assert reason.strip()


def test_dialect_transforms_match_the_inventory() -> None:
    """xorq's ``MSSQL`` dialect differs from sqlglot's ``TSQL`` only where
    ``DIALECT_TRANSFORMS`` says."""
    ours = MSSQLCompiler.dialect.Generator.TRANSFORMS
    theirs = TSQL.Generator.TRANSFORMS
    changed = {k.__name__ for k in ours if theirs.get(k) is not ours[k]}
    assert changed == set(DIALECT_TRANSFORMS)
