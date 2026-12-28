from __future__ import annotations

import calendar
import contextlib
import math
from collections.abc import Callable
from functools import partial, reduce
from itertools import starmap

import sqlglot as sg
import sqlglot.expressions as sge
from sqlglot import exp, transforms
from sqlglot.dialects import Postgres
from sqlglot.dialects.dialect import rename_func
from sqlglot.generator import Generator

import xorq.common.exceptions as com
import xorq.expr.datatypes as dt
import xorq.vendor.ibis.expr.operations as ops
from xorq.expr.datatypes import LargeString
from xorq.vendor.ibis.backends.sql.compilers.base import (
    FALSE,
    NULL,
    AggGen,
    SQLGlotCompiler,
)
from xorq.vendor.ibis.backends.sql.datatypes import PostgresType
from xorq.vendor.ibis.backends.sql.rewrites import (
    hoist_sort_keys_out_of_subquery,
    split_select_distinct_with_order_by,
    split_select_with_shadowed_sort_key,
)
from xorq.vendor.ibis.common.patterns import replace
from xorq.vendor.ibis.common.temporal import IntervalUnit, TimestampUnit
from xorq.vendor.ibis.expr.operations.udf import InputType


_UNIX_EPOCH = "1970-01-01T00:00:00Z"

typecode = sge.DataType.Type


class DataFusionType(PostgresType):
    unknown_type_strings = {
        "utf8": dt.string,
        "utf8view": dt.string,
        "float64": dt.float64,
        "date32": dt.date,
    }

    @classmethod
    def _from_ibis_LargeString(cls, dtype: LargeString) -> sge.DataType:
        return sge.DataType(this=typecode.LONGTEXT)

    @classmethod
    def _from_sqlglot_LONGTEXT(cls, nullable: bool | None = None) -> LargeString:
        return LargeString(nullable=nullable)


def _int_div_sql(self: DataFusion.Generator, expression: exp.IntDiv) -> str:
    return f"{self.sql(expression, 'this')} / {self.sql(expression, 'expression')}"


_FLIPPED_COMPARISONS = {
    sge.GT: sge.LT,
    sge.GTE: sge.LTE,
    sge.LT: sge.GT,
    sge.LTE: sge.GTE,
}


def _references_both_sides(pred: ops.Value, right: ops.Relation) -> bool:
    return right in pred.relations and bool(pred.relations - {right})


def _conjuncts(pred: ops.Value) -> tuple[ops.Value, ...]:
    match pred:
        case ops.And(left=left, right=right):
            return _conjuncts(left) + _conjuncts(right)
        case _:
            return (pred,)


class DataFusion(Postgres):
    class Generator(Postgres.Generator):
        TRANSFORMS = Postgres.Generator.TRANSFORMS.copy() | {
            sge.Select: transforms.preprocess([transforms.eliminate_qualify]),
            sge.Pow: rename_func("pow"),
            sge.IsNan: rename_func("isnan"),
            sge.CurrentTimestamp: rename_func("now"),
            sge.CurrentDate: rename_func("today"),
            sge.Split: rename_func("string_to_array"),
            sge.Array: rename_func("make_array"),
            sge.ArrayContains: rename_func("array_has"),
            sge.ArraySize: rename_func("array_length"),
            sge.IntDiv: _int_div_sql,
            sge.TryCast: Generator.trycast_sql,
        }

        TYPE_MAPPING = Postgres.Generator.TYPE_MAPPING.copy() | {
            exp.DataType.Type.LONGTEXT: "'LargeUtf8'",
        }


with contextlib.suppress(AttributeError):
    DataFusion.Generator.TRANSFORMS[sge.Median] = rename_func("median")


def _narrow_int_arrow_type(dtype):
    if dtype.is_integer() and dtype != dt.int64:
        sign = "U" if dtype.is_unsigned_integer() else ""
        return f"{sign}Int{dtype.nbytes * 8}"
    return None


def _timestamp_arrow_type(dtype):
    unit = dtype.unit.name.capitalize() if dtype.scale is not None else "Microsecond"
    tz = f'Some("{dtype.timezone}")' if dtype.timezone is not None else "None"
    return f"Timestamp({unit}, {tz})"


def _decimal_arrow_type(dtype):
    from xorq.vendor.ibis.formats.pyarrow import PyArrowType  # noqa: PLC0415

    return f"{PyArrowType.from_ibis(dtype)}".capitalize()


def _any_type(predicate: Callable[[dt.DataType], bool], dtype: dt.DataType) -> bool:
    match dtype:
        case dt.Array(value_type=value_type):
            children = (value_type,)
        case dt.Map(key_type=key_type, value_type=value_type):
            children = (key_type, value_type)
        case dt.Struct():
            children = dtype.types
        case _:
            children = ()
    return predicate(dtype) or any(_any_type(predicate, typ) for typ in children)


def _sql_misspells(dtype: dt.DataType) -> bool:
    # the SQL type names map int8 to SMALLINT and have no unsigned integers
    return _any_type(lambda d: d.is_int8() or d.is_unsigned_integer(), dtype)


def _sql_lacks(dtype: dt.DataType) -> bool:
    # DataFusion's SQL CAST cannot parse STRUCT<...> or spell map, large string,
    # uuid, json, inet or geospatial types, and it defaults decimal precision
    # and timestamp unit
    return _any_type(
        lambda d: (
            d.is_struct()
            or d.is_map()
            or d.is_decimal()
            or d.is_timestamp()
            or d.is_uuid()
            or d.is_json()
            or d.is_inet()
            or d.is_geospatial()
            or isinstance(d, LargeString)
        ),
        dtype,
    )


def _arrow_field_name(name):
    # the arrow type parser has no escape for a double quote or a backslash
    # in a field name
    if '"' in name or "\\" in name:
        raise com.UnsupportedOperationError(
            f"DataFusion cannot arrow_cast to a struct field named {name!r}"
        )
    return name


def _arrow_type(dtype):
    # fields stay nullable, as with SQL CAST: arrow cannot cast a nullable
    # struct field to a non-null one
    match dtype:
        case dt.Integer():
            return _narrow_int_arrow_type(dtype) or "Int64"
        case dt.Floating():
            return f"Float{dtype.nbytes * 8}"
        case dt.Boolean():
            return "Boolean"
        case LargeString():
            return "LargeUtf8"
        case dt.String() | dt.UUID() | dt.JSON() | dt.INET() | dt.MACADDR():
            # PyArrowType.from_ibis stores these as pa.string()
            return "Utf8"
        case dt.BinaryView():
            return "BinaryView"
        case dt.Binary():
            return "Binary"
        case dt.Date():
            return "Date32"
        case dt.Time():
            return "Time64(Nanosecond)"
        case dt.Null():
            return "Null"
        case dt.Interval():
            return "Interval(MonthDayNano)"
        case dt.Timestamp():
            return _timestamp_arrow_type(dtype)
        case dt.Decimal():
            return _decimal_arrow_type(dtype)
        case dt.Array(value_type=value_type):
            return f"List({_arrow_type(value_type)})"
        case dt.Map(key_type=key_type, value_type=value_type):
            return (
                f'Map("entries": non-null Struct("key": non-null {_arrow_type(key_type)}, '
                f'"value": {_arrow_type(value_type)}), unsorted)'
            )
        case dt.Struct():
            fields = ", ".join(
                f'"{_arrow_field_name(name)}": {_arrow_type(typ)}'
                for name, typ in dtype.items()
            )
            return f"Struct({fields})"
        case _:
            # geospatial types are geoarrow extension types, which arrow_cast
            # cannot spell; unknown types have no arrow spelling at all
            raise com.UnsupportedOperationError(
                f"DataFusion cannot cast to {dtype} through arrow_cast"
            )


@replace(ops.RowID)
def rowid_to_row_number(_: ops.RowID, **kwargs: object) -> ops.Value:
    # DataFusion has no physical rowid; a window op (not raw SQL) lets ibis
    # keep it out of WHERE and stop a later filter merging under it
    return ops.Subtract(ops.WindowFunction(ops.RowNumber()), 1)


class DataFusionCompiler(SQLGlotCompiler):
    __slots__ = ()

    dialect = DataFusion
    type_mapper = DataFusionType

    agg = AggGen(supports_filter=True, supports_order_by=True)

    rewrites = (rowid_to_row_number, *SQLGlotCompiler.rewrites)

    post_rewrites = (
        hoist_sort_keys_out_of_subquery,
        split_select_with_shadowed_sort_key,
        split_select_distinct_with_order_by,
    )

    UNSUPPORTED_OPS = (
        ops.ArrayFilter,
        ops.ArrayMap,
    )

    SIMPLE_OPS = {
        ops.ApproxQuantile: "approx_percentile_cont",
        ops.ApproxMedian: "approx_median",
        ops.ArrayRemove: "array_remove_all",
        ops.BitAnd: "bit_and",
        ops.BitOr: "bit_or",
        ops.BitXor: "bit_xor",
        ops.Cot: "cot",
        ops.ExtractMicrosecond: "extract_microsecond",
        ops.Median: "median",
        ops.StringLength: "character_length",
        ops.RandomUUID: "uuid",
        ops.RegexSplit: "regex_split",
        ops.EndsWith: "ends_with",
        ops.ArrayIntersect: "array_intersect",
        ops.ArrayUnion: "array_union",
        ops.ArrayFlatten: "flatten",
        ops.ArraySum: "array_sum",
        ops.ArrayMean: "array_avg",
        ops.ArrayMin: "array_min",
        ops.ArrayMax: "array_max",
        ops.ArrayDistinct: "array_distinct",
        ops.Unnest: "unnest",
        ops.StringToDate: "to_date",
        ops.StringToTimestamp: "to_timestamp",
        ops.MapKeys: "map_keys",
        ops.MapValues: "map_values",
    }

    def cast(self, arg, to):
        if _sql_misspells(to):
            return self.f.arrow_cast(sge.convert(arg), _arrow_type(to))
        return super().cast(arg, to)

    def _to_timestamp(self, value, target_dtype, literal=False):
        str_value = str(value) if literal else value
        return self.f.arrow_cast(str_value, _timestamp_arrow_type(target_dtype))

    def visit_JoinLink(
        self,
        op: ops.JoinLink,
        *,
        how: str,
        table: sge.Expression,
        predicates: tuple[sge.Expression, ...],
    ) -> sge.Join:
        if how != "asof":
            return super().visit_JoinLink(
                op, how=how, table=table, predicates=predicates
            )
        # the match condition is the first predicate by construction; DataFusion
        # takes only AND-ed equalities between both inputs in ON, and a
        # post-filter would change which right row is matched, so anything
        # else is refused here
        match_op, *on_ops = op.predicates
        match_condition, *on = predicates
        if rejected := [
            p.name
            for p in (leaf for p_op in on_ops for leaf in _conjuncts(p_op))
            if not (isinstance(p, ops.Equals) and _references_both_sides(p, op.table))
        ]:
            raise com.UnsupportedOperationError(
                "DataFusion ASOF JOIN accepts only equality predicates between "
                "the left and right inputs besides the match condition, got: "
                f"{', '.join(rejected)}"
            )
        # DataFusion wants the left input's operand first in MATCH_CONDITION
        if (flipped := _FLIPPED_COMPARISONS.get(type(match_condition))) and (
            op.table in match_op.left.relations
            and op.table not in match_op.right.relations
        ):
            match_condition = flipped(
                this=match_condition.expression, expression=match_condition.this
            )
        return sge.Join(
            this=table,
            kind="asof",
            on=sg.and_(*on) if on else None,
            match_condition=match_condition,
        )

    def visit_NonNullLiteral(self, op, *, value, dtype):
        if dtype.is_decimal():
            return self.cast(
                sg.exp.convert(str(value)),
                dt.Decimal(precision=dtype.precision or 38, scale=dtype.scale or 9),
            )
        elif dtype.is_numeric():
            if isinstance(value, float):
                if math.isinf(value):
                    return self.cast("+Inf", dt.float64)
                elif math.isnan(value):
                    return self.cast("NaN", dt.float64)
            return sg.exp.convert(value)
        elif dtype.is_interval():
            if dtype.unit.short in ("ms", "us", "ns"):
                raise com.UnsupportedOperationError(
                    "DataFusion doesn't support subsecond interval resolutions"
                )

            return sg.exp.Interval(
                this=sg.exp.convert(str(value)),
                unit=sg.exp.var(dtype.unit.plural.lower()),
            )
        elif dtype.is_timestamp():
            return self._to_timestamp(value, dtype, literal=True)
        elif dtype.is_date():
            return self.cast(value.isoformat(), dt.date)
        elif dtype.is_binary():
            return sg.exp.HexString(this=value.hex())
        elif dtype.is_uuid():
            return sge.convert(str(value))
        elif dtype.is_struct():
            args = []
            for name, field_value in value.items():
                args.append(sge.convert(name))
                args.append(field_value)
            return self.f.named_struct(*args)
        else:
            return None

    def visit_Cast(self, op, *, arg, to):
        if to.is_interval():
            unit = to.unit.name.lower()
            return sg.cast(
                self.f.concat(self.cast(arg, dt.string), f" {unit}"), "interval"
            )
        if _sql_lacks(to):
            return self.f.arrow_cast(arg, _arrow_type(to))
        return self.cast(arg, to)

    def visit_TryCast(self, op, *, arg, to):
        if _sql_misspells(to) or _sql_lacks(to):
            return self.f.arrow_try_cast(arg, _arrow_type(to))
        return super().visit_TryCast(op, arg=arg, to=to)

    def visit_Arbitrary(self, op, *, arg, where):
        cond = ~arg.is_(NULL)
        if where is not None:
            cond &= where
        return self.agg.first_value(arg, where=cond)

    def _visit_arg_extreme(
        self,
        *,
        arg: sge.Expression,
        key: sge.Expression,
        where: sge.Expression | None,
        desc: bool,
    ) -> sge.Expression:
        # sg.and_ parenthesizes a compound where; sge.And would not
        cond = sg.and_(key.is_(sg.not_(NULL, copy=False)), where)
        order = sge.Ordered(this=key, desc=desc, nulls_first=False)
        return self.agg.first_value(arg, where=cond, order_by=[order])

    def visit_ArgMax(
        self,
        op: ops.ArgMax,
        *,
        arg: sge.Expression,
        key: sge.Expression,
        where: sge.Expression | None,
    ) -> sge.Expression:
        return self._visit_arg_extreme(arg=arg, key=key, where=where, desc=True)

    def visit_ArgMin(
        self,
        op: ops.ArgMin,
        *,
        arg: sge.Expression,
        key: sge.Expression,
        where: sge.Expression | None,
    ) -> sge.Expression:
        return self._visit_arg_extreme(arg=arg, key=key, where=where, desc=False)

    def visit_WindowFunction(
        self, op: ops.WindowFunction, **kwargs: object
    ) -> sge.Expression:
        # argmax/argmin lower to an ordered first_value aggregate, which
        # DataFusion rejects inside OVER (...); the multi-quantiles lower to
        # make_array over aggregates, a scalar function OVER cannot wrap
        if isinstance(op.func, (ops.ArgMax, ops.ArgMin, ops.MultiQuantile)):
            raise com.UnsupportedOperationError(
                f"{type(op.func).__name__} is not supported as a window function "
                "in DataFusion"
            )
        return super().visit_WindowFunction(op, **kwargs)

    def visit_Variance(self, op, *, arg, how, where):
        if how == "sample":
            return self.agg.var_samp(arg, where=where)
        elif how == "pop":
            return self.agg.var_pop(arg, where=where)
        else:
            raise ValueError(f"Unrecognized how value: {how}")

    def visit_StandardDev(self, op, *, arg, how, where):
        if how == "sample":
            return self.agg.stddev_samp(arg, where=where)
        elif how == "pop":
            return self.agg.stddev_pop(arg, where=where)
        else:
            raise ValueError(f"Unrecognized how value: {how}")

    def _typed_udf_args(self, op, kw):
        # DataFusion computes integer expressions as Int64; a UDF signature
        # declared with a narrower integer only matches the exact type
        return tuple(
            arg
            if (arrow_type := _narrow_int_arrow_type(getattr(op, name).dtype)) is None
            else self.f.arrow_cast(arg, arrow_type)
            for name, arg in kw.items()
        )

    def visit_ScalarUDF(self, op, **kw):
        input_type = op.__input_type__
        if input_type in (InputType.PYARROW, InputType.BUILTIN):
            return self.f.anon[op.__func_name__](*self._typed_udf_args(op, kw))
        else:
            raise NotImplementedError(
                f"DataFusion only supports PyArrow UDFs: got a {input_type.name.lower()} UDF"
            )

    def visit_AggUDF(self, op, *, where, **kw):
        return self.agg[self.__sql_name__(op)](
            *self._typed_udf_args(op, kw), where=where
        )

    def visit_ElementWiseVectorizedUDF(
        self, op, *, func, func_args, input_type, return_type
    ):
        return self.f[op.__func_name__](*func_args)

    def visit_RegexExtract(self, op, *, arg, pattern, index):
        if not isinstance(op.index, ops.Literal):
            raise ValueError(
                "re_extract `index` expressions must be literals. "
                "Arbitrary expressions are not supported in the DataFusion backend"
            )
        return self.f.regexp_match(arg, self.f.concat("(", pattern, ")"))[index]

    def visit_StringFind(self, op, *, arg, substr, start, end):
        if end is not None:
            raise NotImplementedError("`end` not yet implemented")

        if start is not None:
            pos = self.f.strpos(self.f.substr(arg, start + 1), substr)
            return self.f.coalesce(self.f.nullif(pos + start, start), 0)

        return self.f.strpos(arg, substr)

    def visit_RegexSearch(self, op, *, arg, pattern):
        return self.if_(
            sg.or_(arg.is_(NULL), pattern.is_(NULL)),
            NULL,
            self.f.coalesce(
                # null is returned for non-matching patterns, so coalesce to false
                # because that is the desired behavior for ops.RegexSearch
                self.f.array_length(self.f.regexp_match(arg, pattern)) > 0,
                FALSE,
            ),
        )

    def visit_StringContains(self, op, *, haystack, needle):
        return self.f.strpos(haystack, needle) > sg.exp.convert(0)

    def visit_ExtractFragment(self, op, *, arg):
        return self.f.extract_url_field(arg, "fragment")

    def visit_ExtractProtocol(self, op, *, arg):
        return self.f.extract_url_field(arg, "scheme")

    def visit_ExtractAuthority(self, op, *, arg):
        return self.f.extract_url_field(arg, "netloc")

    def visit_ExtractPath(self, op, *, arg):
        return self.f.extract_url_field(arg, "path")

    def visit_ExtractHost(self, op, *, arg):
        return self.f.extract_url_field(arg, "hostname")

    def visit_ExtractQuery(self, op, *, arg, key):
        if key is not None:
            return self.f.extract_query_param(arg, key)
        return self.f.extract_query(arg)

    def visit_ExtractUserInfo(self, op, *, arg):
        return self.f.extract_user_info(arg)

    def visit_ExtractYearMonthQuarterDay(self, op, *, arg):
        skip = len("Extract")
        part = type(op).__name__[skip:].lower()
        return self.f.date_part(part, arg)

    visit_ExtractYear = visit_ExtractMonth = visit_ExtractQuarter = visit_ExtractDay = (
        visit_ExtractYearMonthQuarterDay
    )

    def visit_ExtractDayOfYear(self, op, *, arg):
        return self.f.date_part("doy", arg)

    def visit_ExtractIsoYear(self, op, *, arg):
        return self.f.date_part("isoyear", arg)

    def visit_TimeFromHMS(self, op, *, hours, minutes, seconds):
        return self.f.make_time(hours, minutes, seconds)

    def visit_DayOfWeekIndex(self, op, *, arg):
        return sge.paren((self.f.date_part("dow", arg) + 6) % 7, copy=False)

    def visit_DayOfWeekName(self, op, *, arg):
        return sg.exp.Case(
            this=sge.paren(self.f.date_part("dow", arg) + 6, copy=False) % 7,
            ifs=list(starmap(self.if_, enumerate(calendar.day_name))),
        )

    def visit_Date(self, op, *, arg):
        return self.f.date_trunc("day", arg)

    def visit_ExtractWeekOfYear(self, op, *, arg):
        return self.f.date_part("week", arg)

    def visit_TimestampTruncate(self, op, *, arg, unit):
        if unit in (
            IntervalUnit.MILLISECOND,
            IntervalUnit.MICROSECOND,
            IntervalUnit.NANOSECOND,
        ):
            raise com.UnsupportedOperationError(
                f"The function is not defined for time unit {unit}"
            )

        return self.f.date_trunc(unit.name.lower(), arg)

    def visit_ExtractEpochSeconds(self, op, *, arg):
        if op.arg.dtype.is_date():
            return self.f.extract_epoch_seconds_date(arg)
        elif op.arg.dtype.is_timestamp():
            return self.f.extract_epoch_seconds_timestamp(arg)
        else:
            raise com.OperationNotDefinedError(
                f"The function is not defined for {op.arg.dtype}"
            )

    def visit_ExtractMinute(self, op, *, arg):
        if op.arg.dtype.is_date():
            return self.f.date_part("minute", arg)
        elif op.arg.dtype.is_time():
            return self.f.extract_minute_time(arg)
        elif op.arg.dtype.is_timestamp():
            return self.f.extract_minute_timestamp(arg)
        else:
            raise com.OperationNotDefinedError(
                f"The function is not defined for {op.arg.dtype}"
            )

    def visit_ExtractMillisecond(self, op, *, arg):
        if op.arg.dtype.is_time():
            return self.f.extract_millisecond_time(arg)
        elif op.arg.dtype.is_timestamp():
            return self.f.extract_millisecond_timestamp(arg)
        else:
            raise com.OperationNotDefinedError(
                f"The function is not defined for {op.arg.dtype}"
            )

    def visit_ExtractHour(self, op, *, arg):
        if op.arg.dtype.is_date() or op.arg.dtype.is_timestamp():
            return self.f.date_part("hour", arg)
        elif op.arg.dtype.is_time():
            return self.f.extract_hour_time(arg)
        else:
            raise com.OperationNotDefinedError(
                f"The function is not defined for {op.arg.dtype}"
            )

    def visit_ExtractSecond(self, op, *, arg):
        if op.arg.dtype.is_date() or op.arg.dtype.is_timestamp():
            return self.f.extract_second_timestamp(arg)
        elif op.arg.dtype.is_time():
            return self.f.extract_second_time(arg)
        else:
            raise com.OperationNotDefinedError(
                f"The function is not defined for {op.arg.dtype}"
            )

    def visit_ArrayRepeat(self, op, *, arg, times):
        return self.f.flatten(self.f.array_repeat(arg, times))

    def visit_ArrayPosition(self, op, *, arg, other):
        return self.f.coalesce(self.f.array_position(arg, other), 0)

    def visit_ArrayZip(self, op, *, arg):
        # arrays_zip names the struct fields "1", "2", ...; a List-to-List cast
        # matches struct fields by name and fails, a cast to LargeList renames
        # them by position. arrays_zip pads a NULL array like an empty one, ibis
        # returns NULL
        value_type = _arrow_type(op.dtype.value_type)
        zipped = self.f.arrow_cast(
            self.f.arrow_cast(self.f.arrays_zip(*arg), f"LargeList({value_type})"),
            f"List({value_type})",
        )
        return self.if_(sg.or_(*(array.is_(NULL) for array in arg)), NULL, zipped)

    def visit_CountDistinctStar(self, op, *, arg, where):
        # COUNT(DISTINCT a, b) is rejected; a struct is never null, so a row
        # of nulls still counts, even for a single column
        row = self.f.struct(
            *(sg.column(name, quoted=self.quoted) for name in op.arg.schema)
        )
        return self.agg.count(sge.Distinct(expressions=[row]), where=where)

    def visit_ArrayCollect(self, op, *, arg, where, order_by, include_null):
        if not include_null:
            cond = arg.is_(sg.not_(NULL, copy=False))
            where = cond if where is None else sge.And(this=cond, expression=where)
        return self.agg.array_agg(arg, where=where, order_by=order_by)

    def visit_Covariance(self, op, *, left, right, how, where):
        x = op.left
        if x.dtype.is_boolean():
            left = self.cast(left, dt.float64)

        y = op.right
        if y.dtype.is_boolean():
            right = self.cast(right, dt.float64)

        if how == "sample":
            return self.agg.covar_samp(left, right, where=where)
        elif how == "pop":
            return self.agg.covar_pop(left, right, where=where)
        else:
            raise ValueError(f"Unrecognized how = `{how}` value")

    def visit_Correlation(self, op, *, left, right, where, how):
        x = op.left
        if x.dtype.is_boolean():
            left = self.cast(left, dt.float64)

        y = op.right
        if y.dtype.is_boolean():
            right = self.cast(right, dt.float64)

        return self.agg.corr(left, right, where=where)

    def visit_IsNan(self, op, *, arg):
        return sg.and_(arg.is_(sg.not_(NULL)), self.f.isnan(arg))

    def visit_ArrayStringJoin(self, op, *, sep, arg):
        return self.f.array_join(arg, sep)

    def visit_FindInSet(self, op, *, needle, values):
        return self.f.coalesce(
            self.f.array_position(self.f.make_array(*values), needle), 0
        )

    def visit_TimestampFromUNIX(self, op, *, arg, unit):
        if unit == TimestampUnit.SECOND:
            return self.f.from_unixtime(arg)
        elif unit in (
            TimestampUnit.MILLISECOND,
            TimestampUnit.MICROSECOND,
            TimestampUnit.NANOSECOND,
        ):
            return self.f.arrow_cast(arg, f"Timestamp({unit.name.capitalize()}, None)")
        else:
            raise com.UnsupportedOperationError(f"Unsupported unit {unit}")

    def visit_DateFromYMD(self, op, *, year, month, day):
        return self.cast(
            self.f.concat(
                self.f.lpad(self.cast(self.cast(year, dt.int64), dt.string), 4, "0"),
                "-",
                self.f.lpad(self.cast(self.cast(month, dt.int64), dt.string), 2, "0"),
                "-",
                self.f.lpad(self.cast(self.cast(day, dt.int64), dt.string), 2, "0"),
            ),
            dt.date,
        )

    def visit_TimestampFromYMDHMS(
        self, op, *, year, month, day, hours, minutes, seconds, **_
    ):
        return self.f.to_timestamp_micros(
            self.f.concat(
                self.f.lpad(self.cast(self.cast(year, dt.int64), dt.string), 4, "0"),
                "-",
                self.f.lpad(self.cast(self.cast(month, dt.int64), dt.string), 2, "0"),
                "-",
                self.f.lpad(self.cast(self.cast(day, dt.int64), dt.string), 2, "0"),
                "T",
                self.f.lpad(self.cast(self.cast(hours, dt.int64), dt.string), 2, "0"),
                ":",
                self.f.lpad(self.cast(self.cast(minutes, dt.int64), dt.string), 2, "0"),
                ":",
                self.f.lpad(self.cast(self.cast(seconds, dt.int64), dt.string), 2, "0"),
                ".000000Z",
            )
        )

    def visit_IsInf(self, op, *, arg):
        return sg.and_(sg.not_(self.f.isnan(arg)), self.f.abs(arg).eq(self.POS_INF))

    def visit_ArrayIndex(self, op, *, arg, index):
        return self.f.array_element(arg, index + self.cast(index >= 0, op.index.dtype))

    def visit_StringConcat(self, op, *, arg):
        any_args_null = (a.is_(NULL) for a in arg)
        return self.if_(
            sg.or_(*any_args_null), self.cast(NULL, dt.string), self.f.concat(*arg)
        )

    def visit_First(self, op, *, arg, where, order_by, include_null):
        if not include_null:
            cond = arg.is_(sg.not_(NULL, copy=False))
            where = cond if where is None else sge.And(this=cond, expression=where)
        return self.agg.first_value(arg, where=where, order_by=order_by)

    def visit_Last(self, op, *, arg, where, order_by, include_null):
        if not include_null:
            cond = arg.is_(sg.not_(NULL, copy=False))
            where = cond if where is None else sge.And(this=cond, expression=where)
        return self.agg.last_value(arg, where=where, order_by=order_by)

    def visit_ArraySlice(self, op, *, arg, start, stop):
        array_length = self.f.array_length(arg)
        start = self.cast(self.f.coalesce(start, 0), dt.int64)
        stop = self.cast(self.f.coalesce(stop, array_length + 1), dt.int64)
        return self.f.array_slice(
            arg,
            self.if_(
                start < 0,
                self.if_(self.f.abs(start) >= array_length, 0, start),
                start + 1,
            ),
            self.if_(stop < 0, stop - 1, stop),
        )

    def visit_TimestampNow(self, op):
        return self.f.to_timestamp_micros(self.cast(self.f.now(), dt.string))

    def visit_HexDigest(self, op, *, arg, how):
        return self.f.encode(self.f.digest(arg, how), "hex")

    def visit_TypeOf(self, op, *, arg):
        return self.f.arrow_typeof(arg)

    def visit_BitwiseNot(self, op, *, arg):
        # https://stackoverflow.com/q/69648488/4001592
        return sge.Paren(this=sge.BitwiseXor(this=arg, expression=sg.exp.convert(-1)))

    def visit_Clip(self, op, *, arg, lower, upper):
        ifs = []
        if lower is not None:
            lower_case = self.if_(arg < lower, lower)
            ifs.append(lower_case)
        if upper is not None:
            upper_case = self.if_(arg > upper, upper)
            ifs.append(upper_case)

        return sg.exp.Case(ifs=ifs, default=arg)

    def visit_IntervalFromInteger(self, op, *, arg, unit):
        unit = unit.name.lower()
        return sg.cast(self.f.concat(self.cast(arg, dt.string), f" {unit}"), "interval")

    def _zero_step_range(self, op, start, stop, step, zero):
        # DataFusion's range() raises on a zero step between non-NULL bounds;
        # ibis returns an empty array there, and NULL for a NULL bound
        return self.if_(
            sg.and_(step.eq(zero), ~start.is_(NULL), ~stop.is_(NULL)),
            self.cast(self.f.make_array(), op.dtype),
            self.f.range(start, stop, step),
        )

    def visit_IntegerRange(self, op, *, start, stop, step):
        return self._zero_step_range(op, start, stop, step, sge.convert(0))

    def visit_TimestampRange(self, op, *, start, stop, step):
        zero = sge.Interval(this=sge.convert("0"), unit=sge.var("seconds"))
        return self._zero_step_range(op, start, stop, step, zero)

    def visit_DateDiff(self, op, *, left, right):
        # DataFusion yields date - date as an int64 day count, which pyarrow
        # cannot cast to the month_day_nano_interval that interval('D') maps
        # to; parsing "<n> day" is how DataFusion builds that interval. Date
        # literals and .date() compile to date_trunc timestamps, hence the casts.
        left, right = (self.cast(arg, dt.date) for arg in (left, right))
        days = self.cast(self.binop(sge.Sub, op, left, right), dt.string)
        return sg.cast(sge.DPipe(this=days, expression=sge.convert(" day")), "interval")

    def visit_Greatest(self, op, *, arg):
        return self.f.greatest(*arg)

    def visit_Least(self, op, *, arg):
        return self.f.least(*arg)

    def visit_TimestampBucket(self, op, *, arg, interval, offset):
        if offset is None:
            return self.f.date_bin(interval, arg)
        else:
            # bin boundaries must sit at offset + k * interval, so the origin
            # is the epoch shifted forward by the offset
            offset = (
                self.f.arrow_cast(_UNIX_EPOCH, "Timestamp(Nanosecond, None)") + offset
            )
        return self.f.date_bin(interval, arg, offset)

    def visit_StructField(self, op, *, arg, field):
        return sge.Bracket(this=arg, expressions=[sg.exp.convert(field)])

    def visit_StructColumn(self, op, *, names, values):
        args = []
        for name, value in zip(names, values):
            args.append(sge.convert(name))
            args.append(value)
        return self.f.named_struct(*args)

    def visit_GroupConcat(self, op, *, arg, sep, where, order_by):
        if order_by:
            raise com.UnsupportedOperationError(
                "DataFusion does not support order-sensitive group_concat"
            )
        return super().visit_GroupConcat(
            op, arg=arg, sep=sep, where=where, order_by=order_by
        )

    def visit_ArrayFlatten(self, op, *, arg):
        return self.if_(arg.is_(NULL), NULL, self.f.flatten(arg))

    def visit_Hash(self, op, *, arg):
        return self.f.hash_int(arg)

    def visit_ArrayAll(self, op, *, arg):
        value_type = op.arg.dtype.value_type
        return self.if_(
            arg.is_(NULL),
            self.cast(NULL, dt.bool),
            self.if_(
                self.f.array_length(arg) > 0,
                self.if_(
                    self.f.array_has_all(
                        self.f.make_array(self.cast(NULL, value_type)), arg
                    ),
                    self.cast(NULL, dt.bool),
                    self.f.array_has_all(
                        self.f.make_array(True, self.cast(NULL, value_type)), arg
                    ),
                ),
                self.cast(NULL, dt.bool),
            ),
        )

    def visit_ArrayAny(self, op, *, arg):
        value_type = op.arg.dtype.value_type
        return self.if_(
            arg.is_(NULL),
            self.cast(NULL, dt.bool),
            self.if_(
                self.f.array_length(arg) > 0,
                self.if_(
                    self.f.array_has_all(
                        self.f.make_array(self.cast(NULL, value_type)), arg
                    ),
                    self.cast(NULL, dt.bool),
                    self.f.array_has_any(self.f.make_array(True), arg),
                ),
                self.cast(NULL, dt.bool),
            ),
        )

    def visit_Strftime(self, op, *, arg, format_str):
        return self.f.date_format(arg, format_str)

    def visit_TimeDelta(self, op, *, part, left, right):
        unit = part.this.lower()
        return self.f.time_delta(unit, right, left)

    def visit_TimestampDelta(self, op, *, part, left, right):
        unit = part.this.lower()
        return self.f.timestamp_delta(unit, right, left)

    def visit_DateDelta(self, op, *, part, left, right):
        unit = part.this.lower()
        # date_delta takes Date32; Date compiles to a timestamp and date
        # columns may be Date64
        return self.f.date_delta(
            unit, self.cast(right, dt.date), self.cast(left, dt.date)
        )

    def visit_RegexReplace(self, op, *, arg, pattern, replacement):
        return self.f.regexp_replace(arg, pattern, replacement)

    def visit_TableUnnest(
        self,
        op,
        *,
        parent,
        column,
        column_name: str,
        offset: str | None,
        keep_empty: bool,
    ):
        quoted = self.quoted
        table = sg.to_identifier(parent.alias_or_name, quoted=quoted)
        column_alias = sg.to_identifier(column_name, quoted=quoted)
        value_type = op.column.dtype.value_type

        if keep_empty:
            column = self.if_(
                sg.or_(column.is_(NULL), self.f.empty(column)),
                self.f.make_array(self.cast(NULL, value_type)),
                column,
            )

        selcols = tuple(
            sge.Column(this=sg.to_identifier(name, quoted=quoted), table=table)
            if name != column_name
            else sge.Unnest(expressions=[column]).as_(column_alias)
            for name in op.parent.schema.names
        )

        if offset:
            offset_alias = sg.to_identifier(offset, quoted=quoted)
            selcols += (
                sge.Unnest(expressions=[self.f.range(self.f.array_length(column))]).as_(
                    offset_alias
                ),
            )

        res = sg.select(*selcols).from_(parent)
        return res

    def visit_Quantile(self, op, *, arg, quantile, where):
        expr = sge.WithinGroup(
            this=self.f.percentile_cont(quantile),
            expression=sge.Order(expressions=[sge.Ordered(this=arg)]),
        )
        if where is not None:
            expr = sge.Filter(this=expr, expression=sge.Where(this=where))
        return expr

    def _visit_multi_quantile(
        self,
        op: ops.MultiQuantile,
        *,
        arg: sge.Expression,
        where: sge.Expression | None,
        quantile_fn: Callable[..., sge.Expression],
    ) -> sge.Expression:
        match op.quantile:
            case ops.Literal(value=quantiles) if quantiles:
                return self.f.make_array(
                    *(
                        quantile_fn(op, arg=arg, quantile=sge.convert(q), where=where)
                        for q in quantiles
                    )
                )
            case _:
                raise com.UnsupportedOperationError(
                    f"{type(op).__name__} in DataFusion needs a non-empty literal "
                    "array of quantiles"
                )

    def visit_MultiQuantile(
        self,
        op: ops.MultiQuantile,
        *,
        arg: sge.Expression,
        quantile: sge.Expression,
        where: sge.Expression | None,
    ) -> sge.Expression:
        return self._visit_multi_quantile(
            op, arg=arg, where=where, quantile_fn=self.visit_Quantile
        )

    def visit_ApproxMultiQuantile(
        self,
        op: ops.ApproxMultiQuantile,
        *,
        arg: sge.Expression,
        quantile: sge.Expression,
        where: sge.Expression | None,
    ) -> sge.Expression:
        return self._visit_multi_quantile(
            op,
            arg=arg,
            where=where,
            quantile_fn=lambda _, *, arg, quantile, where: (
                self.agg.approx_percentile_cont(arg, quantile, where=where)
            ),
        )

    def visit_ArrayConcat(self, op, *, arg):
        return reduce(
            lambda x, y: self.if_(
                x.is_(NULL).or_(y.is_(NULL)), NULL, self.f.array_cat(x, y)
            ),
            map(partial(self.cast, to=op.dtype), arg),
        )

    def visit_Modulus(self, op, *, left, right):
        # DataFusion fails the whole query on an integer or decimal modulus by
        # zero; the remainder there is NULL instead, as in DuckDB and SQLite. A
        # float one is already NaN. The zero takes the divisor's own type: an
        # untyped 0 is Int64, and NULLIF would widen the divisor to match it
        left = self._add_parens(op.left, left)
        divisor = op.right
        nonzero_literal = isinstance(divisor, ops.Literal) and divisor.value != 0
        if op.dtype.is_floating() or nonzero_literal:
            right = self._add_parens(divisor, right)
        else:
            right = self.f.nullif(right, self.cast(sge.convert(0), divisor.dtype))
        return sge.Mod(this=left, expression=right)

    def visit_MapGet(self, op, *, arg, key, default):
        if op.dtype.is_null():
            return NULL
        return self.f.coalesce(self.f.map_extract(arg, key)[1], default)

    def visit_MapContains(self, op, *, arg, key):
        return self.f.array_has(self.f.map_keys(arg), key)

    def visit_MapLength(self, op, *, arg):
        return self.f.array_length(self.f.map_keys(arg))


compiler = DataFusionCompiler()
