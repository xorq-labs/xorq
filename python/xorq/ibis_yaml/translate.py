from __future__ import annotations

import abc
import base64
import datetime
import decimal
import functools
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import toolz

import xorq.expr.datatypes as dt
import xorq.vendor.ibis as ibis
import xorq.vendor.ibis.expr.datashape as ds
import xorq.vendor.ibis.expr.operations as ops
import xorq.vendor.ibis.expr.operations.temporal as tm
import xorq.vendor.ibis.expr.types as ir
from xorq.common.enums import BackendName
from xorq.common.exceptions import LocalReadPathWarning
from xorq.common.utils.dasher import tokenize
from xorq.common.utils.dasher._canonical import normalize_inmemorytable_canonical
from xorq.common.utils.defer_utils import is_multi_read_path
from xorq.common.utils.name_utils import get_uid_prefix
from xorq.common.utils.node_utils import update_read_kwargs
from xorq.expr.operations import _MISSING, NamedScalarParameter
from xorq.expr.relations import (
    CachedNode,
    CacheTag,
    HashingTag,
    PyIcebergTable,
    Read,
    RemoteTable,
    Tag,
    TeeNode,
    into_backend,
    snapshot_pin,
)
from xorq.ibis_yaml.build_format import TYPED_WINDOW_FRAMES_VERSION
from xorq.ibis_yaml.common import (
    TranslationContext,
    _translate_type,
    pickled_callable,
    register_from_yaml_handler,
    translate_to_yaml,
    unpickled_callable,
)
from xorq.ibis_yaml.enums import (
    NamespaceKey,
    NodeKey,
    ReadKwarg,
    RefEnum,
    RegistryEnum,
)
from xorq.ibis_yaml.normalize_registry import (
    deserialize_normalize_method,
    serialize_normalize_method,
)
from xorq.ibis_yaml.udf import _scalar_udf_from_yaml, _scalar_udf_to_yaml  # noqa: F401
from xorq.ibis_yaml.utils import (
    LocalCounter,
    freeze,
    load_cache_from_yaml,
    to_profile_name,
    to_yaml_name,
    translate_cache,
)
from xorq.vendor.ibis.common.collections import FrozenDict, FrozenOrderedDict
from xorq.vendor.ibis.expr.datashape import Columnar
from xorq.vendor.ibis.expr.operations.relations import Namespace
from xorq.vendor.ibis.expr.schema import Schema
from xorq.vendor.ibis.util import normalize_filenames
from xorq.writes import (
    BackendWriteThrough,
    ParquetWriteThrough,
    ThreadedBackendWriteThrough,
    WritePrimaryWriteThrough,
)


@toolz.curry
def convert_to_ref(which, wrapped):
    @functools.wraps(wrapped)
    def wrapper(op, context):
        frozen = wrapped(op, context)
        if context is None:
            return frozen
        else:
            ref = context.register(which, op, frozen)
            return ref

    return wrapper


convert_to_dtype_ref = convert_to_ref(RegistryEnum.dtypes)
convert_to_node_ref = convert_to_ref(RegistryEnum.nodes)
convert_to_schema_ref = convert_to_ref(RegistryEnum.schemas)


@translate_to_yaml.register(ops.Node)
def _object_to_yaml(obj: ops.Node, context: Any) -> dict:
    return freeze(
        {"op": obj.__class__.__name__}
        | {
            name: context.translate_to_yaml(arg)
            for name, arg in zip(obj.argnames, obj.args)
        }
        | {
            name: context.translate_to_yaml(getattr(obj, attribute))
            for name, attribute in (("type", "dtype"),)
            if hasattr(obj, attribute)
        }
    )


@translate_to_yaml.register(Callable)
def _callable_to_yaml(obj: Callable, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "Callable",
            "pickled_fn": pickled_callable(obj, context),
        }
    )


@register_from_yaml_handler("Callable")
def _callable_from_yaml(yaml_dict: dict, compiler: Any) -> Callable:
    return unpickled_callable(yaml_dict["pickled_fn"], compiler)


@translate_to_yaml.register(tuple)
def _tuple_to_yaml(tpl: tuple, context: TranslationContext) -> dict:
    return freeze(
        {"op": "tuple", "values": [context.translate_to_yaml(value) for value in tpl]}
    )


@register_from_yaml_handler("tuple")
def _tuple_from_yaml(yaml_dict: dict, context: TranslationContext) -> Any:
    return tuple(context.translate_from_yaml(value) for value in yaml_dict["values"])


@translate_to_yaml.register(frozenset)
def _frozenset_to_yaml(values: frozenset, context: TranslationContext) -> dict:
    # a frozenset iterates in hash-seed order: sort, so the yaml and the
    # content hash read from it are the same in every process
    translated = (context.translate_to_yaml(value) for value in values)
    return freeze({"op": "frozenset", "values": sorted(translated, key=repr)})


@register_from_yaml_handler("frozenset")
def _frozenset_from_yaml(yaml_dict: dict, context: TranslationContext) -> Any:
    return frozenset(
        context.translate_from_yaml(value) for value in yaml_dict["values"]
    )


@translate_to_yaml.register(tm.IntervalUnit)
def _interval_unit_to_yaml(
    interval_unit: tm.IntervalUnit, context: TranslationContext
) -> dict:
    if interval_unit.is_date():
        unit_name = "DateUnit"
    elif interval_unit.is_time():
        unit_name = "TimeUnit"
    else:
        unit_name = "IntervalUnit"

    return freeze(
        {"op": "IntervalUnit", "name": unit_name, "value": interval_unit.value}
    )


@translate_to_yaml.register(tm.DateUnit)
def _date_unit_to_yaml(unit: tm.DateUnit, context: TranslationContext) -> dict:
    return freeze({"op": "IntervalUnit", "name": "DateUnit", "value": unit.value})


@translate_to_yaml.register(tm.TimeUnit)
def _time_unit_to_yaml(unit: tm.TimeUnit, context: TranslationContext) -> dict:
    return freeze({"op": "IntervalUnit", "name": "TimeUnit", "value": unit.value})


@translate_to_yaml.register(tm.TimestampUnit)
def _timestamp_unit_to_yaml(
    unit: tm.TimestampUnit, context: TranslationContext
) -> dict:
    return freeze({"op": "IntervalUnit", "name": "TimestampUnit", "value": unit.value})


@register_from_yaml_handler("IntervalUnit")
def _interval_unit_from_yaml(yaml_dict: dict, context: TranslationContext) -> any:
    unit_classes = {
        "DateUnit": tm.DateUnit,
        "TimeUnit": tm.TimeUnit,
        "TimestampUnit": tm.TimestampUnit,
        "IntervalUnit": tm.IntervalUnit,
    }
    name = yaml_dict.get("name", "IntervalUnit")
    cls = unit_classes.get(name, tm.IntervalUnit)
    return cls(yaml_dict["value"])


@translate_to_yaml.register(bool)
def _bool_to_yaml(value: bool, context: TranslationContext) -> bool:
    return value


@register_from_yaml_handler("bool")
def _bool_from_yaml(yaml_dict: dict, context: TranslationContext) -> bool:
    return yaml_dict["value"]


@translate_to_yaml.register(int)
def _int_to_yaml(val: int, context: TranslationContext) -> int:
    return val


@register_from_yaml_handler("int")
def _int_from_yaml(yaml_dict: dict, context: TranslationContext) -> any:
    return int(yaml_dict["value"])


@translate_to_yaml.register(float)
def _float_to_yaml(dct: float, context: TranslationContext) -> dict:
    return freeze({"op": "float", "value": str(dct)})


@register_from_yaml_handler("float")
def _float_from_yaml(yaml_dict: dict, context: TranslationContext) -> any:
    return float(yaml_dict["value"])


# np.float64 and np.str_ subclass float and str and keep those rules; a
# np.generic or np.floating rule would outrank them in the MRO
@translate_to_yaml.register(np.integer)
@translate_to_yaml.register(np.bool_)
@translate_to_yaml.register(np.float32)
@translate_to_yaml.register(np.float16)
def _numpy_scalar_to_yaml(obj: np.generic, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "NumpyScalar",
            "dtype": obj.dtype.str,
            "value": context.translate_to_yaml(obj.item()),
        }
    )


# np.timedelta64 is an np.signedinteger, but its .item() drops the unit;
# send it back to the base rule rather than load it as a different value
translate_to_yaml.register(np.timedelta64, translate_to_yaml.dispatch(object))


@register_from_yaml_handler("NumpyScalar")
def _numpy_scalar_from_yaml(yaml_dict: dict, context: TranslationContext) -> Any:
    return np.dtype(yaml_dict["dtype"]).type(
        context.translate_from_yaml(yaml_dict["value"])
    )


@translate_to_yaml.register(np.random.RandomState)
def _random_state_to_yaml(
    obj: np.random.RandomState, context: TranslationContext
) -> dict:
    # get_state() is the legacy tuple only on MT19937; other bit generators
    # give a dict, which this op does not carry
    match obj.get_state():
        case {"bit_generator": other}:
            raise NotImplementedError(
                f"No translation rule for a RandomState on {other}; only MT19937"
            )
        case bit_generator, key, pos, has_gauss, cached_gaussian:
            return freeze(
                {
                    "op": "NumpyRandomState",
                    "bit_generator": bit_generator,
                    "key": base64.b64encode(key.astype("<u4").tobytes()).decode(
                        "ascii"
                    ),
                    "pos": int(pos),
                    "has_gauss": int(has_gauss),
                    "cached_gaussian": context.translate_to_yaml(
                        float(cached_gaussian)
                    ),
                }
            )


@register_from_yaml_handler("NumpyRandomState")
def _random_state_from_yaml(
    yaml_dict: dict, context: TranslationContext
) -> np.random.RandomState:
    random_state = np.random.RandomState()
    random_state.set_state(
        (
            yaml_dict["bit_generator"],
            np.frombuffer(base64.b64decode(yaml_dict["key"]), dtype="<u4").astype(
                np.uint32
            ),
            yaml_dict["pos"],
            yaml_dict["has_gauss"],
            context.translate_from_yaml(yaml_dict["cached_gaussian"]),
        )
    )
    return random_state


@_translate_type.register(dt.Timestamp)
def _translate_timestamp_type(dtype: dt.Timestamp) -> dict:
    base = {"name": "Timestamp", "nullable": dtype.nullable}
    if dtype.timezone is not None:
        base["timezone"] = dtype.timezone
    return freeze(base)


@_translate_type.register(dt.Decimal)
def _translate_decimal_type(dtype: dt.Decimal) -> dict:
    base = {"name": "Decimal", "nullable": dtype.nullable}
    if dtype.precision is not None:
        base["precision"] = dtype.precision
    if dtype.scale is not None:
        base["scale"] = dtype.scale
    return freeze(base)


@_translate_type.register(dt.Array)
def _translate_array_type(dtype: dt.Array) -> dict:
    return freeze(
        {
            "name": "Array",
            "value_type": translate_to_yaml(dtype.value_type, None),
            "nullable": dtype.nullable,
        }
    )


@_translate_type.register(dt.Map)
def _translate_map_type(dtype: dt.Map) -> dict:
    return freeze(
        {
            "name": "Map",
            "key_type": translate_to_yaml(dtype.key_type, None),
            "value_type": translate_to_yaml(dtype.value_type, None),
            "nullable": dtype.nullable,
        }
    )


@_translate_type.register(dt.Interval)
def _translate_type_interval(dtype: dt.Interval) -> dict:
    return freeze(
        {
            "name": "Interval",
            "unit": _translate_temporal_unit(dtype.unit),
            "nullable": dtype.nullable,
        }
    )


@_translate_type.register(dt.Struct)
def _translate_struct_type(dtype: dt.Struct) -> dict:
    return freeze(
        {
            "name": "Struct",
            "fields": {
                name: _translate_type(field_type)
                for name, field_type in zip(dtype.names, dtype.types)
            },
            "nullable": dtype.nullable,
        }
    )


def _translate_temporal_unit(unit: tm.IntervalUnit) -> dict:
    if unit.is_date():
        unit_name = "DateUnit"
    elif unit.is_time():
        unit_name = "TimeUnit"
    else:
        unit_name = "IntervalUnit"
    return freeze({"name": unit_name, "value": unit.value})


def _translate_literal_value(value: Any, dtype: dt.DataType) -> Any:
    if value is None:
        return None
    elif isinstance(value, (bool, int, float, str)):
        return value
    elif isinstance(value, decimal.Decimal):
        return str(value)
    elif isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    elif isinstance(value, (list, tuple)) and dtype.value_type.is_struct():
        # no struct translation yet: written as ibis holds it, as before
        return value
    elif isinstance(value, (list, tuple)):
        # ibis stores an array literal as a tuple
        return [_translate_literal_value(v, dtype.value_type) for v in value]
    elif isinstance(value, dict):
        if isinstance(dtype, dt.Struct):
            raise NotImplementedError
        else:
            return {
                _translate_literal_value(k, dtype.key_type): _translate_literal_value(
                    v, dtype.value_type
                )
                for k, v in value.items()
            }
    else:
        return value


@translate_to_yaml.register(dt.DataType)
@convert_to_dtype_ref
def _datatype_to_yaml(dtype: dt.DataType, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "DataType",
            "type": type(dtype).__name__,
        }
        | {
            argname: context.translate_to_yaml(arg)
            if context is not None
            else translate_to_yaml(arg, context)
            for argname, arg in zip(dtype.argnames, dtype.args)
        }
    )


@register_from_yaml_handler("DataType")
def _datatype_from_yaml(yaml_dict: dict, context: TranslationContext) -> any:
    typ = getattr(dt, yaml_dict["type"])
    dct = toolz.dissoc(yaml_dict, "op", "type")
    return typ(
        **{
            key: context.translate_from_yaml(value) if value is not None else None
            for key, value in dct.items()
        }
    )


@translate_to_yaml.register(ir.Expr)
def _expr_to_yaml(expr: ir.Expr, context: any) -> dict:
    return context.translate_to_yaml(expr.op())


@translate_to_yaml.register(ops.WindowFunction)
def _window_function_to_yaml(
    op: ops.WindowFunction, context: TranslationContext
) -> dict:
    result = {
        "op": "WindowFunction",
        "args": [context.translate_to_yaml(op.func)],
        "type": context.translate_to_yaml(op.dtype),
    }

    if op.group_by:
        result["group_by"] = [context.translate_to_yaml(expr) for expr in op.group_by]

    if op.order_by:
        result["order_by"] = [context.translate_to_yaml(expr) for expr in op.order_by]

    if (
        context.build_format_version is not None
        and context.build_format_version < TYPED_WINDOW_FRAMES_VERSION
    ):
        # an older format spelled each bound as its bare offset, with no
        # frame kind or direction: the node_hash such a build recorded
        for key in ("start", "end"):
            if (bound := getattr(op, key)) is not None:
                if not isinstance(bound.value, ops.Literal):
                    # an interval, cast or expression bound: origin/main's
                    # writer read a bound's literal "value" and raised on
                    # one, so a format 2 build holds no node_hash for it
                    raise NotImplementedError(
                        f"build format {context.build_format_version} spells a "
                        f"window bound only as a literal offset, not {bound.value!r}"
                    )
                result[key] = context.translate_to_yaml(bound.value)["value"]
        return freeze(result)

    # The same integer bounds can describe either ROWS or RANGE. Preserve
    # typed boundaries too, including frames entirely before or after this row.
    result["how"] = op.how
    if op.start is not None:
        result["start"] = context.translate_to_yaml(op.start)
    if op.end is not None:
        result["end"] = context.translate_to_yaml(op.end)

    return freeze(result)


@register_from_yaml_handler("WindowFunction")
def _window_function_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    func = context.translate_from_yaml(yaml_dict["args"][0])
    group_by = [context.translate_from_yaml(g) for g in yaml_dict.get("group_by", [])]
    order_by = [context.translate_from_yaml(o) for o in yaml_dict.get("order_by", [])]
    if "how" in yaml_dict:
        how = yaml_dict["how"]
        start = context.translate_from_yaml(yaml_dict.get("start"))
        end = context.translate_from_yaml(yaml_dict.get("end"))
    else:
        # Older builds stored only scalar offsets. Keep their historical
        # interpretation since the original frame kind cannot be recovered.
        window = ibis.window(
            preceding=ibis.literal(yaml_dict["start"])
            if "start" in yaml_dict
            else None,
            following=ibis.literal(yaml_dict["end"]) if "end" in yaml_dict else None,
        )
        how, start, end = window.how, window.start, window.end

    # not func.over(window): with no group_by/order_by and a func without
    # relations (RowNumber, Rank) it returns an unbound Deferred (gh-2395)
    return ops.WindowFunction(
        func.op(),
        how=how,
        start=start,
        end=end,
        group_by=tuple(g.op() for g in group_by),
        order_by=tuple(o.op() for o in order_by),
    ).to_expr()


@translate_to_yaml.register(ops.WindowBoundary)
def _window_boundary_to_yaml(
    op: ops.WindowBoundary, context: TranslationContext
) -> dict:
    return freeze(
        {
            "op": "WindowBoundary",
            "value": context.translate_to_yaml(op.value),
            "preceding": op.preceding,
            "type": context.translate_to_yaml(op.dtype),
        }
    )


@register_from_yaml_handler("WindowBoundary")
def _window_boundary_from_yaml(
    yaml_dict: dict, context: TranslationContext
) -> ops.WindowBoundary:
    value = context.translate_from_yaml(yaml_dict["value"])
    return ops.WindowBoundary(value.op(), preceding=yaml_dict["preceding"])


@translate_to_yaml.register(ops.UnboundTable)
@convert_to_node_ref
def _unbound_table_to_yaml(op: ops.UnboundTable, context: TranslationContext) -> dict:
    namespace_dict = freeze(
        {
            "catalog": op.namespace.catalog,
            "database": op.namespace.database,
        }
    )
    return freeze(
        {
            "op": "UnboundTable",
            "name": op.name,
            "namespace": namespace_dict,
        }
        | context.registry.register_schema(op.schema)
    )


@register_from_yaml_handler("UnboundTable")
def _unbound_table_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    table_name = yaml_dict["name"]
    namespace_dict = yaml_dict.get("namespace", {})
    catalog = namespace_dict.get("catalog")
    database = namespace_dict.get("database")
    schema = context.get_schema(yaml_dict[RefEnum.schema_ref])
    # TODO: use UnboundTable node to construct instead of builder API
    return ibis.table(schema, name=table_name, catalog=catalog, database=database)


@translate_to_yaml.register(ops.InMemoryTable)
@convert_to_node_ref
def _in_memory_table_to_yaml(
    op: ops.InMemoryTable, context: TranslationContext
) -> dict:
    # A build turns memtables into deferred reads before serializing, so this
    # serializes an expression no build prepared: lineage, a raw to_yaml, a
    # serve hash taken of a loaded build's node. The data is folded in as its
    # canonical token, so the yaml cannot be loaded.
    return freeze(
        {
            NodeKey.op: "InMemoryTable",
            NodeKey.name: to_yaml_name(op.name),
            "data": tokenize(normalize_inmemorytable_canonical(op)),
        }
        | context.registry.register_schema(op.schema)
    )


@register_from_yaml_handler("InMemoryTable")
def in_memory_table_from_yaml(yaml_dict: dict, context: TranslationContext):
    raise NotImplementedError(
        "an InMemoryTable node carries a token of its data, not the data;"
        " build the expression (build_expr) to serialize a memtable"
    )


@translate_to_yaml.register(ops.DatabaseTable)
@convert_to_node_ref
def _database_table_to_yaml(op: ops.DatabaseTable, context: TranslationContext) -> dict:
    profile_name = to_profile_name(op.source)
    namespace_dict = freeze(
        {
            NamespaceKey.catalog: op.namespace.catalog,
            NamespaceKey.database: op.namespace.database,
        }
    )

    node_dict = freeze(
        {
            NodeKey.op: "DatabaseTable",
            NodeKey.table: op.name,
            NodeKey.profile: profile_name,
            NodeKey.namespace: namespace_dict,
        }
        | context.registry.register_schema(op.schema)
        | _snapshot_pin_to_yaml(op)
    )
    return node_dict


def _snapshot_pin_to_yaml(op: ops.DatabaseTable) -> dict[NodeKey, int]:
    match snapshot_pin(op):
        case None:
            return {}
        case snapshot_id:
            return {NodeKey.snapshot_id: snapshot_id}


@register_from_yaml_handler("DatabaseTable")
def database_table_from_yaml(yaml_dict: dict, context: TranslationContext) -> ibis.Expr:
    profile_name = yaml_dict.get(NodeKey.profile)
    table_name = yaml_dict.get(NodeKey.table)
    namespace_dict = yaml_dict.get(NodeKey.namespace, {})
    catalog = namespace_dict.get(NamespaceKey.catalog)
    database = namespace_dict.get(NamespaceKey.database)
    # we should validate that schema is the same
    schema = context.get_schema(yaml_dict.get(RefEnum.schema_ref))

    try:
        con = context.profiles[profile_name]
    except KeyError as err:
        raise ValueError(
            f"Profile {profile_name!r} not found in context.profiles"
        ) from err
    kwargs = {
        "schema": schema,
        "source": con,
        "name": table_name,
        "namespace": Namespace(catalog=catalog, database=database),
    }
    # The profile's backend picks the op class, so a pinned and an unpinned
    # pyiceberg table load back as the same class `Backend.table` builds.
    # Read off the class: a lazy profile must not connect here.
    snapshot_id = yaml_dict.get(NodeKey.snapshot_id)
    match con.__class__.name:
        case BackendName.PYICEBERG:
            return PyIcebergTable(**kwargs, snapshot_id=snapshot_id).to_expr()
        case backend_name if snapshot_id is not None:
            # Loading unpinned would silently read the latest data instead.
            raise ValueError(
                f"{table_name!r} records snapshot_id {snapshot_id}, but its "
                f"profile is a {backend_name} backend, which cannot pin a read"
            )
        case _:
            return ops.DatabaseTable(**kwargs).to_expr()


@translate_to_yaml.register(CachedNode)
@convert_to_node_ref
def _cached_node_to_yaml(op: CachedNode, context: any) -> dict:
    # source should be called profile_name
    return freeze(
        {
            "op": "CachedNode",
            "name": op.name,
            "parent": context.translate_to_yaml(op.parent),
            "source": to_profile_name(op.source),
            "cache": translate_cache(op.cache, context),
        }
        | context.registry.register_schema(op.schema)
    )


@register_from_yaml_handler("CachedNode")
def _cached_node_from_yaml(yaml_dict: dict, context: any) -> ibis.Expr:
    schema = context.get_schema(yaml_dict[RefEnum.schema_ref])
    name = yaml_dict["name"]

    parent_expr = context.translate_from_yaml(yaml_dict["parent"])
    profile_name = yaml_dict.get("source")
    try:
        source = context.profiles[profile_name]
    except KeyError as err:
        raise ValueError(
            f"Profile {profile_name!r} not found in context.profiles"
        ) from err
    cache = load_cache_from_yaml(yaml_dict["cache"], context)

    op = CachedNode(
        schema=schema,
        name=name,
        parent=parent_expr,
        source=source,
        cache=cache,
    )
    return op.to_expr()


def translate_writer(writer: Any) -> dict:
    """Serialize a ``WriteThrough``. Backend-bound writers carry their con as a
    profile hash (resolved from ``context.profiles`` on load, discovered as a
    source via ``find_all_sources``); a ``ParquetWriteThrough`` is filesystem-
    only. Transport tuning (``kwargs``/``maxsize``) is identity-neutral and
    intentionally omitted so the YAML stays byte-stable across rebuilds."""
    match writer:
        case ParquetWriteThrough():
            # The `path` converter strips any URL scheme, so the target is
            # always the local filesystem with nothing anchoring it to another
            # environment: warn unconditionally rather than pretend to detect
            # portability.
            warnings.warn(
                f"ParquetWriteThrough writes to a local path ({writer.path}); "
                f"the tee output is not portable across environments.",
                stacklevel=2,
            )
            return freeze(
                {
                    "kind": "ParquetWriteThrough",
                    "path": str(writer.path),
                    "mode": writer.mode.value,
                }
            )
        # ThreadedBackendWriteThrough subclasses BackendWriteThrough: one arm
        # keyed by type name covers both without the subclass being swallowed.
        case ThreadedBackendWriteThrough() | BackendWriteThrough():
            return freeze(
                {
                    "kind": type(writer).__name__,
                    "profile": to_profile_name(writer.con),
                    "table_name": writer.table_name,
                    "mode": writer.mode.value,
                }
            )
        case WritePrimaryWriteThrough():
            return freeze(
                {
                    "kind": "WritePrimaryWriteThrough",
                    "inner": translate_writer(writer.inner),
                }
            )
        case _:
            raise NotImplementedError(
                f"No ibis-yaml translation for writer type {type(writer).__name__}"
            )


def _writer_yaml_key(writer_yaml: dict, key: str) -> Any:
    try:
        return writer_yaml[key]
    except KeyError as err:
        raise ValueError(f"writer YAML missing required key {key!r}") from err


def load_writer_from_yaml(writer_yaml: dict, context: TranslationContext) -> Any:
    kind = _writer_yaml_key(writer_yaml, "kind")
    match kind:
        case "ParquetWriteThrough":
            return ParquetWriteThrough(
                path=_writer_yaml_key(writer_yaml, "path"),
                mode=_writer_yaml_key(writer_yaml, "mode"),
            )
        case "BackendWriteThrough" | "ThreadedBackendWriteThrough":
            profile_name = _writer_yaml_key(writer_yaml, "profile")
            try:
                con = context.profiles[profile_name]
            except KeyError as err:
                raise ValueError(
                    f"Profile {profile_name!r} not found in context.profiles"
                ) from err
            cls = (
                ThreadedBackendWriteThrough
                if kind == "ThreadedBackendWriteThrough"
                else BackendWriteThrough
            )
            return cls(
                con,
                table_name=_writer_yaml_key(writer_yaml, "table_name"),
                mode=_writer_yaml_key(writer_yaml, "mode"),
            )
        case "WritePrimaryWriteThrough":
            return WritePrimaryWriteThrough(
                inner=load_writer_from_yaml(
                    _writer_yaml_key(writer_yaml, "inner"), context
                )
            )
        case _:
            raise ValueError(f"Unknown writer kind {kind!r}")


@translate_to_yaml.register(TeeNode)
@convert_to_node_ref
def _tee_node_to_yaml(op: TeeNode, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "TeeNode",
            "parent": context.translate_to_yaml(op.parent),
            "drain": op.drain,
            "writer": translate_writer(op.writer),
        }
        | context.registry.register_schema(op.schema)
    )


@register_from_yaml_handler("TeeNode")
def _tee_node_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    schema = context.get_schema(yaml_dict[RefEnum.schema_ref])
    parent = context.translate_from_yaml(yaml_dict["parent"])
    writer = load_writer_from_yaml(yaml_dict["writer"], context)
    op = TeeNode(
        schema=schema,
        parent=parent.op(),
        writer=writer,
        drain=yaml_dict["drain"],
    )
    return op.to_expr()


@translate_to_yaml.register(RemoteTable)
@convert_to_node_ref
def _remotetable_to_yaml(op: RemoteTable, context: TranslationContext) -> dict:
    deterministic_name = context.remote_table_name(op, tokenize(op))
    profile_name = to_profile_name(op.source)
    with context.remote_table_scope(op.name):
        remote_expr_yaml = context.translate_to_yaml(op.remote_expr)
    return freeze(
        {
            "op": "RemoteTable",
            "table": deterministic_name,
            "profile": profile_name,
            "remote_expr": remote_expr_yaml,
        }
        | context.registry.register_schema(op.schema)
    )


@register_from_yaml_handler("RemoteTable")
def _remotetable_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    profile_name = yaml_dict.get("profile")
    table_name = yaml_dict.get("table")
    remote_expr_yaml = yaml_dict.get("remote_expr")
    if profile_name is None:
        raise ValueError(
            "Missing keys in RemoteTable YAML; ensure 'profile_name' are present."
        )
    try:
        con = context.profiles[profile_name]
    except KeyError as err:
        raise ValueError(
            f"Profile {profile_name!r} not found in context.profiles"
        ) from err

    remote_expr = context.translate_from_yaml(remote_expr_yaml)

    remote_table_expr = into_backend(remote_expr, con, table_name)
    return remote_table_expr


def warn_on_local_path(items: Iterable[tuple[str, Any]]) -> None:
    def is_local_path(value: str | Path) -> bool:
        parsed = urlparse(value)
        return not parsed.scheme or parsed.scheme == "file"

    kw = dict(items)
    if kw.get(ReadKwarg.relocatable, False):
        return
    path_keys = (ReadKwarg.hash_path, ReadKwarg.source)
    if path := next((v for k, v in kw.items() if k in path_keys), None):
        f = toolz.excepts((ValueError, AttributeError), is_local_path)
        paths = normalize_filenames(path)
        if not any(map(f, paths)):
            return
        if is_multi_read_path(path):
            warnings.warn(
                "The Read op paths are local filesystem paths. Multi-path reads"
                " cannot be relocated, so the build keeps them as machine-local"
                " paths and may not work in other environments.",
                LocalReadPathWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                "The Read op path is using a local filesystem path, running"
                " the build may not work in other environments. Consider"
                " using relocatable=True in deferred_read_parquet/deferred_read_csv"
                " or --relocate-reads when building.",
                LocalReadPathWarning,
                stacklevel=2,
            )


@translate_to_yaml.register(Read)
@convert_to_node_ref
def _read_to_yaml(op: Read, context: TranslationContext) -> dict:
    profile_hash_name = (
        to_profile_name(op.source) if hasattr(op.source, "_profile") else None
    )

    warn_on_local_path(op.read_kwargs)

    table_name = op.name
    read_kwargs = freeze(op.read_kwargs)
    if prefix := get_uid_prefix(table_name):
        rename_key = op
        if (outer := context.current_remote_table) is not None:
            rename_key = (op, outer)
        table_name = f"{prefix}{tokenize(rename_key)}"
        read_kwargs = update_read_kwargs(
            read_kwargs, ((ReadKwarg.table_name, table_name),)
        )
    return freeze(
        {
            NodeKey.op: "Read",
            NodeKey.method_name: op.method_name,
            NodeKey.name: table_name,
            NodeKey.profile: profile_hash_name,
            NodeKey.read_kwargs: read_kwargs,
            NodeKey.normalize_method: serialize_normalize_method(op.normalize_method),
        }
        | context.registry.register_schema(op.schema)
    )


@register_from_yaml_handler("Read")
def _read_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    schema = context.get_schema(yaml_dict[RefEnum.schema_ref])
    source = context.profiles[yaml_dict[NodeKey.profile]]
    read_kwargs = tuple(
        (k, ibis.schema(v)) if k == ReadKwarg.schema else (k, v)
        for k, v in yaml_dict.get(NodeKey.read_kwargs, ())
    )
    read_op = Read(
        method_name=yaml_dict[NodeKey.method_name],
        name=yaml_dict[NodeKey.name],
        schema=schema,
        source=source,
        read_kwargs=read_kwargs,
        normalize_method=deserialize_normalize_method(
            yaml_dict.get(NodeKey.normalize_method)
        ),
    )

    return read_op.to_expr()


@translate_to_yaml.register(str)
def _str_to_yaml(string: str, context: TranslationContext) -> str:
    return string


@register_from_yaml_handler("str")
def _str_from_yaml(yaml_dict: dict, context: TranslationContext) -> str:
    return yaml_dict["value"]


@translate_to_yaml.register(bytes)
def _bytes_to_yaml(value: bytes, context: TranslationContext) -> dict:
    return {
        "op": "bytes",
        "value": base64.b64encode(value).decode("ascii"),
    }


@register_from_yaml_handler("bytes")
def _bytes_from_yaml(yaml_dict: dict, context: TranslationContext) -> bytes:
    return base64.b64decode(yaml_dict["value"])


@translate_to_yaml.register(type(None))
def _none_to_yaml(value: None, context: TranslationContext) -> None:
    return None


@translate_to_yaml.register(NamedScalarParameter)
def _named_scalar_param_to_yaml(
    op: NamedScalarParameter, context: TranslationContext
) -> dict:
    return freeze(
        {
            "op": "NamedScalarParameter",
            "label": op.label,
            "dtype": context.translate_to_yaml(op.dtype),
            **(
                {"default": _translate_literal_value(op.default, op.dtype)}
                if op.default is not _MISSING
                else {}
            ),
        }
    )


@register_from_yaml_handler("NamedScalarParameter")
def _named_scalar_param_from_yaml(
    yaml_dict: dict, context: TranslationContext
) -> ir.Expr:
    dtype = context.translate_from_yaml(yaml_dict["dtype"])
    label = yaml_dict["label"]
    if "default" in yaml_dict:
        raw_default = yaml_dict["default"]
        default = ibis.literal(raw_default, type=dtype).op().value
    else:
        default = _MISSING
    return NamedScalarParameter(dtype=dtype, label=label, default=default).to_expr()


@translate_to_yaml.register(ops.Literal)
def _literal_to_yaml(op: ops.Literal, context: TranslationContext) -> dict:
    value = _translate_literal_value(op.value, op.dtype)
    return freeze(
        {"op": "Literal", "value": value, "type": context.translate_to_yaml(op.dtype)}
    )


def _decode_binary_value(value: Any, dtype: dt.DataType) -> Any:
    # the yaml writer stores bytes as base64; a binary dtype normalizes only
    # bytes, so a str in a binary position is always that encoding. Map keys
    # are not decoded: the writer leaves dict keys raw, so a binary map key
    # still fails at the yaml write
    if value is None:
        return None
    elif dtype.is_binary():
        return base64.b64decode(value) if isinstance(value, str) else value
    elif dtype.is_array():
        return [_decode_binary_value(v, dtype.value_type) for v in value]
    elif dtype.is_map():
        return {k: _decode_binary_value(v, dtype.value_type) for k, v in value.items()}
    elif dtype.is_struct():
        return {k: _decode_binary_value(v, dtype[k]) for k, v in value.items()}
    return value


@register_from_yaml_handler("Literal")
def _literal_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    dtype = context.translate_from_yaml(yaml_dict["type"])
    value = _decode_binary_value(yaml_dict["value"], dtype)
    return ibis.literal(value, type=dtype)


@translate_to_yaml.register(ops.Lag)
def _lag_to_yaml(op: ops.Lag, context: TranslationContext) -> dict:
    result = {
        "op": "Lag",
        "arg": context.translate_to_yaml(op.arg),
        "type": context.translate_to_yaml(op.dtype),
    }

    if op.offset is not None:
        result["offset"] = context.translate_to_yaml(op.offset)

    if op.default is not None:
        result["default"] = context.translate_to_yaml(op.default)

    node_dict = freeze(result)

    return node_dict


@register_from_yaml_handler("Lag")
def _lag_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    arg = context.translate_from_yaml(yaml_dict["arg"])

    offset = None
    if "offset" in yaml_dict:
        offset = context.translate_from_yaml(yaml_dict["offset"])

    default = None
    if "default" in yaml_dict:
        default = context.translate_from_yaml(yaml_dict["default"])

    return arg.lag(offset, default)


@translate_to_yaml.register(ops.Intersection)
@translate_to_yaml.register(ops.Union)
@translate_to_yaml.register(ops.Difference)
def _set_op_to_yaml(op: ops.Set, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": type(op).__name__,
            "left": context.translate_to_yaml(op.left),
            "right": context.translate_to_yaml(op.right),
            "distinct": context.translate_to_yaml(op.distinct),
            "values": {
                name: context.translate_to_yaml(val) for name, val in op.values.items()
            },
        }
    )


set_ops_map = {
    "Intersection": ops.Intersection,
    "Union": ops.Union,
    "Difference": ops.Difference,
}


@register_from_yaml_handler("Intersection", "Union", "Difference")
def _set_op(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    left = context.translate_from_yaml(yaml_dict["left"])
    right = context.translate_from_yaml(yaml_dict["right"])
    distinct = context.translate_from_yaml(yaml_dict["distinct"])
    set_op = set_ops_map[yaml_dict["op"]]
    return set_op(left, right, distinct=distinct).to_expr()


@translate_to_yaml.register(ops.Filter)
@convert_to_node_ref
def _filter_to_yaml(op: ops.Filter, context: TranslationContext) -> dict:
    node_dict = freeze(
        {
            "op": "Filter",
            "parent": context.translate_to_yaml(op.parent),
            "predicates": [context.translate_to_yaml(pred) for pred in op.predicates],
        }
    )
    return node_dict


@register_from_yaml_handler("Filter")
def _filter_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    parent = context.translate_from_yaml(yaml_dict["parent"])
    predicates = [context.translate_from_yaml(pred) for pred in yaml_dict["predicates"]]
    filter_op = ops.Filter(parent, predicates)
    return filter_op.to_expr()


@translate_to_yaml.register(ops.Project)
@convert_to_node_ref
def _project_to_yaml(op: ops.Project, context: TranslationContext) -> dict:
    node_dict = {
        "op": "Project",
        "parent": context.translate_to_yaml(op.parent),
        "values": {
            name: context.translate_to_yaml(val) for name, val in op.values.items()
        },
    }
    return freeze(node_dict)


@register_from_yaml_handler("Project")
def _project_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    parent = context.translate_from_yaml(yaml_dict["parent"])

    values_dict = yaml_dict.get("values", {})

    values = {
        name: context.translate_from_yaml(val) for name, val in values_dict.items()
    }

    projected = parent.projection(values)
    return projected


@translate_to_yaml.register(ops.Aggregate)
@convert_to_node_ref
def _aggregate_to_yaml(op: ops.Aggregate, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "Aggregate",
            "parent": context.translate_to_yaml(op.parent),
            "by": {
                name: context.translate_to_yaml(group)
                for name, group in op.groups.items()
            },
            "metrics": {
                name: context.translate_to_yaml(metric)
                for name, metric in op.metrics.items()
            },
        }
    )


@register_from_yaml_handler("Aggregate")
def _aggregate_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    parent = context.translate_from_yaml(yaml_dict["parent"])
    by = yaml_dict.get("by", {})
    if isinstance(by, dict):
        group_mapping = {
            name: context.translate_from_yaml(expr) for name, expr in by.items()
        }
    else:
        exprs = [context.translate_from_yaml(expr) for expr in by]
        group_mapping = {expr.get_name(): expr for expr in exprs}

    metrics = {
        name: context.translate_from_yaml(metric)
        for name, metric in yaml_dict.get("metrics", {}).items()
    }

    if group_mapping:
        result = parent.group_by(list(group_mapping.values())).aggregate(metrics)
        rename_map = {
            alias: expr.get_name()
            for alias, expr in group_mapping.items()
            if alias != expr.get_name()
        }
        if rename_map:
            result = result.rename(rename_map)
    else:
        result = parent.aggregate(metrics)

    return result


@translate_to_yaml.register(ops.JoinChain)
@convert_to_node_ref
def _join_to_yaml(op: ops.JoinChain, context: TranslationContext) -> dict:
    node_dict = {
        "op": "JoinChain",
        "first": context.translate_to_yaml(op.first),
        "rest": [
            {
                "how": link.how,
                "table": context.translate_to_yaml(link.table),
                "predicates": [
                    context.translate_to_yaml(pred) for pred in link.predicates
                ],
            }
            for link in op.rest
        ],
        "values": {
            name: context.translate_to_yaml(val) for name, val in op.values.items()
        },
    }
    return freeze(node_dict)


@translate_to_yaml.register(ops.DropColumns)
@convert_to_node_ref
def _drop_columns_to_yaml(op: ops.DropColumns, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "DropColumns",
            "parent": context.translate_to_yaml(op.parent),
            "columns_to_drop": context.translate_to_yaml(op.columns_to_drop),
        }
    )


@register_from_yaml_handler("JoinChain")
def _join_chain_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    # rebuild the chain op as stored rather than replaying it through .join():
    # a replay renames the right side's fields with the default rname, which can
    # collide with the left's own `_right` columns, and the stored values then
    # dereference to the wrong side
    first = context.translate_from_yaml(yaml_dict["first"]).op()
    rest = tuple(
        ops.JoinLink(
            join["how"],
            table=context.translate_from_yaml(join["table"]).op(),
            predicates=tuple(
                context.translate_from_yaml(pred).op() for pred in join["predicates"]
            ),
        )
        for join in yaml_dict["rest"]
    )
    values = {
        name: context.translate_from_yaml(val).op()
        for name, val in yaml_dict["values"].items()
    }
    # always a Join: expr.yaml does not record whether the live expression was
    # a Join or a Table over this chain, so a later .select() on the loaded
    # expression can fold into the chain where the live one adds a Project
    return ops.JoinChain(first, rest=rest, values=values).to_expr()


@translate_to_yaml.register(ops.InSubquery)
def _in_subquery_to_yaml(op: ops.InSubquery, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "InSubquery",
            "needle": context.translate_to_yaml(op.needle),
            "haystack": context.translate_to_yaml(op.rel),
            "type": context.translate_to_yaml(op.dtype),
        }
    )


@register_from_yaml_handler("InSubquery")
def _in_subquery_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    needle = context.translate_from_yaml(yaml_dict["needle"])
    haystack = context.translate_from_yaml(yaml_dict["haystack"])
    return ops.InSubquery(haystack, needle).to_expr()


@translate_to_yaml.register(ops.Field)
def _field_to_yaml(op: ops.Field, context: TranslationContext) -> dict:
    result = {
        "op": "Field",
        "name": op.name,
        "relation": context.translate_to_yaml(op.rel),
        "type": context.translate_to_yaml(op.dtype),
    }

    if op.args and len(op.args) >= 2 and isinstance(op.args[1], str):
        underlying_name = op.args[1]
        if underlying_name != op.name:
            result["original_name"] = underlying_name

    node_dict = freeze(result)
    return node_dict


@register_from_yaml_handler("Field")
def field_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    relation = context.translate_from_yaml(yaml_dict["relation"])
    target_name = yaml_dict["name"]
    source_name = yaml_dict.get("original_name", target_name)
    field = relation[source_name]
    if target_name != source_name:
        field = field.name(target_name)

    return freeze(field)


@translate_to_yaml.register(ops.SelfReference)
def _self_reference_to_yaml(op: ops.SelfReference, context: TranslationContext) -> dict:
    result = {"op": "SelfReference", "identifier": LocalCounter(op.identifier)}
    if op.args:
        result["args"] = [context.translate_to_yaml(op.args[0])]
    return freeze(result)


@register_from_yaml_handler("SelfReference")
def _self_reference_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    underlying = None
    if "args" in yaml_dict and yaml_dict["args"]:
        underlying = context.translate_from_yaml(yaml_dict["args"][0])
    else:
        if underlying is None:
            raise NotImplementedError("No relation available for SelfReference")

    identifier = yaml_dict.get("identifier", 0)
    ref = ops.SelfReference(underlying, identifier=identifier)

    return ref.to_expr()


@translate_to_yaml.register(ops.JoinReference)
@convert_to_node_ref
def _joinreference_to_yaml(op: ops.JoinReference, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "JoinReference",
            "parent": context.translate_to_yaml(op.parent),
            "identifier": op.identifier,
        }
    )


@register_from_yaml_handler("JoinReference")
def _join_reference_from_yaml(yaml_dict: dict, context: TranslationContext) -> ir.Expr:
    # keep the reference: two join tables over one relation (a self-join, or
    # two reads that canonicalize to one node) are told apart only by it
    parent = context.translate_from_yaml(yaml_dict["parent"])
    return ops.JoinReference(parent.op(), identifier=yaml_dict["identifier"]).to_expr()


@translate_to_yaml.register(FrozenDict)
@translate_to_yaml.register(FrozenOrderedDict)
def _frozenordereddict_to_yaml(dct: dict, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": type(dct).__name__,
        }
        | {
            key: context.translate_to_yaml(value)
            if context is not None
            else translate_to_yaml(value, context)
            for key, value in dct.items()
        }
    )


@register_from_yaml_handler("FrozenOrderedDict")
def _frozenordereddict_from_yaml(
    yaml_dict: dict, context: TranslationContext
) -> FrozenOrderedDict:
    dct = FrozenOrderedDict(
        {
            key: context.translate_from_yaml(value)
            for key, value in toolz.dissoc(yaml_dict, "op").items()
        }
    )
    return dct


@register_from_yaml_handler("FrozenDict")
def _frozendict_from_yaml(yaml_dict: dict, context: TranslationContext) -> FrozenDict:
    dct = FrozenDict(
        {
            key: context.translate_from_yaml(value)
            for key, value in toolz.dissoc(yaml_dict, "op").items()
        }
    )
    return dct


@translate_to_yaml.register(HashingTag)
@translate_to_yaml.register(Tag)
@convert_to_node_ref
def _tag_to_yaml(op: Tag, context: Any) -> dict:
    return freeze(
        {
            "op": type(op).__name__,
            "parent": context.translate_to_yaml(op.parent),
            "metadata": context.translate_to_yaml(op.metadata),
        }
        | context.registry.register_schema(op.schema)
    )


_tag_classes = {"Tag": Tag, "HashingTag": HashingTag}


@register_from_yaml_handler("Tag", "HashingTag")
def _tag_from_yaml(yaml_dict: dict, context: Any) -> ibis.Expr:
    cls = _tag_classes[yaml_dict["op"]]
    schema = context.get_schema(yaml_dict[RefEnum.schema_ref])
    parent_expr = context.translate_from_yaml(yaml_dict["parent"])
    metadata = context.translate_from_yaml(yaml_dict["metadata"])
    return cls(
        schema=schema,
        parent=parent_expr.op(),
        metadata=metadata,
    ).to_expr()


@translate_to_yaml.register(CacheTag)
@convert_to_node_ref
def _cache_tag_to_yaml(op: CacheTag, context: Any) -> dict:
    return freeze(
        {
            "op": "CacheTag",
            "parent": context.translate_to_yaml(op.parent),
            "uncached": context.translate_to_yaml(op.uncached),
            "cache": translate_cache(op.cache, context),
        }
        | context.registry.register_schema(op.schema)
    )


@register_from_yaml_handler("CacheTag")
def _cache_tag_from_yaml(yaml_dict: dict, context: Any) -> ibis.Expr:
    schema = context.get_schema(yaml_dict[RefEnum.schema_ref])
    parent_expr = context.translate_from_yaml(yaml_dict["parent"])
    uncached_expr = context.translate_from_yaml(yaml_dict["uncached"])
    cache = load_cache_from_yaml(yaml_dict["cache"], context)
    return CacheTag(
        schema=schema,
        parent=parent_expr.op(),
        uncached=uncached_expr,
        cache=cache,
    ).to_expr()


@translate_to_yaml.register(ops.Argument)
def _array_filter_to_yaml(op: ops.Argument, context: Any) -> dict:
    return freeze(
        {
            "op": "Argument",
            "name": context.translate_to_yaml(op.name),
            "shape": context.translate_to_yaml(op.shape),
            "dtype": context.translate_to_yaml(op.dtype),
        }
    )


@register_from_yaml_handler("Argument")
def _array_filter_from_yaml(yaml_dict: dict, context: Any) -> ibis.Expr:
    name = context.translate_from_yaml(yaml_dict["name"])
    shape = context.translate_from_yaml(yaml_dict["shape"])
    dtype = context.translate_from_yaml(yaml_dict["dtype"])

    return ops.Argument(name, shape=shape, dtype=dtype).to_expr()


@translate_to_yaml.register(ds.DataShape)
def _columnar_to_yaml(op, context) -> dict:
    return freeze(
        {
            "op": op.__class__.__name__,
            "ndim": context.translate_to_yaml(op.ndim),
        }
    )


@register_from_yaml_handler("Columnar")
def _array_filter_from_yaml(yaml_dict: dict, context: Any) -> Any:
    return Columnar()


@translate_to_yaml.register(Schema)
@convert_to_schema_ref
def _schema_to_yaml(schema: Schema, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": schema.__class__.__name__,
            "value": freeze(toolz.valmap(context.translate_to_yaml, schema)),
        }
    )


@register_from_yaml_handler(Schema.__name__)
def _schema_from_yaml(yaml_dict: dict, context: TranslationContext) -> Schema:
    return Schema(toolz.valmap(context.translate_from_yaml, yaml_dict["value"]))


class _SklearnEstimator(abc.ABC):  # noqa: B024 (a virtual type, nothing to implement)
    """Any class with sklearn.base.BaseEstimator in its MRO.

    Matched by name, so a build whose expr holds no estimator never imports
    sklearn (about half a second).
    """

    @classmethod
    def __subclasshook__(cls, other: type) -> bool:
        return (
            "sklearn.base.BaseEstimator"
            in (f"{k.__module__}.{k.__qualname__}" for k in other.__mro__)
            or NotImplemented
        )


@translate_to_yaml.register(_SklearnEstimator)
def _sklearn_estimator_to_yaml(obj: Any, context: TranslationContext) -> dict:
    params = freeze(obj.get_params(deep=False))
    return freeze(
        {
            "op": "SklearnEstimator",
            "estimator_module": type(obj).__module__,
            "estimator_class": type(obj).__name__,
            "params": {k: context.translate_to_yaml(v) for k, v in params.items()},
        }
    )


def _import_estimator_class(module: str, classname: str):
    """Import an sklearn estimator class from module and class name."""
    import importlib  # noqa: PLC0415

    mod = importlib.import_module(module)
    return getattr(mod, classname)


def _thaw_sklearn_param(value: Any, constraint: Any) -> Any:
    """yaml freezes list params into tuples: give a list back where sklearn
    validates for a list and not a tuple (``feature_range`` stays a tuple)."""
    match value, constraint:
        case tuple(), [*options] if list in options and tuple not in options:
            return list(value)
        case _:
            return value


@register_from_yaml_handler("SklearnEstimator")
def _sklearn_estimator_from_yaml(yaml_dict: dict, context: TranslationContext) -> Any:
    cls = _import_estimator_class(
        yaml_dict["estimator_module"], yaml_dict["estimator_class"]
    )
    constraints = getattr(cls, "_parameter_constraints", {})
    params = {
        k: _thaw_sklearn_param(context.translate_from_yaml(v), constraints.get(k))
        for k, v in yaml_dict["params"].items()
    }
    return cls(**params)
