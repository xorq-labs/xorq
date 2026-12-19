from typing import Any, Dict

import toolz

import xorq.expr.datatypes as dt
import xorq.expr.udf as udf
import xorq.vendor.ibis.expr.operations as ops
import xorq.vendor.ibis.expr.rules as rlz
from xorq.common.utils.dasher import tokenize
from xorq.expr.relations import FlightExpr, FlightUDXF
from xorq.ibis_yaml.common import (
    TranslationContext,
    pickled_callable,
    register_from_yaml_handler,
    register_pickled,
    serialize_callable,
    translate_from_yaml,
    translate_to_yaml,
    unpickled_callable,
)
from xorq.ibis_yaml.enums import RefEnum, RegistryEnum
from xorq.ibis_yaml.utils import Pickled, freeze, to_yaml_name
from xorq.vendor import ibis
from xorq.vendor.ibis.common.annotations import Argument
from xorq.vendor.ibis.common.collections import FrozenDict


@translate_to_yaml.register(ops.ScalarUDF)
def _scalar_udf_to_yaml(op: ops.ScalarUDF, compiler: Any) -> dict:
    input_type = getattr(op.__class__, "__input_type__", None)

    if input_type not in [ops.udf.InputType.BUILTIN, ops.udf.InputType.PYARROW]:
        raise NotImplementedError(
            f"Translation of UDFs with input type {getattr(op.__class__, '__input_type__', None)} is not supported"
        )
    # an empty namespace is not written, so expr.yaml of a UDF without
    # database/catalog (and its build hash) is unchanged
    namespace = (
        {"namespace": compiler.translate_to_yaml(op.__udf_namespace__)}
        if op.__udf_namespace__ != ops.Namespace()
        else {}
    )
    # of the config only volatility is kept, and only when set; AggUDF and
    # ExprScalarUDF write their whole meta, but converging would change
    # the expr.yaml (and build hash) of existing scalar UDF builds
    volatility = (
        {"volatility": volatility}
        if (volatility := op.__config__.get("volatility")) is not None
        else {}
    )
    return freeze(
        {
            "op": "ScalarUDF",
            "func_name": op.__func_name__,
            "input_type": str(input_type),
            "args": [compiler.translate_to_yaml(arg) for arg in op.args],
            "type": translate_to_yaml(op.dtype, None),
            "pickle": pickled_callable(op.__func__, compiler),
            "module": op.__module__,
            "class_name": op.__func_name__,
            # no arg_names: the loader names fields after the args, so a
            # stored op.__argnames__ would not survive load (and dir(op)
            # would rehash every UDF node on a new Node method)
        }
        | namespace
        | volatility
    )


@register_from_yaml_handler("ScalarUDF")
def _scalar_udf_from_yaml(yaml_dict: dict, compiler: any) -> any:
    encoded_fn = yaml_dict.get("pickle")
    if not encoded_fn:
        raise ValueError("Missing pickle data for ScalarUDF")
    fn = unpickled_callable(encoded_fn, compiler)

    args_yaml = yaml_dict.get("args", [])
    args = [translate_from_yaml(arg, compiler) for arg in args_yaml]
    if not args:
        raise ValueError("ScalarUDF requires at least one argument")

    input_type_str = yaml_dict.get("input_type")

    if input_type_str == "InputType.BUILTIN":
        input_type = ops.udf.InputType.BUILTIN
    elif input_type_str == "InputType.PYARROW":
        input_type = ops.udf.InputType.PYARROW
    else:
        raise ValueError(f"Unsupported input type: {input_type_str}")

    dtype = dt.dtype(yaml_dict["type"]["type"])
    class_name = yaml_dict.get("class_name", yaml_dict["func_name"])

    schema = {}
    for i, arg_yaml in enumerate(args_yaml):
        arg_name = f"arg{i}"

        if RefEnum.node_ref in arg_yaml and (
            node := compiler.definitions[RegistryEnum.nodes].get(
                arg_yaml[RefEnum.node_ref]
            )
        ):
            if node.get("op") == "Field" and "name" in node:
                arg_name = node["name"]

        schema[arg_name] = args[i].type()

    fields = {}
    for name, typ in schema.items():
        fields[name] = Argument(pattern=rlz.ValueOf(typ), typehint=typ)

    meta = {
        "dtype": dtype,
        "__input_type__": input_type,
        "__func__": udf.property_wrap_fn(fn),
        "__config__": (
            FrozenDict(volatility=yaml_dict["volatility"])
            if "volatility" in yaml_dict
            else FrozenDict()
        ),
        "__udf_namespace__": (
            translate_from_yaml(yaml_dict["namespace"], compiler)
            if "namespace" in yaml_dict
            else ops.Namespace()
        ),
        "__module__": yaml_dict.get("module", "__main__"),
        "__func_name__": yaml_dict["func_name"],
    }

    kwds = {**fields, **meta}
    node = type(
        class_name,
        (ops.ScalarUDF,),
        kwds,
    )

    return node(*args).to_expr()


@translate_to_yaml.register(dict)
def _dict_to_yaml(dct: dict, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "dict",
        }
        | {key: context.translate_to_yaml(value) for key, value in dct.items()}
    )


@register_from_yaml_handler("dict")
def _dict_from_yaml(yaml_dict: dict, context: TranslationContext) -> any:
    dct = {
        key: context.translate_from_yaml(value)
        for key, value in toolz.dissoc(yaml_dict, "op").items()
    }
    return dct


@translate_to_yaml.register(ops.Namespace)
def _namespace_to_yaml(ns: ops.Namespace, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "Namespace",
            "dict": dict(zip(ns.argnames, ns.args)),
        }
    )


@register_from_yaml_handler("Namespace")
def _namespace_from_yaml(yaml_dict: dict, compiler: any) -> any:
    return ops.Namespace(**yaml_dict["dict"])


@translate_to_yaml.register(ops.udf.InputType)
def _inputtype_to_yaml(it: ops.udf.InputType, context: TranslationContext) -> dict:
    return freeze(
        {
            "op": "InputType",
            "name": it.name,
        }
    )


@register_from_yaml_handler("InputType")
def _inputtype_from_yaml(yaml_dict: dict, context: TranslationContext) -> any:
    return getattr(ops.udf.InputType, yaml_dict["name"])


def require_input_types(input_types, op):
    if (input_type := getattr(op.__class__, "__input_type__", None)) not in input_types:
        raise NotImplementedError(
            f"Translation of UDFs with input type {input_type} is not supported"
            f"\n\tsupported input types: {input_types}"
        )


def make_op_kwargs(op):
    argnames = op.argnames
    if argnames and argnames[-1] == "where":
        (*argnames, _) = argnames
    kwargs = dict(zip(argnames, op.args))
    return kwargs


def kwargs_to_schema(kwargs, names=None):
    # names keeps the column order: the schema registry does not
    return ibis.schema(
        dict(zip(names or kwargs, (arg.type() for arg in kwargs.values())))
    )


@translate_to_yaml.register(ops.udf.AggUDF)
def _aggudf_to_yaml(op: ops.udf.AggUDF, compiler: Any) -> dict:
    require_input_types((ops.udf.InputType.PYARROW,), op)
    kwargs = make_op_kwargs(op)
    meta = {
        name: getattr(op, name)
        for name in (
            "dtype",
            "__config__",
            "__input_type__",
            "__udf_namespace__",
            "__module__",
            "__func_name__",
        )
    }
    return freeze(
        {
            "op": "AggUDF",
            "class_name": op.__func_name__,
            "kwargs": compiler.translate_to_yaml(freeze(kwargs)),
            "meta": compiler.translate_to_yaml(freeze(meta)),
        }
    )


@register_from_yaml_handler("AggUDF")
def _aggudf_from_yaml(yaml_dict: dict, compiler: any) -> any:
    (kwargs, meta) = (
        translate_from_yaml(yaml_dict[name], compiler) for name in ("kwargs", "meta")
    )
    fields = {
        argname: Argument(pattern=rlz.ValueOf(typ), typehint=typ)
        for (argname, typ) in ((argname, arg.type()) for argname, arg in kwargs.items())
    }
    #
    class_name = yaml_dict["class_name"]
    bases = (ops.udf.AggUDF,)
    kwds = fields | meta

    config = meta["__config__"]
    if "fn" in config:
        # pass Schema, not dict, to match the live agg.pandas_df build path (see ExprScalarUDF below)
        kwds["__func__"] = udf.make_dunder_func(
            config["fn"], kwargs_to_schema(kwargs, config.get("names"))
        )
    elif evaluate := next(
        (
            config[key]
            for key in ("evaluate", "evaluate_all", "evaluate_all_with_rank")
            if key in config
        ),
        None,
    ):
        kwds["__func__"] = udf.property_wrap_fn(evaluate)

    node = type(
        class_name,
        bases,
        kwds,
    )
    return node(**kwargs).to_expr()


@translate_to_yaml.register(udf.ExprScalarUDF)
def _exprscalarudf_to_yaml(op: udf.ExprScalarUDF, compiler: Any) -> dict:
    require_input_types((ops.udf.InputType.PYARROW,), op)
    kwargs = make_op_kwargs(op)
    meta = {
        name: getattr(op, name)
        for name in (
            "dtype",
            "__input_type__",
            "__config__",
            "__udf_namespace__",
            "__module__",
            "__func_name__",
        )
    }
    return freeze(
        {
            "op": udf.ExprScalarUDF.__name__,
            "class_name": op.__func_name__,
            "kwargs": compiler.translate_to_yaml(freeze(kwargs)),
            "meta": compiler.translate_to_yaml(freeze(meta)),
        }
    )


@register_from_yaml_handler(udf.ExprScalarUDF.__name__)
def _aggudf_from_yaml(yaml_dict: dict, compiler: any) -> any:
    (kwargs, meta) = (
        translate_from_yaml(yaml_dict[name], compiler) for name in ("kwargs", "meta")
    )
    fields = {
        argname: Argument(pattern=rlz.ValueOf(typ), typehint=typ)
        for (argname, typ) in ((argname, arg.type()) for argname, arg in kwargs.items())
    }
    #
    class_name = yaml_dict["class_name"]
    bases = (udf.ExprScalarUDF,)
    kwds = (
        fields
        | meta
        | {
            "__func__": udf.make_expr_scalar_udf_dunder_func(
                meta["__config__"]["fn"],
                kwargs_to_schema(kwargs, meta["__config__"].get("names")),
                meta["dtype"],
            )
        }
    )
    node = type(
        class_name,
        bases,
        kwds,
    )
    return node(**kwargs).to_expr()


@translate_to_yaml.register(FlightExpr)
def flight_expr_to_yaml(op: FlightExpr, context: any) -> dict:
    input_expr_yaml = context.translate_to_yaml(op.input_expr)
    unbound_expr_yaml = context.translate_to_yaml(op.unbound_expr)
    make_server_pickle = pickled_callable(op.make_server, context)
    make_connection_pickle = pickled_callable(op.make_connection, context)
    return freeze(
        {
            "op": "FlightExpr",
            "name": to_yaml_name(op.name),
            "input_expr": input_expr_yaml,
            "unbound_expr": unbound_expr_yaml,
            "make_server": make_server_pickle,
            "make_connection": make_connection_pickle,
            "do_instrument_reader": op.do_instrument_reader,
        }
        | context.registry.register_schema(op.schema)
    )


@register_from_yaml_handler("FlightExpr")
def flight_expr_from_yaml(yaml_dict: Dict, context: Any) -> Any:
    name = yaml_dict.get("name")
    input_expr_yaml = yaml_dict.get("input_expr")
    unbound_expr_yaml = yaml_dict.get("unbound_expr")
    make_server_pickle = yaml_dict.get("make_server")
    make_connection_pickle = yaml_dict.get("make_connection")
    do_instrument_reader = yaml_dict.get("do_instrument_reader", False)

    input_expr = context.translate_from_yaml(input_expr_yaml)
    unbound_expr = context.translate_from_yaml(unbound_expr_yaml)

    make_server = (
        unpickled_callable(make_server_pickle, context) if make_server_pickle else None
    )
    make_connection = (
        unpickled_callable(make_connection_pickle, context)
        if make_connection_pickle
        else None
    )

    return FlightExpr.from_exprs(
        input_expr=input_expr,
        unbound_expr=unbound_expr,
        make_server=make_server,
        make_connection=make_connection,
        name=name,
        do_instrument_reader=do_instrument_reader,
    ).to_expr()


@translate_to_yaml.register(FlightUDXF)
def flight_udxf_to_yaml(op: FlightUDXF, context: any) -> dict:
    input_expr_yaml = context.translate_to_yaml(op.input_expr)
    # identified as dasher's normalize_flight_udxf does: op.udxf is the
    # exchanger class (its type is the metaclass), and two exchangers that
    # inherit exchange_f differ by qualname alone
    udxf_pickle = register_pickled(
        Pickled(
            serialize_callable(op.udxf),
            tokenize((op.udxf.__qualname__, getattr(op.udxf, "exchange_f", None))),
        ),
        context,
    )
    make_server_pickle = pickled_callable(op.make_server, context)
    make_connection_pickle = pickled_callable(op.make_connection, context)

    return freeze(
        {
            "op": "FlightUDXF",
            "name": to_yaml_name(op.name),
            "input_expr": input_expr_yaml,
            "udxf": udxf_pickle,
            "make_server": make_server_pickle,
            "make_connection": make_connection_pickle,
            "do_instrument_reader": op.do_instrument_reader,
        }
        | context.registry.register_schema(op.schema)
    )


@register_from_yaml_handler("FlightUDXF")
def flight_udxf_from_yaml(yaml_dict: Dict, context: Any) -> Any:
    name = yaml_dict.get("name")
    input_expr_yaml = yaml_dict.get("input_expr")
    udxf_pickle = yaml_dict.get("udxf")
    make_server_pickle = yaml_dict.get("make_server")
    make_connection_pickle = yaml_dict.get("make_connection")
    do_instrument_reader = yaml_dict.get("do_instrument_reader", False)

    input_expr = context.translate_from_yaml(input_expr_yaml)
    udxf = unpickled_callable(udxf_pickle, context)
    make_server = (
        unpickled_callable(make_server_pickle, context) if make_server_pickle else None
    )
    make_connection = (
        unpickled_callable(make_connection_pickle, context)
        if make_connection_pickle
        else None
    )

    return FlightUDXF.from_expr(
        input_expr=input_expr,
        udxf=udxf,
        make_server=make_server,
        make_connection=make_connection,
        name=name,
        do_instrument_reader=do_instrument_reader,
    ).to_expr()
