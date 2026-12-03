import datetime
import decimal

import pytest

import xorq.vendor.ibis as ibis
from xorq.ibis_yaml.compiler import YamlExpressionTranslator
from xorq.ibis_yaml.enums import RefEnum, RegistryEnum
from xorq.ibis_yaml.tests.conftest import get_dtype_yaml


def test_unbound_table(t, compiler):
    yaml_dict = compiler.to_yaml(t)
    node_ref = yaml_dict["expression"][RefEnum.node_ref]
    expression = yaml_dict["definitions"][RegistryEnum.nodes][node_ref]
    assert expression["op"] == "UnboundTable"
    assert expression["name"] == "test_table"
    assert expression[RefEnum.schema_ref]

    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.schema() == t.schema()
    assert roundtrip_expr.op().name == t.op().name


def test_field(t, compiler):
    expr = t.a
    yaml_dict = compiler.to_yaml(expr)

    expression = yaml_dict["expression"]
    assert expression["op"] == "Field"
    assert expression["name"] == "a"
    assert get_dtype_yaml(yaml_dict, expression) == {
        "op": "DataType",
        "type": "Int64",
        "nullable": True,
    }

    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.equals(expr)
    assert roundtrip_expr.get_name() == expr.get_name()


def test_literal(compiler):
    lit = ibis.literal(42)
    yaml_dict = compiler.to_yaml(lit)

    expression = yaml_dict["expression"]
    assert expression["op"] == "Literal"
    assert expression["value"] == 42
    dtype_yaml = yaml_dict["definitions"][RegistryEnum.dtypes][
        expression["type"][RefEnum.dtype_ref]
    ]
    assert dtype_yaml == {
        "op": "DataType",
        "type": "Int8",
        "nullable": True,
    }

    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.equals(lit)


def test_binary_op(t, compiler):
    expr = t.a + 1
    yaml_dict = compiler.to_yaml(expr)
    expression = yaml_dict["expression"]
    assert expression["op"] == "Add"
    assert expression["right"]["op"] == "Literal"

    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.equals(expr)


@pytest.mark.parametrize(
    "primitive",
    [
        (ibis.literal(True), "Boolean"),
        (ibis.literal(1), "Int8"),
        (ibis.literal(1000), "Int16"),
        (ibis.literal(1.0), "Float64"),
        (ibis.literal("hello"), "String"),
        (ibis.literal(None), "Null"),
    ],
)
def test_primitive_types(compiler, primitive):
    lit, expected_type = primitive
    yaml_dict = compiler.to_yaml(lit)

    expression = yaml_dict["expression"]
    assert expression["op"] == "Literal"
    assert get_dtype_yaml(yaml_dict, expression)["type"] == expected_type

    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.equals(lit)
    assert roundtrip_expr.type().name == lit.type().name


def test_temporal_types(compiler):
    now = datetime.datetime.now()
    today = datetime.date.today()
    time = datetime.time(12, 0)
    temporals = [
        (ibis.literal(now), "Timestamp"),
        (ibis.literal(today), "Date"),
        (ibis.literal(time), "Time"),
    ]
    for lit, expected_type in temporals:
        yaml_dict = compiler.to_yaml(lit)
        expression = yaml_dict["expression"]
        assert expression["op"] == "Literal"
        assert get_dtype_yaml(yaml_dict, expression)["type"] == expected_type

        roundtrip_expr = compiler.from_yaml(yaml_dict)
        assert roundtrip_expr.equals(lit)
        assert roundtrip_expr.type().name == lit.type().name


def test_decimal_type(compiler):
    dec = decimal.Decimal("123.45")
    lit = ibis.literal(dec)
    yaml_dict = compiler.to_yaml(lit)
    expression = yaml_dict["expression"]
    assert expression["op"] == "Literal"
    dtype_yaml = get_dtype_yaml(yaml_dict, expression)
    assert dtype_yaml["type"] == "Decimal"
    assert dtype_yaml["nullable"]

    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.equals(lit)
    assert roundtrip_expr.type().name == lit.type().name


def test_array_type(compiler):
    lit = ibis.literal([1, 2, 3])
    yaml_dict = compiler.to_yaml(lit)
    expression = yaml_dict["expression"]
    dtype_yaml = get_dtype_yaml(yaml_dict, expression)
    inner = get_dtype_yaml(yaml_dict, dtype_yaml, key="value_type")
    assert expression["op"] == "Literal"
    assert expression["value"] == (1, 2, 3)
    assert dtype_yaml["type"] == "Array"
    assert inner["type"] == "Int8"

    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.equals(lit)
    assert roundtrip_expr.type().value_type == lit.type().value_type


def test_decimal_array_literal_in_a_relation_roundtrips(t, compiler):
    lit = ibis.literal([decimal.Decimal("1.5")], type="array<decimal(5, 2)>")
    expr = t.mutate(x=lit)
    assert compiler.from_yaml(compiler.to_yaml(expr)).equals(expr)


def test_struct_array_literal_in_a_relation_roundtrips(
    t: ibis.Table, compiler: type[YamlExpressionTranslator]
) -> None:
    lit = ibis.literal([{"p": 1}], type="array<struct<p: int64>>")
    expr = t.mutate(x=lit)
    assert compiler.from_yaml(compiler.to_yaml(expr)).equals(expr)


@pytest.mark.parametrize(
    ("value", "field_type"),
    [
        pytest.param(decimal.Decimal("1.5"), "decimal(5, 2)", id="decimal"),
        pytest.param(datetime.date(2024, 1, 2), "date", id="date"),
        pytest.param(
            datetime.datetime(2024, 1, 2, 3, 4, 5), "timestamp", id="timestamp"
        ),
        pytest.param(datetime.time(3, 4, 5), "time", id="time"),
    ],
)
def test_struct_array_literal_with_a_scalar_field_roundtrips(
    t: ibis.Table,
    compiler: type[YamlExpressionTranslator],
    value: object,
    field_type: str,
) -> None:
    lit = ibis.literal([{"p": value}], type=f"array<struct<p: {field_type}>>")
    expr = t.mutate(x=lit)
    assert compiler.from_yaml(compiler.to_yaml(expr)).equals(expr)


@pytest.mark.parametrize(
    ("first", "second", "field_type"),
    [
        pytest.param(
            decimal.Decimal("1.5"),
            decimal.Decimal("2.5"),
            "decimal(5, 2)",
            id="decimal",
        ),
        pytest.param(
            datetime.date(2024, 1, 2), datetime.date(2024, 1, 3), "date", id="date"
        ),
        pytest.param(
            datetime.datetime(2024, 1, 2, 3, 4, 5),
            datetime.datetime(2024, 1, 2, 3, 4, 6),
            "timestamp",
            id="timestamp",
        ),
        pytest.param(datetime.time(3, 4, 5), datetime.time(3, 4, 6), "time", id="time"),
    ],
)
def test_struct_array_literals_differing_in_a_field_stay_apart(
    t: ibis.Table,
    compiler: type[YamlExpressionTranslator],
    first: object,
    second: object,
    field_type: str,
) -> None:
    # the two projections share a ref, and so one yaml node, unless the
    # field's value reaches the hash
    def project(value: object) -> ibis.Table:
        dtype = f"array<struct<p: {field_type}>>"
        return t.mutate(x=ibis.literal([{"p": value}], type=dtype))

    expr = project(first).union(project(second))
    assert compiler.from_yaml(compiler.to_yaml(expr)).equals(expr)


def test_map_type(compiler):
    lit = ibis.literal({"a": 1, "b": 2})
    yaml_dict = compiler.to_yaml(lit)
    expression = yaml_dict["expression"]
    dtype_yaml = get_dtype_yaml(yaml_dict, expression)
    key_dtype_yaml = get_dtype_yaml(yaml_dict, dtype_yaml, key="key_type")
    value_dtype_yaml = get_dtype_yaml(yaml_dict, dtype_yaml, key="value_type")
    assert expression["op"] == "Literal"
    assert dtype_yaml["type"] == "Map"
    assert key_dtype_yaml["type"] == "String"
    assert value_dtype_yaml["type"] == "Int8"

    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.equals(lit)
    assert roundtrip_expr.type().key_type == lit.type().key_type
    assert roundtrip_expr.type().value_type == lit.type().value_type


def test_complex_expression_roundtrip(t, compiler):
    expr = (t.a + 1).abs() * 2
    yaml_dict = compiler.to_yaml(expr)
    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.equals(expr)


def test_window_function_roundtrip(t, compiler):
    expr = t.a.sum().over(ibis.window(group_by=t.a))
    yaml_dict = compiler.to_yaml(expr)
    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.equals(expr)


def test_join_roundtrip(t, compiler, con):
    t2 = con.create_table("test_table_2", schema={"b": "int64"}, overwrite=True)
    expr = t.join(t2, t.a == t2.b)
    yaml_dict = compiler.to_yaml(expr)
    profiles = {con._profile.hash_name: con}
    roundtrip_expr = compiler.from_yaml(yaml_dict, profiles)
    assert roundtrip_expr.schema() == expr.schema()


def test_aggregation_roundtrip(t, compiler):
    expr = t.group_by(t.a).aggregate(count=t.a.count())
    yaml_dict = compiler.to_yaml(expr)
    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.schema() == expr.schema()


def test_aggregation_with_alias_roundtrip(t, compiler):
    expr = t.group_by(t.a.name("cust_id")).aggregate(count=t.a.count())
    yaml_dict = compiler.to_yaml(expr)
    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.schema() == expr.schema()


def test_table_perserves_namespace(compiler):
    expr = ibis.table({"b": "int64"}, name="t2", database="db", catalog="catalog")
    yaml_dict = compiler.to_yaml(expr)
    roundtrip_expr = compiler.from_yaml(yaml_dict)
    assert roundtrip_expr.op().namespace == expr.op().namespace
