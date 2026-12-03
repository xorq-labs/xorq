from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import pytest
import sqlglot.expressions as sge
from attr import evolve

import xorq.api as xo
import xorq.vendor.ibis.expr.operations as ops
from xorq.ibis_yaml.compiler import (
    YamlExpressionTranslator,
    build_expr,
    load_expr,
)


TS = datetime.datetime(2024, 1, 2, 3, 4, 5, 6)
TS_UTC = datetime.datetime(2024, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)


def sqlglot_converts_time() -> bool:
    try:
        sge.convert(datetime.time(0))
    except ValueError:
        return False
    return True


# The datafusion compiler hands struct field values to sqlglot's convert
# unvisited, and convert learned datetime.time after the sqlglot floor.
OLD_SQLGLOT_TIME = pytest.mark.xfail(
    not sqlglot_converts_time(),
    raises=ValueError,
    strict=True,
    reason="this sqlglot cannot convert a time struct field to SQL",
)


@pytest.mark.parametrize(
    ("value", "dtype"),
    (
        pytest.param(
            [{"f": datetime.date(2024, 1, 2)}], "array<struct<f: date>>", id="date"
        ),
        pytest.param([{"f": TS}], "array<struct<f: timestamp>>", id="timestamp"),
        pytest.param(
            [{"f": TS_UTC}], "array<struct<f: timestamp('UTC')>>", id="timestamp_tz"
        ),
        # an aware value under a naive dtype keeps its tzinfo, so a writer that
        # drops the offset loads back a different (naive) value
        pytest.param(
            [{"f": TS_UTC}], "array<struct<f: timestamp>>", id="timestamp_aware_value"
        ),
        pytest.param(
            [{"f": datetime.time(3, 4, 5, 6)}],
            "array<struct<f: time>>",
            id="time",
            marks=OLD_SQLGLOT_TIME,
        ),
        pytest.param(
            [{"f": {"k": datetime.date(2024, 1, 2)}}],
            "array<struct<f: map<string, date>>>",
            id="map_date",
        ),
    ),
)
def test_build_expr_round_trips_temporal_nested_literal(
    tmp_path: Path, value: Any, dtype: str
) -> None:
    expr = xo.memtable({"a": [1]}).mutate(x=xo.literal(value, type=dtype))

    build_path = build_expr(expr, builds_dir=tmp_path / "first")
    rebuild_path = build_expr(expr, builds_dir=tmp_path / "second")
    loaded = load_expr(build_path)

    # same-process determinism only; the value check below is what pins the fix
    assert build_path.name == rebuild_path.name
    assert (build_path / "expr.yaml").read_bytes() == (
        rebuild_path / "expr.yaml"
    ).read_bytes()
    assert loaded.x.type() == expr.x.type()
    (expected,) = expr.op().find(ops.Literal)
    (actual,) = loaded.op().find(ops.Literal)
    assert actual.value == expected.value
    assert actual.dtype == expected.dtype


# bytes that are not utf-8, so a writer that decodes them as text fails
BLOB = b"\x00\xffab"


@pytest.mark.parametrize(
    ("value", "dtype"),
    (
        pytest.param(BLOB, "binary", id="binary"),
        pytest.param([{"f": BLOB}], "array<struct<f: binary>>", id="struct_binary"),
        pytest.param([BLOB, None], "array<binary>", id="array_binary"),
        pytest.param({"k": BLOB}, "map<string, binary>", id="map_binary"),
        # a null container: the loader must not recurse into None
        pytest.param(None, "array<binary>", id="null_array_binary"),
    ),
)
def test_build_expr_round_trips_binary_literal(
    tmp_path: Path, value: Any, dtype: str
) -> None:
    expr = xo.memtable({"a": [1]}).mutate(x=xo.literal(value, type=dtype))

    loaded = load_expr(build_expr(expr, builds_dir=tmp_path))

    (expected,) = expr.op().find(ops.Literal)
    (actual,) = loaded.op().find(ops.Literal)
    assert actual.value == expected.value
    assert actual.dtype == expected.dtype


def test_translator_round_trips_raw_binary_literal() -> None:
    # to_yaml leaves a literal's bytes value raw (the file writer encodes it),
    # so the loader must pass a non-str binary value through undecoded
    con = xo.connect()
    expr = con.create_table("t", {"a": [1]}).mutate(x=xo.literal(BLOB, type="binary"))
    profiles = {con._profile.hash_name: con}

    loaded = YamlExpressionTranslator.from_yaml(
        YamlExpressionTranslator.to_yaml(expr, profiles), profiles
    )

    (actual,) = loaded.op().find(ops.Literal)
    assert actual.value == BLOB


@pytest.mark.parametrize(
    "value",
    (
        pytest.param(b"\x30\x82secret", id="bytes"),
        pytest.param({"k": b"\x30\x82secret"}, id="nested_bytes"),
        pytest.param([b"\x30\x82secret"], id="list_bytes"),
    ),
)
def test_build_expr_refuses_bytes_profile_kwarg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: Any
) -> None:
    # a bytes connection kwarg is a secret (a snowflake DER private_key); the
    # base64 encode for literal values must not write it to profiles.yaml
    con = xo.connect()
    expr = con.create_table("t", {"a": [1]}).mutate(b=1)
    profile = con._profile
    # idx=0 is already canonical, so normalize_profiles does not re-connect
    # the backend with a kwarg its connect does not take
    monkeypatch.setattr(
        con,
        "_profile",
        evolve(
            profile,
            kwargs_tuple=(*profile.kwargs_tuple, ("private_key", value)),
            idx=0,
        ),
    )

    with pytest.raises(TypeError, match="'private_key' holds bytes"):
        build_expr(expr, builds_dir=tmp_path)
    assert not tuple(tmp_path.rglob("profiles.yaml"))
