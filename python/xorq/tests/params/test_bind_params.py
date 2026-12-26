"""Tests for bind_params name-based parameter binding."""

from datetime import date

import pytest

import xorq.api as xo
from xorq.common.utils.graph_utils import walk_nodes
from xorq.expr.operations import NamedScalarParameter


def test_bind_replaces_all_params():
    threshold = xo.param("threshold", "float64")
    t = xo.memtable({"x": [1.0, 2.0, 3.0]})
    expr = t.filter(t.x > threshold)
    bound = xo.bind_params(expr, {"threshold": 1.5})
    assert walk_nodes(NamedScalarParameter, bound) == ()


def test_bind_produces_correct_results():
    threshold = xo.param("threshold", "float64")
    t = xo.memtable({"x": [1.0, 2.0, 3.0]})
    expr = t.filter(t.x > threshold)
    result = xo.bind_params(expr, {"threshold": 1.5}).execute()
    assert list(result["x"]) == [2.0, 3.0]


def test_bind_applies_default_for_omitted_param():
    threshold = xo.param("threshold", "float64", default=1.5)
    t = xo.memtable({"x": [1.0, 2.0, 3.0]})
    expr = t.filter(t.x > threshold)
    result = xo.bind_params(expr, {}).execute()
    assert list(result["x"]) == [2.0, 3.0]


def test_bind_explicit_value_overrides_default():
    threshold = xo.param("threshold", "float64", default=0.0)
    t = xo.memtable({"x": [1.0, 2.0, 3.0]})
    expr = t.filter(t.x > threshold)
    result = xo.bind_params(expr, {"threshold": 2.5}).execute()
    assert list(result["x"]) == [3.0]


def test_bind_raises_on_missing_required_param():
    threshold = xo.param("threshold", "float64")
    t = xo.memtable({"x": [1.0]})
    expr = t.filter(t.x > threshold)
    with pytest.raises(ValueError, match="Missing required parameters"):
        xo.bind_params(expr, {})


def test_bind_multiple_params():
    lo = xo.param("lo", "float64")
    hi = xo.param("hi", "float64")
    t = xo.memtable({"x": [1.0, 2.0, 3.0]})
    expr = t.filter((t.x > lo) & (t.x < hi))
    result = xo.bind_params(expr, {"lo": 1.0, "hi": 3.0}).execute()
    assert list(result["x"]) == [2.0]


def test_bind_date_param():
    cutoff = xo.param("cutoff", "date")
    t = xo.memtable({"d": [date(2024, 1, 1), date(2024, 6, 1), date(2024, 12, 1)]})
    expr = t.filter(t.d >= cutoff)
    result = xo.bind_params(expr, {"cutoff": date(2024, 6, 1)}).execute()
    assert len(result) == 2


def test_bind_raises_on_inapplicable_param():
    threshold = xo.param("threshold", "float64")
    t = xo.memtable({"x": [1.0, 2.0]})
    expr = t.filter(t.x > threshold)
    with pytest.raises(TypeError, match="unexpected extra parameter"):
        xo.bind_params(expr, {"threshold": 1.0, "bogus": 42})


def test_bind_raises_on_incompatible_value_type():
    cutoff = xo.param("cutoff", "date")
    t = xo.memtable({"d": [date(2024, 1, 1)]})
    expr = t.filter(t.d >= cutoff)
    with pytest.raises(TypeError, match="not compatible with declared dtype"):
        xo.bind_params(expr, {"cutoff": 42})


def _join_on_shared_name(left_param, right_param):
    # two filters of one table, each on its own param of the same name, joined:
    # the shape that composing two saved entries with a common param gives
    t = xo.memtable({"k": [1, 2, 3], "p": [10, 11, 11], "v": [1.0, 2.0, 3.0]})
    left = t.filter(t.p == left_param)
    right = t.view()
    right = right.filter(right.p == right_param).select("k", w="v")
    return left.join(right, "k")


@pytest.mark.parametrize(
    ("left_default", "right_default", "params", "expected_rows"),
    (
        pytest.param(10, 10, {}, 1, id="equal-defaults"),
        pytest.param(10, 10, {"rp": 11}, 2, id="equal-defaults-value"),
        pytest.param(10, 11, {"rp": 11}, 2, id="different-defaults-value"),
        pytest.param(10, None, {"rp": 11}, 2, id="one-default-value"),
        pytest.param(10, None, {}, 1, id="one-default"),
        pytest.param(None, None, {"rp": 11}, 2, id="no-defaults-value"),
    ),
)
def test_bind_every_param_sharing_a_name(
    left_default, right_default, params, expected_rows
):
    def make(default):
        kwargs = {} if default is None else {"default": default}
        return xo.param("rp", "int64", **kwargs)

    expr = _join_on_shared_name(make(left_default), make(right_default))
    bound = xo.bind_params(expr, params)
    assert walk_nodes(NamedScalarParameter, bound) == ()
    assert len(bound.execute()) == expected_rows
    assert len(expr.execute(params=params)) == expected_rows


def test_bind_raises_on_conflicting_defaults_of_one_name():
    expr = _join_on_shared_name(
        xo.param("rp", "int64", default=10), xo.param("rp", "int64", default=11)
    )
    with pytest.raises(
        ValueError, match=r"conflicting defaults.*rp \(defaults 10, 11\)"
    ) as excinfo:
        xo.bind_params(expr, {})
    # The message names both ways out: one value, or a rename.
    assert "-p name=value" in str(excinfo.value)
    assert "--rename-params" in str(excinfo.value)


def test_bind_raises_on_missing_param_sharing_a_name():
    expr = _join_on_shared_name(xo.param("rp", "int64"), xo.param("rp", "int64"))
    with pytest.raises(ValueError, match=r"Missing required parameters: rp \(int64\)"):
        xo.bind_params(expr, {})


def test_bind_checks_the_value_against_every_param_sharing_a_name():
    t = xo.memtable({"x": [1, 2], "s": ["a", "b"]})
    expr = t.filter(
        (t.x > xo.param("rp", "int64", default=0))
        & (t.s != xo.param("rp", "string", default="z"))
    )
    with pytest.raises(TypeError, match="declared dtype string"):
        xo.bind_params(expr, {"rp": 1})


def test_bind_checks_a_borrowed_default_against_every_param_sharing_a_name():
    t = xo.memtable({"x": [1, 2], "s": ["a", "b"]})
    expr = t.filter(
        (t.x > xo.param("rp", "int64", default=1)) & (t.s != xo.param("rp", "string"))
    )
    with pytest.raises(TypeError, match="default 1 is not compatible.*string"):
        xo.bind_params(expr, {})


def test_bind_reports_missing_and_conflicting_params_together():
    t = xo.memtable({"x": [1, 2]})
    expr = t.filter(
        (t.x > xo.param("a", "int64", default=1))
        & (t.x > xo.param("a", "int64", default=2))
        & (t.x < xo.param("b", "int64"))
    )
    with pytest.raises(ValueError, match=r"(?s)Missing.*b \(int64\).*conflicting.*a"):
        xo.bind_params(expr, {})
