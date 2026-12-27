from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest

import xorq.api as xo
import xorq.common.exceptions as com
from xorq.vendor.ibis.expr.types import Table


# ibis match comparison -> the pd.merge_asof arguments that mean the same
MERGE_ASOF_KWARGS = {
    operator.ge: {"direction": "backward", "allow_exact_matches": True},
    operator.gt: {"direction": "backward", "allow_exact_matches": False},
    operator.le: {"direction": "forward", "allow_exact_matches": True},
    operator.lt: {"direction": "forward", "allow_exact_matches": False},
}

LEFT = pd.DataFrame(
    {
        "id": [0, 1, 2, 3, 4, 5],
        "k": ["a", "a", "b", "b", "c", None],
        "t": [1, 5, 3, 8, 2, 4],
    }
)
RIGHT = pd.DataFrame(
    {
        "rk": ["a", "a", "b", "b", None],
        "rt": [0, 5, 3, 7, 1],
        "v": [10, 11, 12, 13, 99],
    }
)
COLUMNS = ["id", "rt", "v"]


def expected_asof(compare: Callable, by: bool, **kwargs: Any) -> pd.DataFrame:
    # SQL: a NULL key matches nothing; pandas would match None to None
    right = RIGHT.dropna(subset=["rk"]) if by else RIGHT
    by_kwargs = {"left_by": "k", "right_by": "rk"} if by else {}
    return (
        pd.merge_asof(
            LEFT.sort_values("t"),
            right.sort_values("rt"),
            left_on="t",
            right_on="rt",
            **by_kwargs,
            **MERGE_ASOF_KWARGS[compare],
            **kwargs,
        )
        .sort_values("id")
        .reset_index(drop=True)[COLUMNS]
    )


def execute_sorted(expr: Table, columns: list[str]) -> pd.DataFrame:
    return expr.execute().sort_values("id").reset_index(drop=True)[columns]


COMPARES = [
    pytest.param(operator.ge, id="ge"),
    pytest.param(operator.gt, id="gt"),
    pytest.param(operator.le, id="le"),
    pytest.param(operator.lt, id="lt"),
]


@pytest.mark.parametrize(
    "by", [pytest.param(True, id="by"), pytest.param(False, id="no-by")]
)
@pytest.mark.parametrize("compare", COMPARES)
def test_asof_join_matches_merge_asof(compare: Callable, by: bool) -> None:
    left, right = xo.memtable(LEFT), xo.memtable(RIGHT)
    expr = left.asof_join(
        right,
        on=compare(left.t, right.rt),
        predicates=[left.k == right.rk] if by else [],
    )
    pd.testing.assert_frame_equal(
        execute_sorted(expr, COLUMNS), expected_asof(compare, by), check_dtype=False
    )


@pytest.mark.parametrize("compare", COMPARES[::2])
def test_asof_join_tolerance_matches_merge_asof(compare: Callable) -> None:
    left, right = xo.memtable(LEFT), xo.memtable(RIGHT)
    expr = left.asof_join(
        right,
        on=compare(left.t, right.rt),
        predicates=[left.k == right.rk],
        tolerance=1,
    )
    pd.testing.assert_frame_equal(
        execute_sorted(expr, COLUMNS),
        expected_asof(compare, by=True, tolerance=1),
        check_dtype=False,
    )


def test_asof_join_null_match_values_never_match() -> None:
    # pd.merge_asof refuses NULL `on` values, so the SQL result is spelled out
    left = xo.memtable(
        {"id": [0, 1], "t": [None, 2]}, schema={"id": "int64", "t": "int64"}
    )
    right = xo.memtable(
        {"rt": [None, 1], "v": [10, 11]}, schema={"rt": "int64", "v": "int64"}
    )
    expr = left.asof_join(right, on=left.t >= right.rt)
    pd.testing.assert_frame_equal(
        execute_sorted(expr, ["id", "v"]),
        pd.DataFrame({"id": [0, 1], "v": [None, 11.0]}),
        check_dtype=False,
    )


def test_asof_join_non_equality_predicate_raises_at_compile() -> None:
    left, right = xo.memtable(LEFT), xo.memtable(RIGHT)
    expr = left.asof_join(
        right, on=left.t >= right.rt, predicates=[left.k == right.rk, right.v > 10]
    )
    with pytest.raises(com.UnsupportedOperationError, match="equality"):
        xo.to_sql(expr)


@pytest.mark.parametrize("compare", COMPARES)
def test_asof_join_right_operand_first_matches_merge_asof(compare: Callable) -> None:
    # `right.rt <= left.t` means the same as `left.t >= right.rt`
    flipped = {
        operator.ge: operator.le,
        operator.gt: operator.lt,
        operator.le: operator.ge,
        operator.lt: operator.gt,
    }[compare]
    left, right = xo.memtable(LEFT), xo.memtable(RIGHT)
    expr = left.asof_join(
        right, on=flipped(right.rt, left.t), predicates=[left.k == right.rk]
    )
    pd.testing.assert_frame_equal(
        execute_sorted(expr, COLUMNS),
        expected_asof(compare, by=True),
        check_dtype=False,
    )


def test_asof_join_one_sided_equality_raises_at_compile() -> None:
    left, right = xo.memtable(LEFT), xo.memtable(RIGHT)
    expr = left.asof_join(right, on=left.t >= right.rt, predicates=[right.rk == "a"])
    with pytest.raises(com.UnsupportedOperationError, match="equality"):
        xo.to_sql(expr)


def test_asof_join_and_of_equalities_matches_merge_asof() -> None:
    left, right = xo.memtable(LEFT), xo.memtable(RIGHT)
    expr = left.asof_join(
        right,
        on=left.t >= right.rt,
        predicates=(left.k == right.rk) & (left.k.upper() == right.rk.upper()),
    )
    pd.testing.assert_frame_equal(
        execute_sorted(expr, COLUMNS),
        expected_asof(operator.ge, by=True),
        check_dtype=False,
    )
