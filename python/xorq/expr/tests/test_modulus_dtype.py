import pytest

import xorq.api as xo
import xorq.expr.datatypes as dt


t = xo.table({"x": "int64", "i": "int8", "u": "uint8"}, name="t")


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        pytest.param(lambda: t.x % 0, dt.int64, id="column-mod-literal-zero"),
        pytest.param(lambda: t.i % 0, dt.int8, id="narrow-column-mod-literal-zero"),
        pytest.param(lambda: xo.literal(5) % 0, dt.int8, id="literal-mod-zero"),
        # an unsigned type's lower bound is 0, so no zero is written at all;
        # 5 % u lies in [0, 5]
        pytest.param(lambda: xo.literal(5) % t.u, dt.int8, id="literal-mod-unsigned"),
        pytest.param(lambda: t.u % t.u, dt.uint8, id="unsigned-mod-unsigned"),
    ],
)
def test_modulus_by_a_possible_zero_has_a_type(make, expected):
    assert make().type() == expected


def test_modulus_dtype_unchanged_without_zero():
    assert (t.x % 3).type() == dt.int64
    assert (t.i % 300).type() == dt.int16
