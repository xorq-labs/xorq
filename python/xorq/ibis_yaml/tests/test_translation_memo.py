"""The yaml translation memo lives and dies with its TranslationContext."""

from __future__ import annotations

import gc
import weakref

import xorq.api as xo
import xorq.ibis_yaml.translate  # noqa: F401 (registers the handlers)
from xorq.ibis_yaml.common import TranslationContext
from xorq.ibis_yaml.enums import RefEnum


def _expr() -> xo.Table:
    t = xo.table({"a": "int64", "b": "string"}, name="memo_source")
    return t.filter(t.a > 1).select("a", "b")


def test_a_context_frees_its_registry_after_a_round_trip() -> None:
    context = TranslationContext()
    translated = context.translate_to_yaml(_expr().op())
    context.translate_from_yaml(translated)
    registry = weakref.ref(context.registry)
    del context, translated
    gc.collect()
    assert registry() is None


def test_one_context_translates_an_op_once() -> None:
    context = TranslationContext()
    op = _expr().op()
    assert context.translate_to_yaml(op) is context.translate_to_yaml(op)


def test_one_context_loads_a_node_once() -> None:
    context = TranslationContext()
    ref = context.translate_to_yaml(_expr().op())[RefEnum.node_ref]
    assert context.get_node(ref) is context.get_node(ref)


def test_two_contexts_translate_apart() -> None:
    op = _expr().op()
    first, second = TranslationContext(), TranslationContext()
    assert first.translate_to_yaml(op) == second.translate_to_yaml(op)
    assert second.registry.nodes == first.registry.nodes


def test_the_memo_keeps_equal_values_of_other_types_apart() -> None:
    context = TranslationContext()
    assert context.translate_from_yaml(1) is 1  # noqa: F632
    assert context.translate_from_yaml(True) is True
