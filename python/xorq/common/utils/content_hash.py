"""Content hash for expression-graph nodes.

A node's identity is its serialized form: the yaml dict ``ibis_yaml`` builds
for it, in which every child relation is already a reference named by the
child's hash and everything else is a primitive. ``Registry.register_node``
names a node by tokenizing that dict as ``tuplify`` orders it, the scheme it
already uses for dtypes and schemas, nested values children-first so an
inline value expression of any depth costs no stack. Hashing every node of an
expression costs what serializing it costs: one translation, children first.
The hashed view leaves out the values a handler marks (a profile's ``idx``,
a generated memtable or Flight name, a view's counter, a twin RemoteTable's
ordinal); expr.yaml still stores them. A value a handler writes unmarked stays in, e.g.
the generated name of a backend table read without ``table_name``.
:func:`content_hash` translates a node and reads that hash back, so
``ibis_yaml`` (expr.yaml node labels / ``node_hash``) and lineage
extraction key the same node identically. A build serializes the prepared
expression (memtables, in-memory backend tables and relocatable reads become
bundled reads), and its lineage walks that same prepared expression in the
same translation, so every relation in a build's lineage carries the
``node_hash`` expr.yaml stores for it. Loading the build rehydrates those
reads; ``LoadedBuild.stored_nodes`` maps the loaded nodes back to the stored
ones, so a lookup by ``node_hash`` still finds them.

Leaves keep the identity their handlers give them (a backend table its
profile and name, a ``Read`` its kwargs, a memtable its contents). A value op
(``Field``, ``JoinLink``, ...) is serialized inline rather than registered and
hashes the same way. A ``Tag`` is a node like any other, so a tagged relation
and its untagged twin get different hashes.

This is not a cache key. Caches key with ``CacheStrategy.calc_key``, which
folds in each node's compiled SQL; computing that for every node is
quadratic in depth, which is why ``node_hash`` exists. A cache key on a loaded
build is ``expr.ls.get_keys()``.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

from xorq.caching.strategy import SnapshotStrategy
from xorq.common.utils.dasher import tokenize
from xorq.ibis_yaml.enums import NodeKey, RefEnum
from xorq.vendor.ibis.common.graph import Node
from xorq.vendor.ibis.expr.schema import Schema


def content_hash(
    node: Node | Schema,
    context: Any = None,
    warmed: set[Node] | None = None,
    build_format_version: int | None = None,
) -> str:
    """Return the content hash of *node*.

    Parameters
    ----------
    node
        An operation node, or a ``Schema`` (hashed directly).
    context
        A ``TranslationContext`` to translate through. Share one across the
        nodes of an expression so the graph is translated once. A caller
        that passes one owns the snapshot normalization context: it must
        open ``SnapshotStrategy().normalization_context`` over the whole
        expression first (lineage does), or a ``RemoteTable`` hashes
        differently from the standalone call. Without *context* a fresh one
        and a normalization context for *node* are used.
    warmed
        Nodes already translated into *context*, shared with the other
        calls on the same context so each node is warmed once. Mutated.
    build_format_version
        Hash *node* as a build of that format recorded it (see
        ``TranslationContext.build_format_version``); None is the current
        format. Only without *context*: a context carries its own
        ``build_format_version``, so passing both is refused.

    Contract
    --------
    Raises ``ValueError`` for both *context* and *build_format_version*.
    Raises what the node's yaml handler raises (``NotImplementedError`` for a
    type with no translation rule) and warns what it warns.
    """
    if context is not None and build_format_version is not None:
        raise ValueError(
            "pass build_format_version only without a context; set the "
            "context's own build_format_version instead"
        )
    if isinstance(node, Schema):
        return tokenize(node)
    # ibis_yaml imports this module; resolve the cycle at call time
    import xorq.ibis_yaml.translate  # noqa: PLC0415, F401
    from xorq.ibis_yaml.common import (  # noqa: PLC0415
        TranslationContext,
        node_token,
        warm_translate_to_yaml,
    )

    with ExitStack() as stack:
        if context is None:
            context = TranslationContext(build_format_version=build_format_version)
            stack.enter_context(SnapshotStrategy().normalization_context(node))
        # children first, so the handlers' recursion stays one level deep
        warm_translate_to_yaml(node, context, warmed)
        translated = context.translate_to_yaml(node)
    match translated:
        case {RefEnum.node_ref: ref}:
            return context.registry.nodes[ref][NodeKey.node_hash]
        case _:
            # inline (Union, Sort, Limit, ...): hashed as register_node
            # hashes a node_hash
            return node_token(translated, context.registry.see_through_hash)
