from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import TYPE_CHECKING

from attr import Attribute, field, frozen
from attr.validators import deep_iterable, instance_of, optional

from xorq.catalog.bind import (
    CatalogTag,
    _eval_code,
    _make_source_expr,
    _validate_one_catalog,
    bind,
)
from xorq.catalog.catalog import CatalogEntry


if TYPE_CHECKING:
    from xorq.vendor.ibis.expr.types.core import Expr


def _same_catalog(instance, attribute: Attribute, value):
    if value:
        _validate_one_catalog(instance.source, value)


@frozen
class ExprComposer:
    """A recipe for composing catalog entries into an expression.

    Accepts a source entry with optional transforms and/or inline code.
    A bare source (no transforms, no code) produces the source expression
    directly.  Provenance tags (``HashingTag``) are applied by ``bind()``
    and ``_resolve_source`` automatically — this class adds code-step
    tagging on top.
    """

    source = field(validator=instance_of(CatalogEntry))
    transforms = field(
        factory=tuple,
        converter=tuple,
        validator=[deep_iterable(instance_of(CatalogEntry)), _same_catalog],
    )
    code = field(default=None, validator=optional(instance_of(str)))
    alias = field(default=None, validator=optional(instance_of(str)))
    # How ``source`` hydrates its connections (a dict or a SessionPool, see
    # ``bind``); not part of the recipe.
    con_cache = field(default=None, eq=False, repr=False)

    @cached_property
    def expr(self):
        if self.transforms:
            current = bind(
                self.source,
                *self.transforms,
                alias=self.alias,
                con_cache=self.con_cache,
            )
        else:
            current = _make_source_expr(
                self.source, alias=self.alias, con_cache=self.con_cache
            )

        if self.code is not None:
            current = _eval_code(self.code, current)
            current = current.hashing_tag(CatalogTag.CODE, code=self.code)

        return current

    def with_inputs_translated(self, remap, to_catalog):
        """Return a new ExprComposer with catalog inputs translated through *remap*.

        ``source`` and each entry in ``transforms`` is rewritten to the
        corresponding entry in *to_catalog* (following *remap*). ``code``
        is preserved byte-for-byte. ``alias`` is pinned explicitly when
        the original was ``None`` so the rebuilt source tag's alias
        metadata is independent of aliases-list ordering drift across
        catalogs.
        """

        def lookup(old_name):
            new_name = remap.get(old_name, old_name) if remap else old_name
            if new_name not in to_catalog.list():
                raise RuntimeError(
                    f"rebuild: recipe references {old_name!r} which has not been "
                    f"rebuilt in target (translated to {new_name!r}). This indicates "
                    f"a reference to an entry outside the source catalog, or — "
                    f"less commonly — a non-topological op ordering."
                )
            return to_catalog.get_catalog_entry(new_name)

        new_source = lookup(self.source.name)
        pinned_alias = self.alias
        if pinned_alias is None and new_source.aliases:
            pinned_alias = new_source.aliases[0].alias

        return ExprComposer(
            source=new_source,
            transforms=tuple(lookup(t.name) for t in self.transforms),
            code=self.code,
            alias=pinned_alias,
        )

    def rebuild(
        self,
        tag_node: object,
        rebuild_subexpr: Callable,
        remap: dict,
        to_catalog: object,
    ) -> Expr:
        """Rebuild the composed expression against *to_catalog* (``Rebuildable``).

        ``tag_node``/``rebuild_subexpr`` are part of the :class:`Rebuildable`
        contract but unused here: the composition recipe is self-contained, so
        rebuilding is just translating its catalog inputs and re-emitting.
        """
        return self.with_inputs_translated(remap, to_catalog).expr

    @classmethod
    def from_expr(cls, expr: Expr, catalog: object) -> ExprComposer:
        """Recover an ExprComposer from a tagged expression.

        Walks the HashingTag nodes embedded by a prior ``ExprComposer.expr``
        call and reconstructs the original ``source``, ``transforms``,
        ``code``, and ``alias`` fields.

        Parameters
        ----------
        expr : Expr
            An expression previously produced by ``ExprComposer.expr``.
        catalog : Catalog
            The catalog that owns the referenced entries.
        """
        from xorq.common.utils.graph_utils import walk_nodes  # noqa: PLC0415
        from xorq.expr.relations import HashingTag  # noqa: PLC0415

        # walk_nodes returns outermost-first; reverse to get composition order
        # reversed order: SOURCE, transforms..., CODE (if present)
        nodes = tuple(
            reversed(
                tuple(
                    ht
                    for ht in (walk_nodes(HashingTag, expr) or ())
                    if ht.metadata.get("tag") in frozenset(CatalogTag)
                )
            )
        )
        if not nodes or not nodes[0].metadata["tag"] == CatalogTag.SOURCE:
            raise ValueError(
                "No catalog-source tag found; expression was not produced by ExprComposer"
            )

        if nodes[-1].metadata["tag"] == CatalogTag.CODE:
            (*nodes, code_node) = nodes
            code = code_node.metadata["code"]
        else:
            code = None

        (source_node, *transform_nodes) = nodes
        if not all(n.metadata["tag"] == CatalogTag.TRANSFORM for n in transform_nodes):
            raise ValueError(
                "Unexpected non-transform tag found between source and code tags"
            )

        (source_entry, *transform_entries) = (
            catalog.get_catalog_entry(node.metadata["entry_name"]) for node in nodes
        )
        alias = source_node.metadata.get("alias")
        return cls(
            source=source_entry,
            transforms=tuple(transform_entries),
            code=code,
            alias=alias,
        )
