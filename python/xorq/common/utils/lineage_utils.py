from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Iterable, Mapping
from functools import singledispatch
from itertools import count
from typing import Any, Callable, Tuple

from attrs import evolve, field, frozen
from attrs.validators import instance_of

import xorq.expr.relations as rel
import xorq.expr.udf as udf
import xorq.vendor.ibis.expr.operations as ops
from xorq.caching.strategy import SnapshotStrategy
from xorq.catalog.enums import CatalogTag
from xorq.common.exceptions import LocalReadPathWarning
from xorq.common.utils.content_hash import content_hash
from xorq.common.utils.dasher import tokenize
from xorq.common.utils.graph_utils import (
    bfs,
    find_all_sources,
    gen_children_flight_leaf,
    gen_children_of,
    postorder,
    to_node,
    walk_nodes,
)
from xorq.common.utils.name_utils import is_generated_name
from xorq.common.utils.session_utils import is_in_memory_sqlite
from xorq.ibis_yaml.common import TranslationContext, tuplify
from xorq.ibis_yaml.utils import to_profile_name
from xorq.vendor.ibis.backends import BaseBackend
from xorq.vendor.ibis.expr.operations.core import Node


__all__ = [
    "CAPABILITY_REGISTRY",
    "COLUMN_KIND",
    "JoinedLineage",
    "LineageDAG",
    "LineageRow",
    "base_kind",
    "build_column_trees",
    "build_tree",
    "catalog_source_remote_tables",
    "compact_lineage_rows",
    "compact_node_label",
    "extract_lineage_dag",
    "format_compact_lineage",
    "format_mermaid_lineage",
    "expand_upstream_leaves",
    "is_catalog_source_tag",
    "join_upstream_lineage",
    "node_columns",
    "schema_diff",
    "source_leaf_of",
    "upstream_prefix",
]


# ── Boundary taxonomy ──────────────────────────────────────────────────
#
# A "boundary" is a semantically-meaningful hinge in the lineage: an ingestion,
# a cache, an engine crossing, a process crossing (Flight), a tag, or a table
# source. ``compact()`` keeps exactly these and collapses everything between them
# into a ``via`` run. ``_boundary_kind`` below is the single source of truth for
# the set: every ``graph_utils.opaque_ops`` type (the descent boundaries) plus the
# non-opaque display boundaries (tables, joins, tags) registers a kind.


def _backend_label(node: Node) -> str | None:
    source = getattr(node, "source", None)
    if source is None:
        return None
    return getattr(source, "name", type(source).__name__)


@singledispatch
def _boundary_kind(node: Node) -> str | None:
    """Taxonomy string for a boundary node, or ``None`` if not a boundary."""
    return None


@_boundary_kind.register
def _(node: rel.CachedNode) -> str:
    return "cache"


@_boundary_kind.register
def _(node: rel.CacheTag) -> str:
    return "pin"


@_boundary_kind.register
def _(node: rel.RemoteTable) -> str:
    return "engine_crossing"


@_boundary_kind.register
def _(node: rel.FlightUDXF) -> str:
    return "flight_udxf"


@_boundary_kind.register
def _(node: rel.FlightExpr) -> str:
    return "flight_expr"


@_boundary_kind.register
def _(node: udf.ExprScalarUDF) -> str:
    return "udf"


@_boundary_kind.register
def _(node: rel.Read) -> str:
    # Read subclasses DatabaseTable; register it first-class so it wins dispatch.
    return "ingestion"


@_boundary_kind.register
def _(node: ops.DatabaseTable) -> str:
    return "table"


@_boundary_kind.register
def _(node: ops.InMemoryTable) -> str:
    return "table"


@_boundary_kind.register
def _(node: ops.UnboundTable) -> str:
    return "unbound"


@_boundary_kind.register
def _(node: ops.JoinChain) -> str:
    return "join"


@_boundary_kind.register
def _(node: rel.HashingTag) -> str:
    # Taxonomy: a catalog tag qualifies its kind with the tag value
    # (``tag:catalog-source``). ``base_kind`` strips the qualifier for registry
    # lookups and kind queries.
    metadata = getattr(node, "metadata", None) or {}
    tag = metadata.get("tag")
    return f"tag:{tag}" if tag else "tag"


@_boundary_kind.register
def _(node: rel.Tag) -> str:
    # CacheTag subclasses Tag but registers its own "pin" kind above.
    return "tag"


def base_kind(kind: str | None) -> str | None:
    """Taxonomy kind without its qualifier (``tag:catalog-source`` -> ``tag``)."""
    return None if kind is None else kind.split(":", 1)[0]


def _schema_dict(schema: Any) -> dict[str, str] | None:
    if schema is None:
        return None
    return {k: str(v) for k, v in schema.items()}


_SECRET_HINTS = ("password", "passwd", "secret", "token", "credential", "api_key")


def _redact(key: str, value: Any) -> Any:
    """Drop credential-looking read kwargs; strip userinfo from URI values.

    A ``Read``'s kwargs are stored verbatim in the sidecar, which is committed
    next to the build -- a ``postgres://user:pw@host/db`` uri must not travel
    with it.
    """
    if any(hint in key.lower() for hint in _SECRET_HINTS):
        return "***"
    if isinstance(value, str) and "://" in value:
        scheme, _, rest = value.partition("://")
        if "@" in rest:
            return f"{scheme}://***@{rest.rpartition('@')[2]}"
    return value


_READ_PATH_KEYS = (
    "path",
    "hash_path",
    "paths",
    "source",
    "source_list",
    "uri",
    "file",
    "glob",
)


def _read_path_or_uri(kwargs: Mapping[str, Any]) -> Any:
    for key in _READ_PATH_KEYS:
        if (value := kwargs.get(key)) is not None:
            return _redact(key, _to_jsonable(value))
    return None


def _read_format(method_name: str | None) -> str | None:
    """``read_parquet`` -> ``parquet`` (the source kind for non-file readers)."""
    if not method_name:
        return None
    return method_name.removeprefix("deferred_").removeprefix("read_") or None


def _namespace_extras(node: Node) -> dict[str, Any]:
    namespace = getattr(node, "namespace", None)
    return {
        "database": getattr(namespace, "database", None),
        "catalog": getattr(namespace, "catalog", None),
    }


_PREDICATE_SYMBOLS = {
    "Equals": "==",
    "NotEquals": "!=",
    "Less": "<",
    "LessEqual": "<=",
    "Greater": ">",
    "GreaterEqual": ">=",
}


def _predicate_ref(value: Any) -> str:
    """Column name for a field reference, op type name for anything else.

    Deliberately never renders a literal's *value*: the summary is for display
    and the sidecar is committed.
    """
    if isinstance(value, ops.Field):
        return value.name
    return type(value).__name__


def _predicate_summary(node: ops.JoinChain) -> str | None:
    parts = []
    for link in getattr(node, "rest", ()) or ():
        how = getattr(link, "how", "join")
        refs = ", ".join(
            f"{_predicate_ref(getattr(pred, 'left', pred))} "
            f"{_PREDICATE_SYMBOLS.get(type(pred).__name__, type(pred).__name__)} "
            f"{_predicate_ref(getattr(pred, 'right', pred))}"
            if hasattr(pred, "left")
            else type(pred).__name__
            for pred in getattr(link, "predicates", ()) or ()
        )
        parts.append(f"{how}: {refs}" if refs else str(how))
    return "; ".join(parts) or None


def _udf_signature(node: Node) -> str | None:
    dtypes = tuple(
        str(getattr(getattr(node, name, None), "dtype", "?"))
        for name in getattr(node, "__argnames__", ())
    )
    out = getattr(node, "dtype", None)
    if not dtypes or out is None:
        return None
    return f"inputs: [{', '.join(dtypes)}] -> output: {out}"


def schema_diff(
    before: Mapping[str, str] | None, after: Mapping[str, str] | None
) -> dict[str, Any] | None:
    """Column-level delta between two ``{col: type}`` schemas.

    Computed at extraction time and stored in the sidecar (rather than
    recomputed per TUI open) so external readers get the transition for free.
    A rename is only inferred when exactly one column was dropped and one added
    *and* they share a dtype that is unique to the pair -- anything more
    ambiguous stays reported as an add plus a drop.
    """
    if not before or not after:
        return None
    added = {k: v for k, v in after.items() if k not in before}
    removed = {k: before[k] for k in before if k not in after}
    retyped = {
        k: [before[k], after[k]] for k in before if k in after and before[k] != after[k]
    }
    renamed: dict[str, str] = {}
    if len(added) == 1 and len(removed) == 1:
        ((new_col, new_type),) = added.items()
        ((old_col, old_type),) = removed.items()
        if new_type == old_type:
            renamed = {old_col: new_col}
            added, removed = {}, {}
    if not (added or removed or retyped or renamed):
        return None
    return {
        "added": added,
        "removed": sorted(removed),
        "retyped": retyped,
        "renamed": renamed,
    }


def _server_factory_label(make_server: Any) -> str | None:
    """Name of the factory that builds the Flight server.

    The callable itself is never serialized and never *called* (that would start
    a server); only its name travels. No attempt is made to infer a flavour
    (``mtls``/``plain``) from that name: the defaults are a bare ``FlightServer``
    class for ``FlightExpr`` and a ``make_mtls_server`` closure for
    ``FlightUDXF``, so name-sniffing yields a class name as often as a flavour.
    """
    if make_server is None:
        return None
    return getattr(make_server, "__name__", None) or type(make_server).__name__


def _flight_command(node: rel.FlightExpr) -> str | None:
    """The command string the FlightExpr client sends on the wire.

    ``FlightExpr.to_rbr`` registers an ``UnboundExprExchanger`` over
    ``unbound_expr`` and exchanges on *its* ``command``, so the exchanger is the
    only authority for the value -- recomputing the format string here would rot
    silently. Constructing one is pure (walk + rename + tokenize, no server, no
    connection); a failure degrades to no field rather than breaking extraction.
    """
    unbound_expr = getattr(node, "unbound_expr", None)
    if unbound_expr is None:
        return None
    from xorq.flight.exchanger import UnboundExprExchanger  # noqa: PLC0415

    try:
        return UnboundExprExchanger(unbound_expr).command
    except Exception:
        return None


@singledispatch
def _boundary_extras(node: Node) -> dict[str, Any]:
    """Per-kind inline facts stored on a boundary node (intrinsic 1:1 facts)."""
    return {}


def _cache_extras(cache: Any) -> dict[str, Any]:
    """Where a cache writes and how it keys, without touching the filesystem.

    ``cache_path`` is the storage's *relative* path only. The resolved directory
    is ``base_path / relative_path`` with ``base_path`` defaulting to the user's
    cache dir -- an absolute, per-machine path that must not travel in a sidecar
    committed next to the build. The per-entry parquet path is deliberately not
    derived either: it needs ``cache.calc_key(expr)``, which stats the source
    data under ``ModificationTimeStrategy``. Storages with no path
    (``SourceStorage``) get none; their location is the ``backend``.
    """
    if cache is None:
        return {}
    storage = getattr(cache, "storage", None)
    strategy = getattr(cache, "strategy", None)
    relative_path = getattr(storage, "relative_path", None)
    return {
        "cache_kind": type(cache).__name__,
        "cache_path": None if relative_path is None else str(relative_path),
        "cache_key_prefix": getattr(strategy, "key_prefix", None),
    }


@_boundary_extras.register
def _(node: rel.CachedNode) -> dict[str, Any]:
    return {"backend": _backend_label(node), **_cache_extras(node.cache)}


@_boundary_extras.register
def _(node: rel.CacheTag) -> dict[str, Any]:
    # A pin's identity is its cache key: the frozen read's table name.
    return {
        "backend": _backend_label(node),
        "cache_key": getattr(node.parent, "name", None),
        **_cache_extras(getattr(node, "cache", None)),
    }


def _source_backend(remote_expr: Any) -> str | None:
    """Backend the data came from, for the visual ``duckdb → xorq`` hop.

    ``remote_expr``'s *root* op usually has no ``source`` of its own (it is a
    ``Project``/``Filter``), so the origin has to be resolved by walking to the
    leaves. A multi-source input has no single origin to name: report none rather
    than picking one arbitrarily.
    """
    if remote_expr is None:
        return None
    sources = find_all_sources(remote_expr, execution_only=True)
    if len(sources) != 1:
        return None
    (source,) = sources
    return getattr(source, "name", type(source).__name__)


@_boundary_extras.register
def _(node: rel.RemoteTable) -> dict[str, Any]:
    # The crossing has two ends: ``source`` is where the data lands,
    # ``remote_expr``'s backend is where it came from.
    return {
        "backend": _backend_label(node),
        "remote_name": getattr(node, "name", None),
        "source_backend": _source_backend(getattr(node, "remote_expr", None)),
    }


@_boundary_extras.register
def _(node: rel.Read) -> dict[str, Any]:
    kwargs = dict(getattr(node, "read_kwargs", None) or ())
    if (read_path := kwargs.get("read_path")) is not None:
        # a table bundled into a build: its hash_path is absolute under the
        # build's temporary dir; record the build-relative path, as expr.yaml
        # does, so the sidecar is the same on every build
        kwargs["hash_path"] = read_path
    method_name = getattr(node, "method_name", None)
    extras: dict[str, Any] = {
        "backend": _backend_label(node),
        # a build stores each in-memory table as a Read under the table's name
        "table_name": getattr(node, "name", None),
        "read_kind": method_name,
        "format": _read_format(method_name),
        "path_or_uri": _read_path_or_uri(kwargs),
    }
    if kwargs:
        extras["read_kwargs"] = {
            str(k): _redact(str(k), v) for k, v in _to_jsonable(kwargs).items()
        }
    return extras


@_boundary_extras.register
def _(node: ops.DatabaseTable) -> dict[str, Any]:
    return {
        "backend": _backend_label(node),
        "table_name": getattr(node, "name", None),
        **_namespace_extras(node),
    }


@_boundary_extras.register
def _(node: ops.UnboundTable) -> dict[str, Any]:
    return {"table_name": getattr(node, "name", None), **_namespace_extras(node)}


def _join_backend(node: ops.JoinChain) -> str | None:
    """Backend a join executes on: its leftmost input's.

    A ``JoinChain`` has no ``source`` of its own, and walking to the leaves is
    the wrong answer -- a join over an ``into_backend`` reaches the *remote*
    source too, so it would look multi-backend when it is not. The left input
    (``first``, a ``JoinReference`` over the relation) is where it runs.
    """
    first = getattr(node, "first", None)
    return _backend_label(getattr(first, "parent", None) or first)


@_boundary_extras.register
def _(node: ops.JoinChain) -> dict[str, Any]:
    return {
        "n_inputs": 1 + len(getattr(node, "rest", ()) or ()),
        "predicates_summary": _predicate_summary(node),
        "backend": _join_backend(node),
    }


@_boundary_extras.register
def _(node: udf.ExprScalarUDF) -> dict[str, Any]:
    return {
        "udf_name": getattr(node, "__func_name__", None) or type(node).__name__,
        "udf_signature": _udf_signature(node),
    }


@_boundary_extras.register
def _(node: rel.FlightUDXF) -> dict[str, Any]:
    udxf = getattr(node, "udxf", None)
    input_expr = getattr(node, "input_expr", None)
    schema_in = input_expr.schema() if input_expr is not None else None
    schema_in_observed = _schema_dict(schema_in)
    schema_out = _schema_dict(getattr(node, "schema", None))
    return {
        "process_boundary": True,
        "backend": _backend_label(node),
        "udxf_class": getattr(udxf, "__name__", type(udxf).__name__ if udxf else None),
        "udxf_command": getattr(udxf, "command", None),
        "server_factory": _server_factory_label(getattr(node, "make_server", None)),
        "schema_in_required": _schema_dict(getattr(udxf, "schema_in_required", None)),
        "schema_in_observed": schema_in_observed,
        "schema_out": schema_out,
        # The UDXF is the one boundary where the schema actually changes; store
        # the delta so readers (TUI, audit tools) do not recompute it.
        "schema_diff": schema_diff(schema_in_observed, schema_out),
        "do_instrument_reader": getattr(node, "do_instrument_reader", None),
    }


@_boundary_extras.register
def _(node: rel.FlightExpr) -> dict[str, Any]:
    input_expr = getattr(node, "input_expr", None)
    schema_in = input_expr.schema() if input_expr is not None else None
    make_server = getattr(node, "make_server", None)
    return {
        "process_boundary": True,
        "backend": _backend_label(node),
        "server_factory": _server_factory_label(make_server),
        "flight_command": _flight_command(node),
        "input_schema": _schema_dict(schema_in),
        "output_schema": _schema_dict(getattr(node, "schema", None)),
        "do_instrument_reader": getattr(node, "do_instrument_reader", None),
    }


# ── Capability registry (code, keyed by boundary_kind) ─────────────────
#
# ``capabilities(node) = CAPABILITY_REGISTRY[kind]`` is what a kind *can*
# expose; ``available(node)`` scans ``overlays`` for what is actually present.
# Nothing here is stored per node.
CAPABILITY_REGISTRY: dict[str, tuple[str, ...]] = {
    "ingestion": ("schema",),
    "cache": ("schema", "cache_path"),
    "pin": ("schema", "tag_metadata", "cache_key"),
    "engine_crossing": ("schema",),
    "table": ("schema",),
    "unbound": ("schema",),
    "join": ("schema",),
    "udf": ("schema",),
    "tag": ("tag_metadata",),
    "flight_udxf": (
        "schema_in_required",
        "schema_in_observed",
        "schema_out",
        "schema_diff",
        "nested",
    ),
    "flight_expr": ("input_schema", "output_schema", "flight_command", "nested"),
}

_FLIGHT_TYPES = (rel.FlightExpr, rel.FlightUDXF)


@frozen
class LineageRow:
    """One rendered line, in pieces: tree glyphs, label, boundary kind, ``via``.

    A renderer (``catalog/tui.py``) styles the pieces separately; ``text`` is the
    plain-text line, so ``str(TextTree)`` and a styled render never drift.
    """

    prefix: str = field(validator=instance_of(str))
    label: str = field(validator=instance_of(str))
    kind: str | None = field(default=None)
    via: Tuple[str, ...] = field(factory=tuple, validator=instance_of(tuple))
    # The graph node this line renders, so a caller that lets the user point at a
    # line (``catalog/tui.py``) can address the node behind it. Column trees have
    # no lineage node, so they leave it None.
    node_id: str | None = field(default=None)

    @property
    def via_suffix(self) -> str:
        return _via_suffix(list(self.via))

    @property
    def text(self) -> str:
        return self.prefix + self.label + self.via_suffix


@frozen
class TextTree:
    """Plain-text tree for displaying lineage."""

    label: str = field(validator=instance_of(str))
    children: Tuple["TextTree", ...] = field(
        factory=tuple, validator=instance_of(tuple)
    )
    # Only the compact lineage tree sets these; column trees leave them empty.
    kind: str | None = field(default=None)
    via: Tuple[str, ...] = field(factory=tuple, validator=instance_of(tuple))
    node_id: str | None = field(default=None)

    def rows(
        self, prefix: str = "", is_last: bool = True, is_root: bool = True
    ) -> tuple[LineageRow, ...]:
        if is_root:
            line_prefix = ""
            child_prefix = ""
        else:
            line_prefix = prefix + ("└── " if is_last else "├── ")
            child_prefix = prefix + ("    " if is_last else "│   ")
        row = LineageRow(
            prefix=line_prefix,
            label=self.label,
            kind=self.kind,
            via=self.via,
            node_id=self.node_id,
        )
        return (row,) + tuple(
            descendant
            for i, child in enumerate(self.children)
            for descendant in child.rows(
                child_prefix, i == len(self.children) - 1, False
            )
        )

    def _lines(
        self, prefix: str = "", is_last: bool = True, is_root: bool = True
    ) -> tuple[str, ...]:
        return tuple(row.text for row in self.rows(prefix, is_last, is_root))

    def __str__(self) -> str:
        return "\n".join(self._lines())


@frozen
class GenericNode:
    op: Node = field(validator=instance_of(Node))
    children: Tuple["GenericNode", ...] = field(
        factory=tuple, validator=instance_of(tuple)
    )

    def map_children(
        self, fn: Callable[["GenericNode"], "GenericNode"]
    ) -> "GenericNode":
        return evolve(self, children=tuple(fn(c) for c in self.children))

    def clone(self, **changes: Any) -> "GenericNode":
        return evolve(self, **changes)


def _build_column_tree(
    node: Node, _results: dict[Node, GenericNode] | None = None
) -> GenericNode:
    if _results is None:
        _results = {}
    if node in _results:
        return _results[node]

    graph, _ = bfs(node).toposort()

    for n in graph:
        if n in _results:
            continue
        match n:
            case ops.Field(rel=ops.Project(values=values)) as field_node:
                # include the field and follow it into its mapped expression
                child = _results[to_node(values[field_node.name])]
                _results[n] = GenericNode(op=field_node, children=(child,))

            case ops.Field() as field_node:
                children = tuple(_results[c] for c in gen_children_of(field_node))
                _results[n] = GenericNode(op=field_node, children=children)

            case ops.Project() as proj:
                # Project is transparent: resolve to its parent's GenericNode
                _results[n] = _results[to_node(proj.parent)]

            case _:
                children = tuple(_results[c] for c in gen_children_of(n))
                _results[n] = GenericNode(op=n, children=children)

    return _results[node]


def build_column_trees(expr: Any) -> dict[str, GenericNode]:
    """Builds a lineage tree for each column in the expression."""
    op = to_node(expr)
    cols = getattr(op, "values", None) or getattr(op, "fields", {})
    shared: dict[Node, GenericNode] = {}
    return {k: _build_column_tree(to_node(v), shared) for k, v in cols.items()}


@singledispatch
def format_node(node: Node) -> str:
    return node.__class__.__name__


@format_node.register
def _(node: ops.Field) -> str:
    return f"Field:{node.name}"


@format_node.register
def _(node: rel.RemoteTable) -> str:
    return f"RemoteTable:{node.name}"


@format_node.register
def _(node: rel.CachedNode) -> str:
    store = getattr(node.cache, "kind", "cache")
    return f"Cache[{store}] {getattr(node, 'name', '')}"


@format_node.register
def _(node: rel.FlightExpr) -> str:
    # Do NOT stringify input_expr (it is extracted as a nested sub-DAG); the old
    # ``FlightExpr ({node.input_expr})`` label duplicated the whole sub-tree.
    return f"FlightExpr:{getattr(node, 'name', '')}"


@format_node.register
def _(node: rel.FlightUDXF) -> str:
    cls = getattr(getattr(node, "udxf", None), "__name__", "udxf")
    return f"FlightUDXF[{cls}]"


@format_node.register
def _(node: udf.ExprScalarUDF) -> str:
    return "ExprScalarUDF"


@format_node.register
def _(node: ops.WindowFunction) -> str:
    parts = []
    if node.order_by:
        parts.append(f"order_by: {node.order_by}")
    if node.group_by:
        parts.append(f"group_by: {node.group_by}")
    if node.start:
        parts.append(f"start: {node.start}")
    if node.end:
        parts.append(f"end: {node.end}")

    if parts:
        details = "\n ".join(parts)
        return f"WindowFunction:\n {details}"
    return "WindowFunction"


@format_node.register
def _(node: ops.Literal) -> str:
    return f"Literal: {node.value}"


# 4: an entry's lineage stops at its catalog sources: the
# RemoteTable under each catalog-source tag is written with no children.
# 5: a build's lineage is the graph its expr.yaml stores: each bundled table
# is a ``Read`` (boundary kind ``ingestion``) with a build-relative path, and
# every relation's ``node_hash`` is expr.yaml's. Readers treat 5 as 4: the
# graph is still cut at catalog sources (every ``version < 4`` check holds).
LINEAGE_VERSION = 5
ROOT_SCOPE = "root"


def _norm_edge(edge: Any) -> dict:
    """Normalise a stored edge to ``{from, to, scope}``.

    Tolerates legacy 2-tuples/lists (``[from, to]``) by defaulting the scope to
    ``"root"``; a 3-tuple carries an explicit scope; a dict is taken as-is.
    """
    if isinstance(edge, Mapping):
        return {
            "from": edge["from"],
            "to": edge["to"],
            "scope": edge.get("scope", ROOT_SCOPE),
        }
    frm, to, *rest = edge
    return {"from": frm, "to": to, "scope": rest[0] if rest else ROOT_SCOPE}


@frozen
class LineageDAG:
    """Typed container for a serialisable, self-contained lineage DAG.

    Storage model (a): ONE shared node table (outer + all nested Flight lineage),
    deduped by ``node_hash``; edges are scope-tagged ``{from, to, scope}``
    (``"root"`` for the outer graph, the owning Flight label for nested edges).
    ``compact()`` and ``scope()`` are computed *views* over this table, not
    stored sub-documents.
    """

    nodes: tuple[dict, ...] = field(validator=instance_of(tuple))
    edges: tuple[dict, ...] = field(validator=instance_of(tuple))
    root: str = field(validator=instance_of(str))
    overlays: dict = field(factory=dict, validator=instance_of(dict))
    version: int = field(default=LINEAGE_VERSION, validator=instance_of(int))

    @property
    def by_id(self) -> dict[str, dict]:
        return {n["id"]: n for n in self.nodes}

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "root": self.root,
            "nodes": list(self.nodes),
            "edges": [dict(_norm_edge(e)) for e in self.edges],
            "overlays": dict(self.overlays),
        }

    @classmethod
    def from_dict(cls, raw: dict) -> LineageDAG:
        # Tolerate-and-degrade: legacy sidecars (integer ids, 2-tuple edges, no
        # version/overlays) load without migration -- they render, just without
        # the enriched dimensions.
        if "root" not in raw:
            raise KeyError("lineage dict missing required key 'root'")
        return cls(
            nodes=tuple(raw.get("nodes", ())),
            edges=tuple(_norm_edge(e) for e in raw.get("edges", ())),
            root=raw["root"],
            overlays=dict(raw.get("overlays", {})),
            version=int(raw.get("version", 1)),
        )

    # ── query API ──────────────────────────────────────────────────────

    def resolve(self, handle: Any) -> tuple[dict, ...]:
        """Resolve a handle to node dict(s).

        Accepts a ``node_hash``, an ``@label`` id, a tag string, a
        ``boundary_kind``, or a predicate callable over node dicts.
        """
        by_id = self.by_id
        if callable(handle):
            return tuple(n for n in self.nodes if handle(n))
        if isinstance(handle, str) and handle in by_id:
            return (by_id[handle],)
        matches = tuple(
            n
            for n in self.nodes
            # a sidecar written before LINEAGE_VERSION 3 calls it snapshot_hash
            if n.get("node_hash", n.get("snapshot_hash")) == handle
            or handle in (n.get("boundary_kind"), base_kind(n.get("boundary_kind")))
        )
        if matches:
            return matches
        return tuple(
            n
            for n in self.nodes
            if isinstance(n.get("tag_metadata"), Mapping)
            and n["tag_metadata"].get("tag") == handle
        )

    def boundaries(self, kind: str | None = None) -> tuple[dict, ...]:
        """Boundary nodes, optionally of one *kind*.

        A qualified kind matches on either form: ``kind="tag"`` selects
        ``tag:catalog-source`` too, ``kind="tag:catalog-source"`` only that one.
        """
        return tuple(
            n
            for n in self.nodes
            if n.get("is_boundary")
            and (
                kind is None
                or kind in (n.get("boundary_kind"), base_kind(n.get("boundary_kind")))
            )
        )

    def capabilities(self, node: dict) -> tuple[str, ...]:
        """What dimensions this node's kind *can* expose (code registry)."""
        return CAPABILITY_REGISTRY.get(base_kind(node.get("boundary_kind")), ())

    def available(self, node: dict) -> tuple[str, ...]:
        """What overlay dimensions actually reference this node (present)."""
        nid = node["id"]
        return tuple(
            dim
            for dim, payload in self.overlays.items()
            if _overlay_touches(payload, nid)
        )

    def expand(self, selector: Any, *dims: str) -> dict:
        """Filter stored overlays for the resolved node(s) along ``dims``.

        Static: expand is a filter over what is already serialised, never a
        recompute.  Returns ``{dim: payload}``.
        """
        targets = {n["id"] for n in self.resolve(selector)}
        wanted = dims or tuple(self.overlays)
        out: dict[str, Any] = {}
        for dim in wanted:
            payload = self.overlays.get(dim)
            if payload is not None:
                out[dim] = _overlay_filter(payload, targets)
        return out

    def _scope_root(self, scope: str) -> str | None:
        """Root id of *scope*: the DAG root, or the Flight node's ``nested_root``."""
        if scope == ROOT_SCOPE:
            return self.root
        return self.by_id.get(scope, {}).get("nested_root")

    def scope(self, flight_label: str) -> dict:
        """Nested subgraph view for a Flight boundary: nodes/edges in its scope."""
        edges = tuple(
            e for e in map(_norm_edge, self.edges) if e["scope"] == flight_label
        )
        root = self._scope_root(flight_label)
        # Seed with the scope root: a nested lineage that is a *single* node (the
        # Flight input is a bare table) has no edges at all, and deriving the id
        # set from edges alone would drop the very node ``root`` points at.
        ids = {e["from"] for e in edges} | {e["to"] for e in edges} | {root} - {None}
        by_id = self.by_id
        return {
            "nodes": tuple(by_id[i] for i in ids if i in by_id),
            "edges": edges,
            "root": root,
            "scope": flight_label,
        }

    def compact(self, scope: str = ROOT_SCOPE) -> dict:
        """Boundary-only view: collapse non-boundary runs into ``via`` on the
        surviving boundary→boundary edges.

        A small generic adjacency BFS over the id-graph (stored labels + edges),
        NOT the op-graph -- at render time there are no ops.
        """
        by_id = self.by_id
        adj: dict[str, list[str]] = defaultdict(list)
        in_scope: set[str] = set()
        for e in self.edges:
            e = _norm_edge(e)
            if e["scope"] == scope:
                adj[e["from"]].append(e["to"])
                in_scope |= {e["from"], e["to"]}

        # A legacy/partial sidecar can name a scope with no recorded root; the
        # view then holds only what its edges reach.
        scope_root = self._scope_root(scope)
        kept = {i for i in in_scope if by_id.get(i, {}).get("is_boundary")}
        if scope_root is not None:
            kept.add(scope_root)

        # (from, to) -> collapsed run. Two boundaries can be joined by several
        # non-boundary paths (a Sort reaching its parent both directly and through
        # its SortKey, say); keep the most direct one so the view stays one line
        # per boundary pair.
        runs: dict[tuple[str, str], tuple[str, ...]] = {}
        for boundary in kept:
            stack = [(child, ()) for child in adj.get(boundary, ())]
            seen: set[str] = set()
            while stack:
                cur, via = stack.pop()
                if cur in kept:
                    key = (boundary, cur)
                    if key not in runs or len(via) < len(runs[key]):
                        runs[key] = via
                    continue
                if cur in seen:
                    continue
                seen.add(cur)
                via_next = via + (by_id[cur].get("type", "?"),)
                for child in adj.get(cur, ()):
                    stack.append((child, via_next))

        return {
            "nodes": tuple(by_id[i] for i in sorted(kept) if i in by_id),
            "edges": tuple(
                {"from": frm, "to": to, "via": list(via), "scope": scope}
                for (frm, to), via in sorted(runs.items())
            ),
            "root": scope_root,
            "scope": scope,
        }


def _overlay_touches(payload: Any, node_id: str) -> bool:
    if isinstance(payload, Mapping):
        return node_id in payload or any(
            _overlay_touches(v, node_id) for v in payload.values()
        )
    if isinstance(payload, (list, tuple)):
        return node_id in payload or any(_overlay_touches(v, node_id) for v in payload)
    return payload == node_id


def _overlay_filter(payload: Any, targets: set[str]) -> Any:
    """Restrict an overlay payload to entries touching ``targets``.

    Overlays are a deferred scaffold (columns/engines/cost slot in here); this
    keeps mapping payloads whose keys are target node ids and leaves other shapes
    untouched.
    """
    if not targets:
        return payload
    if isinstance(payload, Mapping):
        return {k: v for k, v in payload.items() if k in targets}
    return payload


def _to_jsonable(v: Any) -> Any:
    """Convert frozen tag metadata to JSON-friendly primitives.

    Tag metadata may carry FrozenDict / FrozenOrderedDict / nested tuples
    (e.g. BSL's serialized dimensions and measures). Stringifying them with
    repr() loses structure for downstream consumers like `xorq catalog show
    --json | jq`; recursing through Mapping/Sequence preserves it.
    """
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, Mapping):
        return {str(k): _to_jsonable(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_to_jsonable(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return [_to_jsonable(x) for x in sorted(v, key=str)]
    return str(v)


def _op_slug(node: Node) -> str:
    name = type(node).__name__
    return "".join(("_" + c.lower()) if c.isupper() else c for c in name).lstrip("_")


def _arg_token(value: Any, node_hash: Callable[[Node], str]) -> Any:
    """Hashable, address-free rendering of one op argument."""
    if isinstance(value, Node):
        return node_hash(value)
    if isinstance(value, Mapping):
        return tuple((str(k), _arg_token(v, node_hash)) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_arg_token(v, node_hash) for v in value)
    if isinstance(value, BaseBackend):
        # the profile as a node_hash hashes it, without the process-local idx,
        # unless only the idx tells two sessions' data apart
        profile = value._profile  # xorq-style: disable=protected-access
        return tuplify(
            to_profile_name(value), snapshot=not is_in_memory_sqlite(profile)
        )
    return str(value)


def _arg_nodes(value: Any) -> tuple[Node, ...]:
    """The nodes :func:`_arg_token` hashes inside one op argument, in order."""
    match value:
        case Node():
            return (value,)
        case Mapping():
            return tuple(n for v in value.values() for n in _arg_nodes(v))
        case tuple() | list():
            return tuple(n for v in value for n in _arg_nodes(v))
        case _:
            return ()


def _structural_token(node: Node, node_hash: Callable[[Node], str]) -> str:
    """Deterministic identity from an op's type and arguments.

    ``repr()`` of an ibis op is address-based, so identity is rebuilt from
    ``__argnames__``; child nodes contribute their own (memoized) hash, keeping
    this linear in graph size.
    """
    return tokenize(
        (type(node).__name__,)
        + tuple(
            (name, _arg_token(getattr(node, name, None), node_hash))
            for name in getattr(node, "__argnames__", ())
        )
    )


def make_node_hasher(
    context: TranslationContext | None = None, warmed: set[Node] | None = None
) -> Callable[[Node], str]:
    """Return a memoized ``node -> hash`` function for one extraction pass.

    Relations hash with :func:`content_hash`, the identity ``ibis_yaml`` stores
    as ``node_hash``. A relation yaml cannot serialize, and every value op
    (``Field``, ``Literal``, ``SortKey``, ``JoinLink``, ...), gets a structural
    token instead: value ops never appear as expr.yaml nodes, so translating
    them would buy no cross-reference. Both forms hash what ``tuplify`` keeps, so
    dedup is stable across runs except for a process-local value no handler
    marks, such as a backend table's generated name or an unnamed
    ``ibis.param``'s counter.
    """

    memo: dict[Node, str] = {}
    # one translation context and one warmed set: the graph is translated
    # once, children first. A caller that already translated the graph, as
    # the build does for expr.yaml, passes its context so nothing is
    # translated twice.
    context = TranslationContext() if context is None else context
    warmed = set() if warmed is None else warmed

    def children(node: Node) -> tuple[Node, ...]:
        # A relation content_hash covers stops the walk; any other node needs
        # its argument nodes hashed first.
        if node in memo:
            return ()
        if isinstance(node, ops.Relation):
            try:
                memo[node] = content_hash(node, context, warmed)
                return ()
            except Exception:  # noqa: BLE001 - lineage must never break a build
                pass
        return tuple(
            n
            for name in getattr(node, "__argnames__", ())
            for n in _arg_nodes(getattr(node, name, None))
        )

    def node_hash(node: Node) -> str:
        # Children first, so each structural token finds its argument hashes
        # in the memo and the graph's depth never reaches the Python stack.
        for n in postorder(node, children=children):
            if n not in memo:
                memo[n] = _structural_token(n, memo.__getitem__)
        return memo[node]

    return node_hash


def _original_location(original: Node | None) -> Any:
    """Where a bundled read's file came from: the read the build replaced.

    A build bundles a local file it reads (``relocate_reads``) under
    ``reads/``; its lineage node then shows that bundled path, and this the
    path or URI the expression read. A bundled memtable or backend table
    has no file to name.
    """
    match original:
        case rel.Read():
            return _read_path_or_uri(dict(original.read_kwargs or ()))
        case _:
            return None


def _node_dict(
    node: Node, label: str, node_hash: str, original: Node | None = None
) -> dict:
    d: dict[str, Any] = {
        "id": label,
        "node_hash": node_hash,
        "type": type(node).__name__,
        "label": format_node(node),
    }
    kind = _boundary_kind(node)
    if kind is not None:
        d["is_boundary"] = True
        d["boundary_kind"] = kind
        for k, v in _boundary_extras(node).items():
            if v is not None:
                d[k] = v
        if (location := _original_location(original)) is not None:
            d["original_location"] = location
    else:
        d["is_boundary"] = False
    schema = _schema_dict(getattr(node, "schema", None))
    if schema is not None:
        d["schema"] = schema
    if isinstance(node, rel.Tag):
        d["tag_metadata"] = _to_jsonable(node.metadata)
    return d


def is_catalog_source_tag(node: Node) -> bool:
    """A ``catalog-source`` tag over a RemoteTable: one upstream catalog entry
    as ``catalog.load`` wraps it. Every reader that stops at a source uses this."""
    return (
        isinstance(node, rel.HashingTag)
        and node.metadata.get("tag") == CatalogTag.SOURCE
        and isinstance(node.parent, rel.RemoteTable)
    )


def catalog_source_remote_tables(expr: Any) -> frozenset[rel.RemoteTable]:
    """The RemoteTables directly under this expression's catalog-source tags.

    Each one wraps a whole upstream catalog entry (``catalog.load``). An
    entry's written metadata stops there: the upstream's lineage and SQL are
    the upstream's own sidecar's. Sources inside a bound transform count, since
    a transform is this entry's own work; the walk never descends below a
    source, so sources of sources are not included.
    """

    def children(node: Node) -> tuple[Node, ...]:
        return () if is_catalog_source_tag(node) else tuple(gen_children_of(node))

    return frozenset(
        tag.parent
        for tag in walk_nodes(rel.HashingTag, expr, gen_children=children)
        if is_catalog_source_tag(tag)
    )


# ── Joining an entry's lineage to its upstreams' ──────────────────────
#
# From LINEAGE_VERSION 4 an entry's lineage stops at its catalog sources: the
# RemoteTable under each catalog-source tag is a leaf, and the upstream's graph
# is in the upstream's own sidecar. A reader that wants the whole graph joins
# the two back together here; `xorq catalog lineage --upstreams` and the TUI's
# Lineage panel both call this.


@frozen
class JoinedLineage:
    """A lineage DAG with its upstreams spliced in, and what was left out.

    ``notes`` says, one line per upstream left unexpanded, why: its source tag
    names no entry, it is not in the catalog, its sidecar could not be read,
    it has no lineage, or the depth bound was reached. A version 3 upstream is
    not noted: it is spliced in as written, its own upstreams already inline.
    A version 3 root has nothing to join, and its one note says so.
    """

    dag: LineageDAG
    notes: tuple[str, ...] = ()


def _source_leaves(dag: LineageDAG) -> tuple[tuple[dict, str, str], ...]:
    """(catalog-source tag node, RemoteTable id under it, edge scope) per source."""
    by_id = dag.by_id

    def is_source_tag(node: dict) -> bool:
        meta = node.get("tag_metadata")
        return isinstance(meta, Mapping) and meta.get("tag") == CatalogTag.SOURCE

    return tuple(
        (by_id[e["from"]], e["to"], e["scope"])
        for e in map(_norm_edge, dag.edges)
        if is_source_tag(by_id.get(e["from"], {}))
        and by_id.get(e["to"], {}).get("type") == "RemoteTable"
    )


def _prefixed(dag: LineageDAG, prefix: str, scope: str) -> tuple[tuple, tuple]:
    """*dag*'s nodes and edges with every id prefixed, its root scope as *scope*.

    Ids are per-document handles (``@join_chain_2``), so two entries' ids
    collide; the upstream's ``entry_name`` keeps them apart. A node keeps its
    ``node_hash``, so a hash still finds the node wherever it was spliced.
    """

    def rename(node_id: str) -> str:
        return f"{prefix}{node_id}"

    nodes = tuple(
        {
            **node,
            "id": rename(node["id"]),
            **(
                {"nested_root": rename(node["nested_root"])}
                if node.get("nested_root") is not None
                else {}
            ),
        }
        for node in dag.nodes
    )
    edges = tuple(
        {
            "from": rename(e["from"]),
            "to": rename(e["to"]),
            "scope": scope if e["scope"] == ROOT_SCOPE else rename(e["scope"]),
        }
        for e in map(_norm_edge, dag.edges)
    )
    return nodes, edges


def _source_name(tag: dict) -> str:
    meta = tag["tag_metadata"]
    entry_name = meta.get("entry_name")
    return f"{meta['alias']} ({entry_name})" if meta.get("alias") else f"{entry_name}"


def _read_upstream(
    lineage_of: Callable[[str], LineageDAG | None], entry_name: str
) -> LineageDAG | None | Exception:
    try:
        return lineage_of(entry_name)
    except (OSError, ValueError, KeyError, TypeError) as error:
        # What an unreadable sidecar raises: bad YAML (ValueError), a lineage
        # without its keys (KeyError), a document of the wrong shape
        # (TypeError). One upstream's broken sidecar is a note, not the end of
        # the join; anything else is a bug and propagates.
        return error


def _splice_upstream(
    tag: dict,
    leaf: str,
    scope: str,
    lineage_of: Callable[[str], LineageDAG | None],
    inner: Callable[[LineageDAG], JoinedLineage],
) -> tuple[tuple, tuple, tuple]:
    """(nodes, edges, notes) that hang one source's upstream under its leaf.

    *inner* is what is done to a version 4 upstream's own lineage before it is
    spliced: join its upstreams in turn, or leave it as it is. A version 3
    upstream already holds its own upstreams, so it is spliced as written.
    """
    entry_name = tag["tag_metadata"].get("entry_name")

    def hang(joined: JoinedLineage) -> tuple[tuple, tuple, tuple]:
        # A leaf already inside a spliced upstream carries that upstream's
        # prefix; keep it, so an id names the whole path of entries.
        prefix = f"{leaf.rpartition('@')[0]}{entry_name}:"
        nodes, edges = _prefixed(joined.dag, prefix, scope)
        link = {"from": leaf, "to": f"{prefix}{joined.dag.root}", "scope": scope}
        return nodes, (link, *edges), joined.notes

    def note(text: str) -> tuple[tuple, tuple, tuple]:
        return (), (), (f"{_source_name(tag)}: {text}",)

    if entry_name is None:
        return (), (), (f"{leaf}: its source tag names no entry, not expanded",)
    match _read_upstream(lineage_of, entry_name):
        case None:
            return note("not in this catalog, not expanded")
        case Exception() as error:
            return note(
                f"its sidecar could not be read ({type(error).__name__}), not expanded"
            )
        case LineageDAG(nodes=()):
            return note("has no lineage, not expanded")
        case LineageDAG(version=version) as upstream if version < 4:
            return hang(JoinedLineage(dag=upstream))
        case LineageDAG() as upstream:
            return hang(inner(upstream))
        case _:
            raise TypeError(f"lineage_of({entry_name!r}) returned a non-DAG")


def _merged(dag: LineageDAG, splices: tuple[tuple, ...], notes=()) -> JoinedLineage:
    """*dag* with every splice added, each node, edge and note kept once.

    The same upstream loaded twice is spliced twice under the same prefix.
    """
    nodes = {
        node["id"]: node
        for node in (*dag.nodes, *(n for ns, _, _ in splices for n in ns))
    }
    edges = dict.fromkeys(
        (e["from"], e["to"], e["scope"])
        for e in (
            *map(_norm_edge, dag.edges),
            *(e for _, es, _ in splices for e in es),
        )
    )
    return JoinedLineage(
        dag=evolve(
            dag,
            nodes=tuple(nodes.values()),
            edges=tuple({"from": f, "to": t, "scope": sc} for f, t, sc in edges),
        ),
        notes=tuple(
            dict.fromkeys((*notes, *(note for _, _, ns in splices for note in ns)))
        ),
    )


def join_upstream_lineage(
    dag: LineageDAG,
    lineage_of: Callable[[str], LineageDAG | None],
    depth: int,
) -> JoinedLineage:
    """Splice each catalog source's own lineage under its RemoteTable leaf.

    *lineage_of* maps an ``entry_name`` to that entry's stored lineage, or
    ``None`` when the catalog does not hold it; it may raise OSError,
    ValueError, KeyError or TypeError for a sidecar it cannot read. *depth* is
    how many entry levels to join: 1 splices the direct upstreams and leaves
    theirs as leaves.

    An upstream with lineage version 3 or lower is spliced as written and not
    descended into: such a sidecar already holds its own upstreams. An entry of
    that version has nothing to join. A sidecar *lineage_of* cannot read does
    not raise here: it is named in ``notes``, as is whatever else is not
    expanded. Any other exception from *lineage_of* propagates, and a value
    that is neither a DAG nor ``None`` raises TypeError. The overlays are the
    root entry's own.
    """
    if dag.version < 4:
        return JoinedLineage(
            dag=dag,
            notes=(
                f"lineage version {dag.version} holds its upstreams inline; "
                f"nothing to join",
            ),
        )

    def splice(tag: dict, leaf: str, scope: str) -> tuple[tuple, tuple, tuple]:
        if depth < 1:
            return (
                (),
                (),
                (f"{_source_name(tag)}: not expanded, the depth bound was reached",),
            )
        return _splice_upstream(
            tag,
            leaf,
            scope,
            lineage_of,
            inner=lambda up: join_upstream_lineage(up, lineage_of, depth - 1),
        )

    return _merged(dag, tuple(splice(*source) for source in _source_leaves(dag)))


def source_leaf_of(dag: LineageDAG, node_id: str) -> str | None:
    """The source leaf a node stands for: a catalog-source tag or the
    RemoteTable directly under one. ``None`` for any other node."""
    return next(
        (leaf for tag, leaf, _ in _source_leaves(dag) if node_id in (tag["id"], leaf)),
        None,
    )


def upstream_prefix(dag: LineageDAG, leaf: str) -> str | None:
    """The id prefix the upstream under *leaf* is spliced with, so every id
    starting with it is inside that upstream; ``None`` if *leaf* is no source."""
    return next(
        (
            f"{leaf.rpartition('@')[0]}{tag['tag_metadata'].get('entry_name')}:"
            for tag, source_leaf, _ in _source_leaves(dag)
            if source_leaf == leaf
        ),
        None,
    )


def expand_upstream_leaves(
    dag: LineageDAG,
    leaves: frozenset[str],
    lineage_of: Callable[[str], LineageDAG | None],
    _tried: frozenset[str] = frozenset(),
    _notes: tuple[str, ...] = (),
) -> JoinedLineage:
    """Splice one entry level under each source leaf in *leaves*, and no other.

    The TUI expands one source at a time, so this is the join with the choice of
    sources handed in. A leaf inside a spliced upstream is in the graph only
    once its parent is spliced, so the splice repeats until no chosen leaf is
    left untried. A version 3 entry is returned as it is.
    """
    if dag.version < 4:
        return JoinedLineage(dag=dag)
    has_children = frozenset(_norm_edge(e)["from"] for e in dag.edges)
    todo = tuple(
        source
        for source in _source_leaves(dag)
        # a leaf with children already has its upstream inline
        if source[1] in leaves and source[1] not in _tried | has_children
    )
    if not todo:
        return JoinedLineage(dag=dag, notes=_notes)
    merged = _merged(
        dag,
        tuple(
            _splice_upstream(*source, lineage_of, inner=JoinedLineage)
            for source in todo
        ),
        _notes,
    )
    return expand_upstream_leaves(
        merged.dag,
        leaves,
        lineage_of,
        _tried | {leaf for _, leaf, _ in todo},
        merged.notes,
    )


def extract_lineage_dag(
    expr: Any,
    context: TranslationContext | None = None,
    warmed: set[Node] | None = None,
    bundled_from: tuple[tuple[Node, Node], ...] = (),
) -> LineageDAG:
    """Extract a compact, self-contained lineage DAG from an expression.

    The outer walk treats ``FlightExpr``/``FlightUDXF`` as leaves
    (``gen_children_flight_leaf``): a Flight node's ``input_expr`` is NOT
    flattened into the outer graph but recursed as a *nested* sub-DAG whose nodes
    live in the same shared table under a ``scope`` tag (the owning Flight
    label).  Nodes are deduped across scopes by ``content_hash`` (the durable
    ``node_hash``, shared with expr.yaml); the ``@op_N`` label is a readable
    within-doc handle.  BFS dedup guards nested-of-nested recursion.

    The walk stops at catalog sources (``catalog_source_remote_tables``): the
    RemoteTable under each catalog-source tag is a leaf, so an upstream
    entry's graph is not copied into this one. Only the written graph is cut;
    the expression, and every hash computed from it, are unchanged.

    *context* and *warmed* are a translation of *expr* already made, as the
    build makes one for expr.yaml: hashing reads relations out of it instead
    of translating the graph again, and each relation's ``node_hash`` is then
    the one expr.yaml records. Without them a fresh translation is made.

    *bundled_from* pairs each read the build bundled into *expr* with the
    node it replaced; a bundled local file's node records the replaced
    read's path or URI as ``original_location``.
    """
    root = to_node(expr)
    originals = dict(bundled_from)
    sources = catalog_source_remote_tables(expr)

    def stop_at_sources(node: Node) -> tuple[Node, ...]:
        return () if node in sources else gen_children_flight_leaf(node)

    hash_to_label: dict[str, str] = {}
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    edge_seen: set[tuple[str, str, str]] = set()
    expanded_flights: set[str] = set()
    counter = count(1)
    node_hash = make_node_hasher(context, warmed)

    def register(node: Node) -> str:
        h = node_hash(node)
        label = hash_to_label.get(h)
        if label is None:
            label = f"@{_op_slug(node)}_{next(counter)}"
            hash_to_label[h] = label
            nodes[label] = _node_dict(node, label, h, originals.get(node))
        return label

    def add_edge(frm: str, to: str, scope: str) -> None:
        key = (frm, to, scope)
        if key not in edge_seen:
            edge_seen.add(key)
            edges.append({"from": frm, "to": to, "scope": scope})

    def walk(subroot: Node, scope: str) -> str:
        graph = bfs(subroot, children=stop_at_sources)
        labels = {node: register(node) for node in graph}
        for node, children in graph.items():
            for child in children:
                add_edge(labels[node], labels[child], scope)
        # Expand each Flight node's input_expr as a nested sub-DAG (once).
        for node, label in labels.items():
            input_expr = getattr(node, "input_expr", None)
            if not isinstance(node, _FLIGHT_TYPES) or input_expr is None:
                continue
            if label in expanded_flights:
                continue
            expanded_flights.add(label)
            nodes[label]["nested_root"] = walk(to_node(input_expr), label)
        return labels[subroot]

    # one snapshot normalization context for the whole extraction, so
    # content_hash does not open (and walk the subtree for) one per node; the
    # build already warns about local read paths when it serializes, and
    # hashing translates the same Reads again
    with (
        SnapshotStrategy().normalization_context(root),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", LocalReadPathWarning)
        root_label = walk(root, ROOT_SCOPE)

    return LineageDAG(
        nodes=tuple(nodes.values()),
        edges=tuple(edges),
        root=root_label,
        overlays={},
        version=LINEAGE_VERSION,
    )


def build_tree(
    node: GenericNode,
    *,
    dedup: bool = True,
    max_depth: int | None = None,
) -> TextTree:
    seen: dict[str, int] = {}
    seq = count(1)
    token_memo: dict[int, str] = {}

    def _token(g: GenericNode) -> str:
        gid = id(g)
        if gid in token_memo:
            return token_memo[gid]
        op = g.op
        tok = tokenize(
            (
                getattr(op, "name", None),
                getattr(op, "schema", None),
                tuple(_token(c) for c in g.children),
            )
        )
        token_memo[gid] = tok
        return tok

    def _to_tree(g: GenericNode, depth: int) -> TextTree:
        if max_depth is not None and depth > max_depth:
            return TextTree("…")

        digest = _token(g) if dedup else None
        if digest is not None and digest in seen:
            ref = seen[digest]
            return TextTree(f"↻ see #{ref}")

        ref = next(seq)
        if digest is not None:
            seen[digest] = ref

        label = format_node(g.op)
        if dedup:
            label += f" #{ref}"
        children = tuple(_to_tree(child, depth + 1) for child in g.children)
        return TextTree(label, children=children)

    return _to_tree(node, 0)


# ── compact-view rendering (TUI) ───────────────────────────────────────


def _schema_diff_suffix(diff: Mapping[str, Any] | None) -> str:
    """One-line column delta: ``(+score, -raw, b→c, a: int64→float64)``."""
    if not diff:
        return ""
    parts = (
        [f"+{col}" for col in diff.get("added") or ()]
        + [f"-{col}" for col in diff.get("removed") or ()]
        + [f"{old}→{new}" for old, new in (diff.get("renamed") or {}).items()]
        + [
            f"{col}: {before}→{after}"
            for col, (before, after) in (diff.get("retyped") or {}).items()
        ]
    )
    if not parts:
        return ""
    shown = ", ".join(parts[:3]) + ("…" if len(parts) > 3 else "")
    return f"   ({shown})"


# Kinds whose own label already carries the schema transition (`N→M cols`), so a
# plain `(N cols)` on top would be redundant.
_TRANSITION_KINDS = ("flight_udxf", "flight_expr")

# Kinds whose label does NOT already name a backend: `duckdb:orders` and
# `Read[duckdb]` and `RemoteTable[duckdb → xorq]` do, a bare `Join(...)` or
# `Cache[...]` does not.
_BACKEND_TAG_KINDS = (
    "join",
    "cache",
    "pin",
    "udf",
    "tag",
    "flight_udxf",
    "flight_expr",
)


def compact_node_label(node: dict) -> str:
    """One-line label for a boundary node: what it is, how wide, and where.

    ``<kind label> (<n> cols) [<backend>]``, dropping any piece the node cannot
    supply. Flight kinds render their schema *transition* instead of a single
    width, and the UDXF column delta stays last so the eye lands on it.
    """
    kind = base_kind(node.get("boundary_kind"))
    parts = [_kind_label(node, kind)]
    n_cols = len(node.get("schema") or {})
    if n_cols and kind not in _TRANSITION_KINDS:
        parts.append(f"({n_cols} cols)")
    if kind in _BACKEND_TAG_KINDS and (backend := node.get("backend")):
        parts.append(f"[{backend}]")
    return " ".join(parts) + _schema_diff_suffix(node.get("schema_diff"))


def _kind_label(node: dict, kind: str | None) -> str:
    if kind == "flight_udxf":
        cls = node.get("udxf_class", "udxf")
        n_in = len(node.get("schema_in_observed") or {})
        n_out = len(node.get("schema_out") or {})
        return f"UDXF[{cls}] : {n_in}→{n_out} cols"
    if kind == "flight_expr":
        n_in = len(node.get("input_schema") or {})
        n_out = len(node.get("output_schema") or {})
        return f"FlightExpr : {n_in}→{n_out} cols"
    if kind == "cache":
        return f"Cache[{node.get('cache_kind', 'cache')}]"
    if kind == "pin":
        key = node.get("cache_key") or ""
        return f"Pin[{key[:8]}]" if key else "Pin"
    if kind == "engine_crossing":
        target = node.get("backend", "?")
        source = node.get("source_backend")
        # A same-backend crossing (into_backend onto its own source) has no hop
        # to show; rendering "duckdb → duckdb" would be noise.
        if source and source != target:
            return f"RemoteTable[{source} → {target}]"
        return f"→ {target}"
    if kind == "ingestion":
        backend = node.get("backend")
        label = f"Read[{backend}]" if backend else "Read"
        # a build stores each table as a Read under the table's name; keep a
        # name someone gave, not one ibis or xorq generated
        name = node.get("table_name")
        given = name and not is_generated_name(name)
        return f"{label} {name}" if given else label
    if kind in ("table", "unbound"):
        backend = node.get("backend")
        name = node.get("table_name") or ""
        return f"{backend}:{name}" if backend else (name or node.get("label", "table"))
    if kind == "join":
        return f"Join({node.get('n_inputs', '?')} inputs)"
    if kind == "udf":
        return f"UDF[{node.get('udf_name', '?')}]"
    if kind == "tag":
        tm = node.get("tag_metadata") or {}
        return f"Tag[{tm.get('tag', '')}]" if isinstance(tm, Mapping) else "Tag"
    return node.get("label", node.get("type", "?"))


def _via_suffix(via: list) -> str:
    if not via:
        return ""
    shown = ", ".join(via[:3]) + ("…" if len(via) > 3 else "")
    return f"   via [{shown}]"


def _view_containing(
    dag: LineageDAG, nid: str, view_of: Callable[[str], dict] | None = None
) -> dict | None:
    """The view *nid* lives in: the root graph, or a Flight's own scope.

    A node reached only inside a Flight's nested lineage is absent from the root
    view, so rooting a subtree at it means finding its scope first. *view_of*
    selects the flavour of view (compact by default, ``dag.scope`` for the
    stored graph).
    """
    if view_of is None:

        def view_of(scope: str) -> dict:
            return dag.compact(scope=scope)

    view = view_of(ROOT_SCOPE)
    if any(n["id"] == nid for n in view["nodes"]):
        return view
    for boundary in dag.boundaries():
        if boundary.get("nested_root") is None:
            continue
        nested = view_of(boundary["id"])
        if any(n["id"] == nid for n in nested["nodes"]):
            return nested
    return None


def _expand_ids(expand_columns: str | Iterable[str] | None) -> frozenset[str]:
    """One node id, several, or none, as a set. Shared by both renderers."""
    return frozenset(
        (expand_columns,) if isinstance(expand_columns, str) else (expand_columns or ())
    )


COLUMN_KIND = "column"

# Schemas a node stores, in the order they read, and how a column row labels the
# side it came from. A Flight boundary is the one kind whose schema changes across
# it, so both sides are drawn; everything else has the one schema.
_COLUMN_SCHEMAS: dict[str, tuple[tuple[str, str], ...]] = {
    "flight_udxf": (("schema_in_observed", "in "), ("schema_out", "out ")),
    "flight_expr": (("input_schema", "in "), ("output_schema", "out ")),
}
_DEFAULT_COLUMN_SCHEMAS = (("schema", ""),)


def node_columns(node: dict) -> tuple[str, ...]:
    """One label per column the node stores: ``name  dtype``, names padded.

    A Flight boundary labels each side (``in``/``out``) and marks what its stored
    ``schema_diff`` says changed, so the transition reads off the rows themselves.
    Returns ``()`` for a node that stores no schema -- there is nothing to expand.
    """
    kind = base_kind(node.get("boundary_kind"))
    diff = node.get("schema_diff") or {}
    added = set(diff.get("added") or ())
    removed = set(diff.get("removed") or ())
    retyped = set(diff.get("retyped") or ())
    rows: list[tuple[str, str]] = []
    for key, side in _COLUMN_SCHEMAS.get(kind, _DEFAULT_COLUMN_SCHEMAS):
        schema = node.get(key) or {}
        for name, dtype in schema.items():
            # `+`/`~` come from the stored diff; a column the diff calls renamed
            # is a plain row on both sides, which is what the rename says it is.
            if name in added:
                mark = "+ "
            elif name in retyped:
                mark = "~ "
            else:
                mark = ""
            rows.append((f"{side}{mark}{name}", str(dtype)))
        # A dropped column is gone from `after`, so it only shows on the in side.
        if side == "out ":
            for name in sorted(removed):
                rows.append((f"{side}- {name}", ""))
    if not rows:
        return ()
    width = max(len(label) for label, _ in rows) + 2
    return tuple(f"{label:<{width}}{dtype}".rstrip() for label, dtype in rows)


def _compact_lineage_tree(
    dag: LineageDAG,
    root: str | None = None,
    expand_columns: str | Iterable[str] | None = None,
) -> TextTree | None:
    """Compact boundary tree, or ``None`` when there is nothing to render.

    Non-boundary runs collapse into ``via [...]`` on the surviving edges; Flight
    boundaries carry their nested input lineage as an indented sub-tree. Each
    node keeps its ``kind`` so a renderer can style per boundary kind without
    re-parsing the label, and its ``node_id`` so a renderer can address it.

    Two dials:

    - *root* — render the subtree feeding one node instead of the whole expression.
    - *expand_columns* — node ids to expand: their columns become child rows,
      tagged ``kind="column"`` and carrying the node's id, so a renderer can style
      them apart and a caller can fold them back.
    """
    by_id = dag.by_id
    expand_ids = _expand_ids(expand_columns)
    # Views and their child indexes are built once per scope, not once per node,
    # so the walk stays O(V+E) however often a caller re-renders (the TUI does it
    # on every keypress).
    views: dict[str, dict] = {}
    child_index: dict[str, dict[str, list]] = {}

    def view_for(scope: str) -> dict:
        if scope not in views:
            views[scope] = dag.compact(scope=scope)
        return views[scope]

    def children_of(scope: str) -> dict[str, list]:
        if scope not in child_index:
            index: dict[str, list] = defaultdict(list)
            for edge in view_for(scope)["edges"]:
                index[edge["from"]].append((edge["to"], tuple(edge.get("via") or ())))
            child_index[scope] = index
        return child_index[scope]

    def column_kids(nid: str, node: dict) -> list[TextTree]:
        if nid not in expand_ids:
            return []
        return [
            TextTree(label, kind=COLUMN_KIND, node_id=nid)
            for label in node_columns(node)
        ]

    def build(scope: str, nid: str, seen: frozenset, marker: str = "") -> TextTree:
        node = by_id.get(nid, {"label": nid, "type": "?"})
        # Columns first: they describe this node, where the rest are its inputs.
        kids: list[TextTree] = column_kids(nid, node)

        nested_root = node.get("nested_root")
        if nested_root is not None:
            # A Flight boundary's input lineage lives in its own scope: render it
            # as a sub-tree marked with the crossing arrow at its root.
            kids.append(build(nid, nested_root, frozenset({nested_root}), "↳ "))

        for child_id, via in children_of(scope).get(nid, ()):
            child = by_id[child_id]
            if child_id in seen:
                kids.append(
                    TextTree(
                        f"↻ {compact_node_label(child)}",
                        kind=base_kind(child.get("boundary_kind")),
                        node_id=child_id,
                    )
                )
                continue
            subtree = build(scope, child_id, seen | {child_id})
            kids.append(evolve(subtree, via=via))

        return TextTree(
            marker + compact_node_label(node),
            tuple(kids),
            kind=base_kind(node.get("boundary_kind")),
            node_id=nid,
        )

    if root is None:
        root, scope = view_for(ROOT_SCOPE)["root"], ROOT_SCOPE
    else:
        # A node the compact view dropped (non-boundary, or unreachable) still
        # renders as its own one-line tree rather than nothing.
        view = _view_containing(dag, root, view_for) or {"scope": ROOT_SCOPE}
        scope = view.get("scope", ROOT_SCOPE)
    if root is None or root not in by_id:
        return None
    return build(scope, root, frozenset({root}))


def compact_lineage_rows(
    dag: LineageDAG,
    root: str | None = None,
    expand_columns: str | Iterable[str] | None = None,
) -> tuple[LineageRow, ...]:
    """One row per rendered line, with the tree glyphs, label, kind, ``via`` and
    node id kept apart so a renderer can style or address each piece (see
    ``catalog/tui.py``).

    *root* and *expand_columns* are :func:`_compact_lineage_tree`'s dials.
    """
    tree = _compact_lineage_tree(dag, root=root, expand_columns=expand_columns)
    return () if tree is None else tree.rows()


def format_compact_lineage(
    dag: LineageDAG,
    root: str | None = None,
    expand_columns: str | Iterable[str] | None = None,
) -> str:
    """Render a :class:`LineageDAG` as a compact boundary-only text tree.

    Pass *root* (a node id) to render only what feeds that node, or
    *expand_columns* (node ids) to list those nodes' columns under them.
    """
    tree = _compact_lineage_tree(dag, root=root, expand_columns=expand_columns)
    return "(empty)" if tree is None else str(tree)


# ── mermaid rendering ──────────────────────────────────────────────────
#
# A second renderer over the same compact views. Unlike the text tree this keeps
# the *graph*: a node shared by two consumers is one mermaid node with two
# inbound edges, where the tree has to repeat it (or mark it `↻`).

# Fill/stroke per boundary kind. Deliberately not the TUI's theme colours: a
# mermaid diagram is pasted into docs and issues with their own background.
_MERMAID_STYLES: dict[str, str] = {
    "flight_udxf": "fill:#ffe0f0,stroke:#c2185b,color:#111",
    "flight_expr": "fill:#ffe0f0,stroke:#c2185b,color:#111",
    "engine_crossing": "fill:#e3f2fd,stroke:#1976d2,color:#111",
    "cache": "fill:#e8f5e9,stroke:#2e7d32,color:#111",
    "pin": "fill:#e8f5e9,stroke:#1b5e20,color:#111",
    "ingestion": "fill:#fff8e1,stroke:#f9a825,color:#111",
    "udf": "fill:#f3e5f5,stroke:#7b1fa2,color:#111",
    "join": "fill:#eceff1,stroke:#455a64,color:#111",
    "table": "fill:#f5f5f5,stroke:#616161,color:#111",
    "unbound": "fill:#fff3e0,stroke:#ef6c00,color:#111",
    "tag": "fill:#f5f5f5,stroke:#9e9e9e,color:#111",
    # Non-boundary plumbing, only drawn in the expanded graph: recede visually so
    # the boundaries still read as the structure.
    "unknown": "fill:#fafafa,stroke:#bdbdbd,stroke-dasharray:3 3,color:#555",
}
_MERMAID_UNKNOWN = "unknown"


def _mermaid_slug(text: str) -> str:
    """Anything -> a bare word, which is all a mermaid id may contain."""
    return "".join(c if c.isalnum() or c == "_" else "_" for c in text)


def _mermaid_id(node_id: str) -> str:
    """`@flight_u_d_x_f_17` -> `n_flight_u_d_x_f_17` (mermaid ids are bare words)."""
    return "n_" + _mermaid_slug(node_id)


def _mermaid_text(label: str) -> str:
    """Escape a label for a mermaid `["..."]` node."""
    return (
        label.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _mermaid_scope_title(node: dict) -> str:
    """`UDXF[OrderEnricher]` out of the full label: a subgraph title wants the
    node's identity, not its widths and column delta."""
    label = compact_node_label(node)
    for separator in ("   ", " : ", " ("):
        label = label.split(separator, 1)[0]
    return f"input of {label}"


def format_mermaid_lineage(
    dag: LineageDAG,
    root: str | None = None,
    raw: bool = False,
    expand_columns: str | Iterable[str] | None = None,
) -> str:
    """Render a :class:`LineageDAG` as a mermaid `flowchart`.

    Edges point **downstream** (a source to its consumer), the reverse of the
    stored depends-on direction, so `TD` lays the diagram out as the pipeline
    reads: sources at the top, the final expression at the bottom. A Flight
    boundary's nested input lineage becomes a `subgraph`, which is what the
    stored `scope` tag means.

    Three dials, which compose:

    - *root* — render only what feeds that node.
    - *raw* — draw the *stored* graph instead of the compact one: every node, with
      the runs that `compact()` folds into `via` drawn as real nodes.
    - *expand_columns* — node ids to expand: their columns are listed inside the
      node, leaving the shape of the graph alone.

    The walk is a DFS: a node is declared once, edges once, and a per-path
    ``seen`` set stops a cycle.
    """
    by_id = dag.by_id
    lines = ["flowchart TD"]
    kinds: dict[str, set[str]] = defaultdict(set)
    declared: set[str] = set()
    drawn: set[tuple[str, str]] = set()
    expand_ids = _expand_ids(expand_columns)
    # Views and their child indexes are built once per scope, not once per node,
    # as in `_compact_lineage_tree`: the walk visits every node, and a raw view
    # of a large graph re-derived per visit would make the render quadratic.
    views: dict[str, dict] = {}
    child_index: dict[str, dict[str, list]] = {}

    def view_for(scope: str) -> dict:
        # dag.scope() is the stored graph for one scope; dag.compact() collapses it.
        if scope not in views:
            views[scope] = dag.scope(scope) if raw else dag.compact(scope=scope)
        return views[scope]

    def children_of(scope: str) -> dict[str, list]:
        if scope not in child_index:
            index: dict[str, list] = defaultdict(list)
            for edge in view_for(scope)["edges"]:
                index[edge["from"]].append((edge["to"], tuple(edge.get("via") or ())))
            child_index[scope] = index
        return child_index[scope]

    def declare(nid: str, indent: str) -> None:
        node = by_id.get(nid, {})
        kind = base_kind(node.get("boundary_kind")) or _MERMAID_UNKNOWN
        kinds[kind].add(_mermaid_id(nid))
        parts = [compact_node_label(node) if node else nid]
        if nid in expand_ids:
            # `<br/>` keeps the columns inside the node: expanding says what flows
            # through it, not what the graph around it looks like.
            parts.extend(node_columns(node))
        label = "<br/>".join(_mermaid_text(part) for part in parts)
        lines.append(f'{indent}{_mermaid_id(nid)}["{label}"]')

    def draw_edge(upstream: str, downstream: str, via: tuple, indent: str) -> None:
        if (upstream, downstream) in drawn:
            return
        drawn.add((upstream, downstream))
        # reversed: data flows from the upstream node into its consumer
        if via:
            # truncate as the text renderer's `_via_suffix` does, ellipsis and all
            shown = ", ".join(via[:3]) + ("…" if len(via) > 3 else "")
            arrow = f"-->|via {shown}|"
        else:
            arrow = "-->"
        lines.append(
            f"{indent}{_mermaid_id(upstream)} {arrow} {_mermaid_id(downstream)}"
        )

    def walk(nid: str, scope: str, indent: str, seen: frozenset) -> None:
        if nid not in declared:
            declared.add(nid)
            declare(nid, indent)
            nested_root = by_id.get(nid, {}).get("nested_root")
            if nested_root is not None:
                # the Flight node itself sits outside its own input subgraph
                title = _mermaid_text(_mermaid_scope_title(by_id[nid]))
                lines.append(f'{indent}subgraph {_mermaid_id(nid)}_scope["{title}"]')
                walk(nested_root, nid, indent + "  ", frozenset({nested_root}))
                lines.append(f"{indent}end")
                draw_edge(nested_root, nid, (), indent)
        for child_id, via in children_of(scope).get(nid, ()):
            if child_id in seen:
                continue
            walk(child_id, scope, indent, seen | {child_id})
            draw_edge(child_id, nid, via, indent)

    if root is None:
        start = view_for(ROOT_SCOPE)["root"]
        scope = ROOT_SCOPE
    else:
        view = _view_containing(dag, root, view_for) or {"scope": ROOT_SCOPE}
        start, scope = root, view.get("scope", ROOT_SCOPE)
    if start is None or start not in by_id:
        return 'flowchart TD\n  empty["(empty)"]'

    walk(start, scope, "  ", frozenset({start}))
    for kind, members in sorted(kinds.items()):
        if style := _MERMAID_STYLES.get(kind):
            lines.append(f"  classDef {kind} {style}")
            lines.append(f"  class {','.join(sorted(members))} {kind}")
    return "\n".join(lines)
