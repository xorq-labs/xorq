"""Opaque-leaf placeholder rewriting and Expr / ScalarUDF normalizers.

Used by both the global ``HASHER`` (via the registered ``Expr`` rule) and
``SnapshotStrategy`` (which sets ``_current_hasher`` so transitive tokenize
calls inside ``_parent_token`` propagate the snapshot-flavored rules instead
of falling back to the global, data-sensitive HASHER).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import itertools
from pathlib import PurePath
from typing import TYPE_CHECKING

import cloudpickle
import xxhash

from xorq.common.utils.dasher._canonical import normalize_inmemorytable_canonical


if TYPE_CHECKING:
    from typing import Callable, Literal, TypedDict

    from xorq.vendor.ibis.common.collections import FrozenOrderedDict
    from xorq.vendor.ibis.expr.operations.core import Node
    from xorq.vendor.ibis.expr.operations.relations import (
        DatabaseTable,
        InMemoryTable,
    )
    from xorq.vendor.ibis.expr.operations.udf import AggUDF, ScalarUDF
    from xorq.vendor.ibis.expr.relations import Read
    from xorq.vendor.ibis.expr.schema import Schema
    from xorq.vendor.ibis.expr.types.core import Expr

    SlotKind = Literal["Read", "DatabaseTable", "InMemoryTable"]

    class SlotDict(TypedDict):
        index: int
        kind: SlotKind
        name: str
        hash: str

    from xorq.expr.relations import CacheTag, HashingTag, TeeNode

    class ExprMetadata(TypedDict):
        version: Literal[4]
        structural_hash: str
        slots: list[SlotDict]


class _MissingSentinel:
    def __dasher_tokenize__(self):
        return ("_MISSING",)

    def __repr__(self):
        return "_MISSING"


_MISSING = _MissingSentinel()

# Per-outer-call memo for ``_parent_token``.  Cross-engine nested expressions
# (``RemoteTable`` containing a ``RemoteTable`` containing …) trigger a fresh
# ``hasher.tokenize`` of every opaque parent at every level
_parent_token_memo: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "_xorq_parent_token_memo", default=None
)

# Per-outer-call memo for ``_normalize_expr_xorq`` keyed by ``op``.
_expr_normalize_memo: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "_xorq_expr_normalize_memo", default=None
)

# Per-outer-call memo for ``_normalize_computed_kwargs_expr`` keyed by
# ``(id(hasher), op)``.  Each step of a fitted pipeline nests the previous
# step's model expression, and its structural hash tokenizes every UDF below
# it, so without this the cost of a deep pipeline roughly quadruples per step.
_cke_normalize_memo: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "_xorq_cke_normalize_memo", default=None
)

# When True, TeeNode writer identity is folded into the structural hash.
# Set by ``get_expr_hash`` (build hash path) so that different writers produce
# different build artifacts, while the cache hash path leaves this False.
_include_tee_nodes: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_xorq_include_tee_nodes", default=False
)


@contextlib.contextmanager
def include_tee_nodes() -> contextlib.AbstractContextManager[None]:
    token = _include_tee_nodes.set(True)
    try:
        yield
    finally:
        _include_tee_nodes.reset(token)


def _rename_unbound_xorq(op: Node, prefix: str = "static") -> Node:
    """Rewrite UnboundTable nodes to sequential placeholder names.

    Equivalent of ``xorq_dasher.rules.expr._rename_unbound`` but with a correct
    op.replace callback signature: dasher 0.1.0's version uses ``**kwargs``
    which captures nothing when ibis passes the rewritten-children dict as a
    positional, then crashes when ``__recreate__({})`` is called on ops with
    required fields (e.g. ``Field`` needs ``rel`` and ``name``).
    """

    from xorq.vendor.ibis.expr.operations.relations import UnboundTable  # noqa: PLC0415

    count = itertools.count()

    def rename(node, _kwargs=None, **_kw):
        if isinstance(node, UnboundTable):
            return node.copy(name=f"{prefix}-{next(count)}")
        if _kwargs:
            return node.__recreate__(_kwargs)
        return node

    return op.replace(rename)


def _canonicalize_opaque_part(part: object) -> object:
    """Map filesystem paths (and paths nested in sequences) to their string
    form, elementwise; leave everything else alone.

    ``PurePath.__str__`` is defined by the class, so it is address-free and
    process-stable -- but dasher has no ``PurePath`` normalizer, and read
    anchors reach ``_stable_opaque_name`` as a ``Path`` or a sequence of them.
    Converting here keeps them hashable without registering a global rule that
    would change how paths tokenize everywhere else.
    """
    if isinstance(part, PurePath):
        return str(part)
    if isinstance(part, (list, tuple)):
        return tuple(_canonicalize_opaque_part(el) for el in part)
    return part


def require_normalize_method(read: Read) -> Callable:
    """Return ``read.normalize_method``, raising a diagnosable error if unset.

    Shared by every path-less-``Read`` identity site (the xorq Read rule, the
    snapshot Read normalizer, and the opaque-placeholder rewrite) so they all
    fail the same explicable way instead of one raising ``ValueError`` and the
    others a bare ``TypeError`` from calling ``None``. Unreachable through the
    public constructors -- defense in depth for hand-built ops.
    """
    normalize_method = read.normalize_method
    if normalize_method is None:
        raise ValueError(
            f"Read op {getattr(read, 'name', read)!r} has neither a "
            "hash_path nor a normalize_method; path-less reads must set a "
            "registered normalize_method"
        )
    return normalize_method


def _stable_opaque_name(prefix: str, *parts: str | Schema | FrozenOrderedDict) -> str:
    """Build a deterministic placeholder name from xxhash of structural parts.

    xorq_dasher 0.1.0's ``_opaque_to_placeholder`` uses ``id(node)`` for some
    leaf names, which breaks across catalog reloads (different Python object
    identities for semantically-identical Reads). This helper keys on a
    content-stable hash of the supplied parts instead.

    Each part is run through the project's canonical ``tokenize`` rather than
    ``str``. ``str`` is only process-stable for types that define ``__str__``:
    for a container (``tuple``, ``dict``, ...) it reprs its members, so a single
    member whose class inherits the default ``object.__repr__`` embeds a memory
    address and the placeholder name -- and therefore ``tokenize(expr)``, the
    build hash, and the build directory name -- silently varies between
    processes. Tokenizing per part makes any part type safe by construction.
    """
    # Lazy: HASHER is constructed in ``__init__`` *after* this module is
    # imported, so a top-level import here would create a bootstrap cycle.
    from xorq.common.utils.dasher import tokenize  # noqa: PLC0415

    payload = "|".join(tokenize(_canonicalize_opaque_part(p)) for p in parts).encode(
        "utf-8"
    )
    return f"{prefix}-{xxhash.xxh128(payload).hexdigest()[:16]}"


def _parent_token(thing: Expr | Node | _MissingSentinel) -> str:
    """Tokenize an opaque sub-expression's parent / inner expr structurally.

    Used to fold the inner expression's identity into the placeholder name so
    two opaque wrappers with the same schema/cache-type/etc. but different
    inner expressions do not collide. Accepts either Op or Expr.

    Uses ``_current_hasher`` when set (so snapshot tokenize propagates its
    data-blind rules into recursive parent normalization); otherwise falls
    back to the global HASHER.

    Memoized per outer call via :data:`_parent_token_memo` — without this,
    deep cross-engine ``into_backend`` chains pay O(depth²) re-tokenization
    of shared parent sub-expressions.  Key includes ``id(hasher)`` so
    snapshot-flavored and default-flavored calls don't share entries.
    """
    # Lazy: HASHER is constructed in ``__init__`` *after* this module is
    # imported, so a top-level import here would create a bootstrap cycle.
    from xorq.common.utils.dasher import HASHER, _current_hasher  # noqa: PLC0415

    memo = _parent_token_memo.get()
    hasher = _current_hasher.get() or HASHER
    thing, key = _parent_token_key(thing, hasher)
    if memo is not None and key in memo:
        return memo[key]
    tok = hasher.tokenize(thing)
    if memo is not None:
        memo[key] = tok
    return tok


def _parent_token_key(
    thing: Expr | Node | _MissingSentinel, hasher: object
) -> tuple[Expr | Node | _MissingSentinel, tuple]:
    """*thing* as :func:`_parent_token` tokenizes it, and its memo key."""
    if hasattr(thing, "to_expr") and not hasattr(thing, "op"):
        thing = thing.to_expr()
    op = thing.op() if hasattr(thing, "op") else thing
    return thing, (id(hasher), op)


def _placeholder_parents(node: Node) -> tuple[Expr, ...] | None:
    """The expressions :func:`_xorq_opaque_to_placeholder` tokenizes in full,
    through :func:`_parent_token`, to name *node*'s placeholder; ``None`` when
    *node* gets no placeholder and the rewrite descends into its children.

    A ``CacheTag`` or ``Read`` placeholder tokenizes no expression.
    """
    from xorq.expr.relations import (  # noqa: PLC0415
        CachedNode,
        CacheTag,
        FlightExpr,
        FlightUDXF,
        Read,
        RemoteTable,
    )

    match node:
        case CacheTag() | Read():
            return ()
        case CachedNode():
            return (node.parent,)
        case RemoteTable():
            return (node.remote_expr,)
        case FlightExpr() | FlightUDXF():
            return (node.input_expr,)
        case _:
            return None


@functools.cache
def _placeholder_parent_types() -> tuple[type, ...]:
    """The op types whose placeholder :func:`_placeholder_parents` gives
    parent expressions for."""
    from xorq.expr.relations import (  # noqa: PLC0415
        CachedNode,
        FlightExpr,
        FlightUDXF,
        RemoteTable,
    )

    return (CachedNode, RemoteTable, FlightExpr, FlightUDXF)


def _tokenize_parents_innermost_first(op: Node) -> None:
    """Fill the :func:`_parent_token` memo for every placeholder under *op*,
    innermost first.

    Tokenizing a parent expression tokenizes the parents nested in it, and so
    on down, about 13 frames per level, so a chain of ``into_backend`` hops ran
    out of stack from about 70 levels, and earlier the deeper its caller. In
    this order every parent finds the ones below it memoized, so the
    placeholders of a chain cost the same frames however deep it is. The walk
    follows the edges the placeholder rewrite follows: a placeholder's parent
    expressions, and every other node's children. It stops at a parent already
    memoized, whose own parents were tokenized with it, so a nested call made
    while an outer walk fills the memo walks only its own level.

    Other recursion is untouched: rewrites that descend opaque edges, such as
    :func:`_placeholder_build_names`, still take a few frames per level.
    """
    # Lazy: HASHER is constructed in ``__init__`` *after* this module is
    # imported, so a top-level import here would create a bootstrap cycle.
    from xorq.common.utils.dasher import (  # noqa: PLC0415  # xorq-style: disable=redundant-import,unlisted-import
        HASHER,
        _current_hasher,
    )
    from xorq.common.utils.graph_utils import gen_children_of, to_node  # noqa: PLC0415

    memo = _parent_token_memo.get()
    if memo is None:
        return
    hasher = _current_hasher.get() or HASHER

    def children(node):
        parents = _placeholder_parents(node)
        if parents is None:
            return gen_children_of(node)
        return (
            to_node(parent)
            for parent in parents
            if _parent_token_key(parent, hasher)[1] not in memo
        )

    # Depth-first from an explicit stack, recording each node after its
    # children: an inner placeholder is always recorded before an outer one.
    finished = []
    seen = set()
    stack = [(op, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            finished.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))
            stack.extend((child, False) for child in children(node))
    for node in finished:
        for parent in _placeholder_parents(node) or ():
            _parent_token(parent)


def _xorq_opaque_to_placeholder(node, _kwargs=None, **_kw):
    """Replace opaque leaf nodes with UnboundTable placeholders.

    Mirrors xorq_dasher.rules.expr._opaque_to_placeholder but
    (a) uses content-stable hashes instead of ``id()`` so tokenize is
    reproducible across catalog reloads, and
    (b) folds the *parent/inner* expression's structural token into each
    placeholder name so wrappers with identical schema but distinct inner
    expressions do not collide.

    Callable from both ibis ``op.replace`` (positional ``(node, kwargs)``)
    and xorq's ``replace_nodes`` (same shape); for non-opaque nodes with
    rewritten children, ``_kwargs`` is the children-dict and we recreate.
    """
    import xorq.expr.operations as xops  # noqa: PLC0415
    from xorq.expr import api  # noqa: PLC0415
    from xorq.expr.relations import (  # noqa: PLC0415
        CachedNode,
        CacheTag,
        FlightExpr,
        FlightUDXF,
        Read,
        RemoteTable,
        cache_tag_identity_parts,
    )

    match node:
        case CacheTag():
            # A pinned read is a leaf: its placeholder is keyed on the cache key
            # (the frozen read's table name), which is base_path-independent and
            # needs no source. Returning a placeholder here also stops the
            # rewrite from descending ``parent``'s absolute path or ``uncached``'s
            # discarded upstream into the SQL. See CacheTag.__dasher_tokenize__.
            # Identity fields shared via cache_tag_identity_parts; the "cachetag"
            # prefix is this layer's own (distinct from the "cache-tag" token,
            # since it lands in the structural SQL).
            name = _stable_opaque_name("cachetag", *cache_tag_identity_parts(node))
        case CachedNode():
            name = _stable_opaque_name(
                "cached",
                node.schema,
                type(node.cache).__name__,
                _parent_token(node.parent),
            )
        case Read():
            read_kwargs = dict(node.read_kwargs)
            if "hash_path" not in read_kwargs:
                # path-less Read (e.g. an API-backed source): anchor on the
                # registered normalize_method's identity, mirroring the
                # path-less branch of _normalize_read_xorq. Checked before
                # read_path so all three path-less sites share one predicate.
                anchor = require_normalize_method(node)(node)
            else:
                rp = read_kwargs.get("read_path")
                anchor = rp if rp is not None else read_kwargs["hash_path"]
            name = _stable_opaque_name("read", node.schema, anchor)
        case RemoteTable():
            name = _stable_opaque_name(
                "remote",
                node.schema,
                _parent_token(node.remote_expr),
                getattr(node.source, "name", ""),
            )
        case FlightExpr():
            # unbound_expr names are user-chosen and may differ between two
            # FlightExprs that should hash identically (see
            # test_flight_expr_name_doesnt_matter). Canonicalize via
            # _rename_unbound_xorq before folding into the placeholder name.
            name = _stable_opaque_name(
                "flight-expr",
                node.schema,
                _parent_token(node.input_expr),
                _parent_token(_rename_unbound_xorq(node.unbound_expr.op()).to_expr()),
            )
        case FlightUDXF():
            # See ``_dispatch_databasetable``: fold type-identity alongside
            # ``exchange_f`` so two UDXF classes that both lack
            # ``exchange_f`` don't collide.
            name = _stable_opaque_name(
                "flight-udxf",
                node.schema,
                _parent_token(node.input_expr),
                type(node.udxf).__qualname__,
                _parent_token(getattr(node.udxf, "exchange_f", _MISSING)),
            )
        case xops.NamedScalarParameter():
            # Replace with a typed NULL so SQL compilation works without a
            # translation rule for NamedScalarParameter.  A bare Literal
            # (no .name()) is required — Project forbids Alias values.
            # Parameter identity (label, dtype, default) is folded into the
            # structural hash separately via _collect_param_anchors.
            return api.literal(value=None, type=node.dtype).op()
        case _:
            if _kwargs:
                return node.__recreate__(_kwargs)
            return node
    return api.table(node.schema, name=name).op()


def _placeholder_build_names(op: Node) -> Node:
    """Replace the names a build generates with placeholders, for SQL hashing.

    An ``InMemoryTable`` compiles to a random name and a UDF given no name to a
    counter-suffixed one, so the same expression built twice compiles to two
    SQL strings. Each ``InMemoryTable`` becomes an unbound table keyed by schema
    and position, and each UDF class a subclass named by its first-appearance
    order. Neither carries identity here: an ``InMemoryTable``'s data is an
    outer data slot, and a UDF's function is in the structural hash's ``udfs``.

    A ``DatabaseTable`` keeps its name, generated or not: an unbound placeholder
    would drop its backend, and the SQL would compile with the default one. So
    a model trained on a table registered or read with no ``table_name`` takes
    a new key on every build.
    """
    from xorq.common.utils.graph_utils import replace_nodes  # noqa: PLC0415
    from xorq.expr import api, udf  # noqa: PLC0415
    from xorq.vendor.ibis.expr.operations.relations import (  # noqa: PLC0415
        InMemoryTable,
    )
    from xorq.vendor.ibis.expr.operations.udf import AggUDF, ScalarUDF  # noqa: PLC0415

    memtable_count = itertools.count()
    udf_classes = {}

    # Known limit: a fresh class per call makes the rewritten op unequal across
    # calls, so each tokenize adds an entry to ``to_sql``'s unbounded
    # ``_cached_with_op`` cache. Main already adds one per tokenize of a fitted
    # pipeline (``restore_udf`` makes a new class per call); this adds more.
    def _placeholder_class(cls):
        if cls not in udf_classes:
            name = f"udf_{len(udf_classes)}"
            udf_classes[cls] = type(name, (cls,), {"__func_name__": name})
        return udf_classes[cls]

    def rename(node, _kwargs=None, **_kw):
        if isinstance(node, InMemoryTable):
            name = _stable_opaque_name(
                "memtable", node.schema, str(next(memtable_count))
            )
            return api.table(node.schema, name=name).op()
        if isinstance(node, (AggUDF, ScalarUDF)):
            args = _kwargs or dict(zip(node.__argnames__, node.__args__))
            return _placeholder_class(type(node))(**args)
        if _kwargs:
            return node.__recreate__(_kwargs)
        return node

    # Descend opaque edges (a fitted model sits under ``CachedNode.parent``), but
    # not a nested ``ExprScalarUDF``'s model: its token comes from its own
    # normalization, memoized on the unrewritten op, which a rewrite would miss.
    return replace_nodes(
        rename, op, stop=lambda node: isinstance(node, udf.ExprScalarUDF)
    )


def _normalize_computed_kwargs_expr(cke: Expr) -> str:
    """Token of :func:`_normalize_computed_kwargs_expr_impl`, memoized per
    outer call via :data:`_cke_normalize_memo`. A token rather than the tuple,
    so a memo hit does not re-normalize the UDF ops the tuple holds."""
    # Lazy: HASHER is constructed in ``__init__`` *after* this module is
    # imported, so a top-level import here would create a bootstrap cycle.
    from xorq.common.utils.dasher import (  # noqa: PLC0415  # xorq-style: disable=redundant-import,unlisted-import
        HASHER,
        _current_hasher,
    )

    hasher = _current_hasher.get() or HASHER
    memo = _cke_normalize_memo.get()
    key = (id(hasher), cke.op())
    if memo is not None and key in memo:
        return memo[key]
    tok = hasher.tokenize(_normalize_computed_kwargs_expr_impl(cke))
    if memo is not None:
        memo[key] = tok
    return tok


def _normalize_computed_kwargs_expr_impl(cke: Expr) -> tuple:
    """Content-stable, structural-only normalization of a ``computed_kwargs_expr``.

    The default Expr rule routes through SQL compilation, which embeds names
    generated per build (see :func:`_placeholder_build_names`), so two
    identical pipelines would tokenize differently depending on what was
    built before them. The structural hash below compiles the expression only
    after those names are replaced.

    Per ADR-0010, data identity for any leaf reachable through
    ``ExprScalarUDF.computed_kwargs_expr`` flows into the outer expression's
    data slots (via the recursive HASHER tokenization of the enclosing
    expression), so this helper's job is structure: schemas, UDF function
    identity, cache class, and the expression's structural hash -- its SQL
    after :func:`_placeholder_build_names`, without the leaf data slots. The
    structural hash is what carries the relational ops between the leaves and
    the fit: two fits on different filters of one table share every leaf, so
    without it their predictions share a key.

    It is free of ``InMemoryTable`` data, including under a ``CachedNode``.
    It is not free of every leaf's identity: the structural SQL names each
    opaque node by a placeholder that folds in a ``Read``'s path, the full
    parent token of a ``CachedNode``, ``RemoteTable``, ``FlightExpr`` or
    ``FlightUDXF``, and a ``CacheTag``'s cache key. That identity also
    reaches the outer data slots, so it never substitutes for them.

    The structural hash compiles the model expression to SQL, so a model
    expression its backend cannot compile (``Table.sample`` with a seed on the
    default backend) raises here, at tokenize time, rather than at execution.

    Decomposition mirrors the legacy
    ``dask_normalize_expr._normalize_computed_kwargs_expr`` (deleted with the
    ``dask_normalize/`` package); ScalarUDF normalization recurses through
    this helper so the contract holds transitively across nested
    ``ExprScalarUDF`` steps.
    """
    from xorq.expr.relations import CachedNode, Read  # noqa: PLC0415
    from xorq.vendor.ibis.expr.operations import relations as _rel  # noqa: PLC0415
    from xorq.vendor.ibis.expr.operations.udf import AggUDF, ScalarUDF  # noqa: PLC0415
    from xorq.vendor.ibis.expr.types import Table  # noqa: PLC0415

    op = cke.op()
    mems = op.find(_rel.InMemoryTable)
    agg_udfs = op.find(AggUDF)
    scalar_udfs = op.find(ScalarUDF)
    reads = op.find(Read)
    cached = op.find(CachedNode)

    # Strip path identity from read_kwargs — the path's data identity lives
    # in the outer expression's data leaves, not here.
    _path_keys = ("hash_path", "read_path")
    read_structural = tuple(
        (
            r.schema,
            r.method_name,
            tuple((k, v) for k, v in r.read_kwargs if k not in _path_keys),
            r.normalize_method,
        )
        for r in reads
    )
    cke_structure = _placeholder_build_names(op)
    return (
        "normalize_computed_kwargs_expr",
        cke.schema() if isinstance(cke, Table) else cke.type(),
        tuple(m.schema for m in mems),
        agg_udfs,
        scalar_udfs,
        read_structural,
        tuple((c.schema, type(c.cache).__name__) for c in cached),
        _hash_expr_components(cke_structure.to_expr(), cke_structure)[0],
    )


def _normalize_scalar_udf_xorq(udf):
    """ScalarUDF normalizer that routes ``computed_kwargs_expr`` through
    :func:`_normalize_computed_kwargs_expr`.

    Dasher 0.1.0's rule returns the raw ``computed_kwargs_expr`` and lets
    recursion through the Expr rule normalize it via SQL, which embeds names
    generated per build (see :func:`_placeholder_build_names`).
    """
    typs = tuple(arg.dtype for arg in udf.args)
    computed_kwargs_expr = udf.__config__.get("computed_kwargs_expr")
    cke_token = (
        _normalize_computed_kwargs_expr(computed_kwargs_expr)
        if computed_kwargs_expr is not None
        else None
    )
    # volatility and post_process_fn change the result; each is appended only
    # when set to a non-default, so the hash of a UDF without it does not move
    # (cloudpickle.loads is make_pandas_expr_udf's default post_process_fn:
    # xorq.expr.udf.unwrap_model is bound to it. Compared here rather than
    # imported so the dasher does not import xorq.expr; if unwrap_model ever
    # stops being cloudpickle.loads, every ML UDF hash moves.)
    volatility = udf.__config__.get("volatility")
    post_process_fn = udf.__config__.get("post_process_fn", cloudpickle.loads)
    return (
        (
            "ibis.ScalarUDF",
            typs,
            udf.dtype,
            udf.__func__,
            cke_token,
        )
        + (() if volatility is None else (volatility,))
        + (() if post_process_fn is cloudpickle.loads else (post_process_fn,))
    )


def _normalize_expr_xorq(expr):
    """Deterministic Expr normalizer; replaces dasher's id()-based version.

    Memoized per outer call via :data:`_expr_normalize_memo` keyed by ``op``
    (the same underlying op tree always produces the same normalization).
    """
    op = expr.op()
    memo = _expr_normalize_memo.get()
    if memo is not None and op in memo:
        return memo[op]
    result = _normalize_expr_xorq_impl(expr, op)
    if memo is not None:
        memo[op] = result
    return result


def _collect_param_anchors(params: tuple[Node, ...]) -> tuple[str, ...]:
    """Return a stable tuple of per-parameter identity strings.

    Takes the op graph's NamedScalarParameter nodes in graph order and
    produces a content-stable anchor for each occurrence. These anchors are
    folded into the structural hash so that two same-dtype parameters produce
    distinct tokens even though their placeholders (typed NULLs) are identical
    in SQL.
    """
    return tuple(
        _stable_opaque_name("param", p.label, str(p.dtype), str(p.default))
        for p in params
    )


def _decompose_expr(
    expr: Expr, op: Node
) -> tuple[
    str,
    tuple[Read, ...],
    tuple[DatabaseTable, ...],
    tuple[AggUDF | ScalarUDF, ...],
    tuple[InMemoryTable, ...],
    tuple[str, ...],
    tuple[HashingTag, ...],
    tuple[TeeNode, ...],
    tuple[CacheTag, ...],
]:
    """Split an expression into structural SQL, data leaves, UDFs, and identity nodes.

    Returns ``(sql, reads, dts, udfs, mems, param_anchors, hashing_tags, tee_nodes, cache_tags)``
    where *reads*/*dts*/*mems* are the data-carrying leaf ops, *udfs* are
    structural code-identity ops, *param_anchors* are stable identity
    strings for each NamedScalarParameter in graph order, *hashing_tags*
    carry user-supplied metadata, and *tee_nodes* carry writer identity.
    """
    import xorq.expr.operations as xops  # noqa: PLC0415
    from xorq.common.utils.graph_utils import (  # noqa: PLC0415
        exclusively_pinned_leaves,
        replace_nodes,
        visit_order,
    )
    from xorq.expr.api import get_compiler, to_sql  # noqa: PLC0415
    from xorq.expr.relations import (  # noqa: PLC0415
        CachedNode,
        CacheTag,
        HashingTag,
        Read,
        TeeNode,
    )
    from xorq.vendor.ibis.expr.operations.relations import (  # noqa: PLC0415
        DatabaseTable,
        InMemoryTable,
    )
    from xorq.vendor.ibis.expr.operations.udf import AggUDF, ScalarUDF  # noqa: PLC0415

    # One walk, partitioned by type: the visit order does not depend on the
    # types asked for, so each partition is exactly what a separate
    # ``walk_nodes(typ, op)`` returns. Separate walks cost one full traversal
    # per type at every opaque level (each nested RemoteTable re-decomposes its
    # whole subtree), which dominated a warm run-cached hit. The walk descends
    # the same Any-typed boundaries as ``replace_nodes`` below, so leaves
    # reachable only through opaque sub-expressions still contribute their
    # data identity to the hash.
    nodes = visit_order(op)

    def of_type(typs):
        return tuple(n for n in nodes if isinstance(n, typs))

    compiler = get_compiler(expr)
    # Collect param anchors *before* replacement erases the identity.
    param_anchors = _collect_param_anchors(of_type(xops.NamedScalarParameter))
    # Use replace_nodes (not op.replace) so the opaque-placeholder rewrite
    # descends into Any-typed sub-expressions (RemoteTable.remote_expr,
    # CachedNode.parent, FlightExpr/UDXF.input_expr,
    # ExprScalarUDF.computed_kwargs_expr). Without this, inner opaque nodes
    # keep their gen_name()-randomized names and leak randomness into SQL.
    # The placeholders' parents are tokenized first, so that the rewrite
    # finds each one memoized instead of recursing down a deep chain.
    if any(isinstance(n, _placeholder_parent_types()) for n in nodes):
        _tokenize_parents_innermost_first(op)
    rewritten = replace_nodes(_xorq_opaque_to_placeholder, op)
    sql = str(to_sql(rewritten.to_expr().unbind(), compiler=compiler))
    reads = of_type(Read)
    dts = tuple(
        n for n in of_type(DatabaseTable) if not isinstance(n, (CachedNode, Read))
    )
    udfs = of_type((AggUDF, ScalarUDF))
    mems = of_type(InMemoryTable)
    hashing_tags = of_type(HashingTag)
    tee_nodes = of_type(TeeNode)
    # A pinned read (CacheTag) is a hash *leaf*: its identity is the cache key,
    # folded in _hash_expr_components via __dasher_tokenize__. Prune the leaves
    # that token already represents -- those exclusively under a pin -- from the
    # data/identity collections gathered above (see exclusively_pinned_leaves).
    cache_tags = of_type(CacheTag)
    if cache_tags:
        pinned_leaf_types = (
            Read,
            DatabaseTable,
            InMemoryTable,
            AggUDF,
            ScalarUDF,
            HashingTag,
            TeeNode,
        )
        pinned = exclusively_pinned_leaves(op, pinned_leaf_types)
        reads, dts, udfs, mems, hashing_tags, tee_nodes = (
            tuple(n for n in coll if n not in pinned)
            for coll in (reads, dts, udfs, mems, hashing_tags, tee_nodes)
        )
    return (
        sql,
        reads,
        dts,
        udfs,
        mems,
        param_anchors,
        hashing_tags,
        tee_nodes,
        cache_tags,
    )


def _hash_expr_components(expr: Expr, op: Node) -> tuple[str, list[SlotDict]]:
    from xorq.common.utils.dasher import HASHER, _current_hasher  # noqa: PLC0415

    (
        sql,
        reads,
        dts,
        udfs,
        mems,
        param_anchors,
        hashing_tags,
        tee_nodes,
        cache_tags,
    ) = _decompose_expr(expr, op)
    hasher = _current_hasher.get() or HASHER

    hash_args = ("ibis.Expr.structural", sql, udfs)
    if param_anchors:
        hash_args += (param_anchors,)
    if hashing_tags:
        # By design, a HashingTag tokenizes by (schema, metadata) only -- not its
        # parent (see HashingTag.__dasher_tokenize__). Graph position is already
        # captured by `sql` above, so dropping the parent here cannot collapse two
        # structurally-different exprs; it only means same-metadata tags at
        # different points contribute the same token, which is correct.
        hash_args += (tuple(hasher.tokenize(ht) for ht in hashing_tags),)
    if _include_tee_nodes.get() and tee_nodes:
        hash_args += (tuple(hasher.tokenize(tn) for tn in tee_nodes),)
    if cache_tags:
        # A pinned read contributes only its cache-key identity (base_path-
        # independent, source-free) via CacheTag.__dasher_tokenize__; its
        # subtree leaves were pruned in _decompose_expr.
        hash_args += (tuple(hasher.tokenize(ct) for ct in cache_tags),)
    structural_hash = hasher.tokenize(*hash_args)

    def _read_name(r: Read) -> str:
        # a label for the expr_metadata slot, not identity: computed after
        # structural_hash and feeds only `slots`
        read_kwargs = dict(r.read_kwargs)
        rp = read_kwargs.get("read_path")
        name = rp if rp is not None else read_kwargs.get("hash_path")
        if name is None:
            # path-less Read: no path to label it by
            return str(getattr(r, "method_name", "") or "")
        if isinstance(name, (list, tuple)):
            name = ", ".join(str(p) for p in name) if name else ""
        return str(name)

    labeled = itertools.chain(
        (("Read", _read_name(r), hasher.tokenize(r)) for r in reads),
        (("DatabaseTable", getattr(dt, "name", ""), hasher.tokenize(dt)) for dt in dts),
        (
            (
                "InMemoryTable",
                getattr(m, "name", ""),
                hasher.tokenize(normalize_inmemorytable_canonical(m)),
            )
            for m in mems
        ),
    )
    slots: list[SlotDict] = [
        {"index": idx, "kind": kind, "name": name, "hash": h}
        for idx, (kind, name, h) in enumerate(labeled)
    ]

    return structural_hash, slots


def _normalize_expr_xorq_impl(expr: Expr, op: Node) -> tuple[str, ...]:
    structural_hash, slots = _hash_expr_components(expr, op)
    slot_hashes = tuple(s["hash"] for s in slots)
    return ("ibis.Expr.v4", structural_hash, *slot_hashes)


def expr_metadata(expr: Expr) -> ExprMetadata:
    """Produce serializable metadata for cross-environment token recomputation.

    Returns a dict of the form::

        {
          "version": 4,
          "structural_hash": "<xxh128 hex>",
          "slots": [
              {"index": 0, "kind": "Read", "name": "...", "hash": "<xxh128 hex>"},
              ...
          ],
        }

    UDFs (``AggUDF``, ``ScalarUDF``), HashingTags (via ``__dasher_tokenize__``),
    and (when ``_include_tee_nodes`` is set) TeeNodes (via
    ``__dasher_tokenize__``, which delegates to each ``WriteThrough``'s own
    ``__dasher_tokenize__``) all contribute to ``structural_hash`` rather
    than appearing as separate slots.

    The expression token can be recomputed from this dict using
    :func:`~xorq.common.utils.dasher._recompute.compute_expr_token`, which
    only needs ``xxhash`` and ``struct`` — no xorq or ibis import required.
    """
    op = expr.op()
    structural_hash, slots = _hash_expr_components(expr, op)

    return {
        "version": 4,
        "structural_hash": structural_hash,
        "slots": slots,
    }


__all__ = [
    "_normalize_computed_kwargs_expr",
    "_normalize_expr_xorq",
    "_normalize_scalar_udf_xorq",
    "_parent_token",
    "_rename_unbound_xorq",
    "_stable_opaque_name",
    "_xorq_opaque_to_placeholder",
    "expr_metadata",
    "include_tee_nodes",
]
