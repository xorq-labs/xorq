from __future__ import annotations

import ast
import functools
import operator
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import pyarrow as pa
import toolz

from xorq.backends.xorq_datafusion import connect as xo_connect
from xorq.common.exceptions import IntegrityError
from xorq.common.utils.rbr_utils import (
    copy_rbr_batches,
    instrument_reader,
)
from xorq.expr.enums import Traversal
from xorq.expr.transform import Replacer, TransformPass
from xorq.vendor import ibis
from xorq.vendor.ibis import Expr, Schema
from xorq.vendor.ibis.backends import BaseBackend
from xorq.vendor.ibis.common.collections import (
    FrozenDict,
    FrozenOrderedDict,
)
from xorq.vendor.ibis.expr import operations as ops
from xorq.vendor.ibis.expr.decompile import define, translate
from xorq.vendor.ibis.expr.decompile import table as decompile_table
from xorq.vendor.ibis.expr.format import fmt, render_schema
from xorq.vendor.ibis.expr.operations import Node
from xorq.writes import DrainingIterator, WriteThrough


if TYPE_CHECKING:
    # A module-level import would be circular (remote_table_exec imports from
    # here); only annotations need it, and `from __future__ import annotations`
    # defers those to strings.
    from xorq.expr.remote_table_exec import RemoteTableScope


def replace_cache_table(node: Node, kwargs: dict[str, Any] | None) -> Node:
    if kwargs:
        node = node.__recreate__(kwargs)
    while isinstance(node, CachedNode):
        node = node.parent.op()
    return node


def recursive_update(obj, replacements):
    if isinstance(obj, Node):
        if obj in replacements:
            return replacements[obj]
        else:
            return obj.__recreate__(
                {
                    name: recursive_update(arg, replacements)
                    for name, arg in zip(obj.argnames, obj.args)
                }
            )
    elif isinstance(obj, (tuple, list)):
        return tuple(recursive_update(o, replacements) for o in obj)
    elif isinstance(obj, dict):
        return {
            recursive_update(k, replacements): recursive_update(v, replacements)
            for k, v in obj.items()
        }
    else:
        return obj


def replace_source_factory(source: Any):
    def replace_source(node, _, **kwargs):
        if "source" in kwargs:
            kwargs["source"] = source
        return node.__recreate__(kwargs)

    return replace_source


class Tag(ops.Relation):
    schema: Schema
    parent: ops.Relation
    metadata: FrozenOrderedDict = FrozenOrderedDict()
    values = FrozenDict()

    @property
    def tag(self) -> str | None:
        return self.metadata.get("tag")


class HashingTag(Tag):
    """A Tag subclass whose metadata contributes to the content hash.

    Unlike Tag (which is stripped before hashing), HashingTag is preserved
    during hash computation so expressions with different HashingTag metadata
    produce distinct hashes.
    """

    def __dasher_tokenize__(self) -> tuple:
        return ("hashing-tag", self.schema, self.metadata)


class TeeNode(ops.Relation):
    """A transparent pass-through that hands its stream to a WriteThrough.

    Schema and rows equal the parent's. The cache hash
    (``expr.ls.tokenized``) strips the node so ``expr.tee(s)`` caches
    identically to ``expr``. The build hash (``get_expr_hash``) includes
    the writer identity so different writers produce different build artifacts.

    When ``drain`` is True (the default), early termination by downstream
    causes the remaining batches to be consumed through the writer in a
    background thread so the write completes. Pass ``drain=False`` to let a
    downstream early-stop (``LIMIT``/``head``) abort the write instead.
    """

    schema: Schema
    parent: ops.Relation
    writer: WriteThrough
    drain: bool = True
    values = FrozenDict()

    def __init__(
        self,
        schema: Schema,
        parent: ops.Relation,
        writer: WriteThrough,
        drain: bool = True,
    ) -> None:
        if schema != parent.schema:
            raise IntegrityError(
                f"TeeNode schema {schema} does not match parent schema "
                f"{parent.schema}; a TeeNode is a transparent pass-through."
            )
        super().__init__(schema=schema, parent=parent, writer=writer, drain=drain)

    def __dasher_tokenize__(self) -> tuple:
        return ("tee-node", self.schema, self.writer)


class DatabaseTableView(ops.DatabaseTable):
    pass


class PyIcebergTable(ops.DatabaseTable):
    """A table that is bound to a PyIceberg backend."""

    snapshot_id: int | None = None


def snapshot_pin(op: ops.Node) -> int | None:
    """The snapshot id ``op`` reads, or ``None`` when its read is not pinned."""
    match op:
        case PyIcebergTable(snapshot_id=int() as snapshot_id):
            return snapshot_id
        case _:
            return None


class CachedNode(DatabaseTableView):
    parent: Any = None
    cache: Any = None
    # The expression the cache is keyed on when ``parent`` computes the same
    # rows another way: fusing catalog sources rewrites ``parent`` and keeps
    # the unfused one here, so a fused run writes under the key an unfused
    # run, ``pin`` and ``exists`` look for. None keys ``parent``.
    keyed_on: Any = None

    @property
    def key_parent(self) -> Any:
        """The expression this node's cache key is computed on."""
        return self.parent if self.keyed_on is None else self.keyed_on


class CacheTag(Tag):
    """A pinned (frozen) cache: a transparent read of the cache location that
    carries the information needed to reconstruct the original ``CachedNode``.

    ``parent`` is the direct read of the cache file/table (what ``cache.get``
    returns), so a pinned expression reads the materialized artifact directly
    and never re-derives the upstream computation. ``cache`` is inert
    reconstruction payload; ``unpin_cache`` reads ``uncached``/``cache`` back
    to rebuild the ``CachedNode``.

    Hash identity -- a pinned read is a build-hash *leaf*: its identity is the
    cache key (``parent``'s table name), folded in via ``__dasher_tokenize__``.
    The cache key already encodes the upstream computation (ADR-0015), and it is
    independent of where the artifact physically lives, so a pin hashes the same
    wherever its cache dir is relocated to (portability) and without the original
    sources still existing (self-containment). Crucially, the build-hash machinery
    must NOT descend ``parent`` (its ``hash_path`` is an absolute, base_path-
    dependent path) or ``uncached`` (the discarded upstream, whose source leaves
    would be stat'd) when hashing a pin -- ``_decompose_expr`` treats the whole
    ``CacheTag`` as a leaf for exactly this reason. ``uncached`` is still
    *descended for source normalization and serialization* (see
    ``gen_children_of``); only the hash treats the tag as a leaf.

    Pinning is a freeze-time operation and is deliberately *not*
    cache-hash-neutral: a pinned expression keys differently from its unpinned
    form (cache-key identity vs. the full upstream computation).
    """

    uncached: Any = None
    cache: Any = None

    def __init__(
        self,
        schema: Schema,
        parent: ops.Relation,
        uncached: Any,
        cache: Any = None,
        metadata: FrozenOrderedDict | None = None,
    ) -> None:
        if metadata is None:
            metadata = FrozenOrderedDict()
        # ``uncached`` is Any but is unconditionally descended via ``to_node``
        # (gen_children_of/replace_nodes), so require an Expr or Node -- ``None``
        # or a swapped upstream builds an untraversable tag.
        if not isinstance(uncached, (Expr, Node)):
            raise IntegrityError(
                "CacheTag.uncached must be an Expr or Node, got "
                f"{type(uncached).__name__}"
            )
        super().__init__(
            schema=schema,
            parent=parent,
            uncached=uncached,
            cache=cache,
            metadata=metadata,
        )

    def __dasher_tokenize__(self) -> tuple:
        # Build/cache identity of a pinned read is its cache KEY (the frozen
        # read's table name) -- base_path-independent and computable without the
        # upstream source. Deliberately omits ``uncached``'s structure and the
        # read's absolute path; see the class docstring and ``_decompose_expr``,
        # which prunes the tag's subtree so these tokens are the only thing a
        # ``CacheTag`` contributes to the hash.
        return ("cache-tag", *cache_tag_identity_parts(self))


def cache_tag_identity_parts(node: CacheTag) -> tuple:
    """The fields that define a pinned read's identity: ``(schema, cache key)``.

    Single source of truth for *which* fields identify a ``CacheTag``, shared by
    the two layers that must agree: ``__dasher_tokenize__`` (hash component) and
    the ``_xorq_opaque_to_placeholder`` SQL placeholder. Returns only the shared
    parts, not a formatted name -- each consumer adds its own envelope (tokenize
    tuple vs. ``_stable_opaque_name`` prefix), so adding a field here updates
    both without changing either's output format. ``parent.name`` is the cache key.
    """
    return (node.schema, node.parent.name)


def cache_keyed_expr(parent: Expr) -> Expr:
    """The expr a cache is keyed on for ``parent``.

    A cross-engine cache's parent is a ``RemoteTable``; the cache key is keyed
    on its ``remote_expr`` (the ``RemoteTable.name`` is stripped, see ADR-0015).
    Otherwise the parent is keyed directly. Single source of truth for this
    unwrap rule, shared by the ``ls.uncached_one`` accessor, pinning, and pin
    relocation so the three sites cannot drift.
    """
    from xorq.common.utils.graph_utils import to_node  # noqa: PLC0415

    parent_op = to_node(parent)
    return parent_op.remote_expr if isinstance(parent_op, RemoteTable) else parent


def key_form(expr: Expr) -> Expr:
    """*expr* with each fused cache put back to the expression it is keyed on.

    A key computed over an expression holding a fused cache folds in that
    cache's fused parent, so a cache placed on a fused expression would key
    apart from the same cache placed on the unfused one. Catalog boundaries
    fused away outside any cache leave no unfused form to restore.
    """
    from xorq.common.utils.graph_utils import (  # noqa: PLC0415
        replace_nodes,
        walk_nodes,
    )

    if not any(node.keyed_on is not None for node in walk_nodes(CachedNode, expr)):
        return expr

    def replacer(node, kwargs):
        if kwargs:
            node = node.__recreate__(kwargs)
        match node:
            case CachedNode(keyed_on=keyed_on) if keyed_on is not None:
                return node.copy(parent=keyed_on, keyed_on=None)
            case _:
                return node

    return replace_nodes(replacer, expr).to_expr()


def _cached_node_materialized(node: CachedNode) -> bool:
    """Whether ``node``'s cache is already populated.

    Uses the same key derivation (``cache_keyed_expr`` + ``calc_key``/
    ``key_exists``) as ``_cached_node_to_cache_tag`` so the pre-pin
    materialization check and the pin itself agree on cache identity.
    """
    cache = node.cache
    return cache.key_exists(cache.calc_key(cache_keyed_expr(node.key_parent)))


def _cached_node_to_cache_tag(node: CachedNode) -> CacheTag:
    cache = node.cache
    # compute the cache key once: cache.exists + cache.get would each recompute
    # it (calc_key) and stat the artifact separately.
    key = cache.calc_key(cache_keyed_expr(node.key_parent))
    if not cache.key_exists(key):
        raise IntegrityError(
            "cannot pin an unmaterialized cache; execute the expression "
            "(or call .cache().execute()) to populate the cache first"
        )
    return CacheTag(
        schema=node.schema,
        parent=cache.storage.get(key, schema=node.schema),
        # the expression the key was computed on, so an unpinned cache keys
        # as the pinned one did
        uncached=node.key_parent,
        cache=cache,
    )


def relocate_cache(cache: Any, base_path: Path) -> Any:
    """Re-point a parquet cache's storage at a new ``base_path``.

    Single source of truth for the storage re-pointing, shared by
    ``relocate_cache_tag`` (pinned reads) and ``replace_base_path`` (live
    ``CachedNode``s) so the two relocation sites cannot drift.
    """
    from attr import evolve  # noqa: PLC0415

    # only parquet storages have a base_path; on a SourceStorage evolve would
    # raise an opaque TypeError, and the signature is Any -- fail explicitly.
    if not hasattr(cache.storage, "base_path"):
        raise IntegrityError(
            "relocate_cache requires a parquet-backed cache, got "
            f"{type(cache.storage).__name__}"
        )
    return evolve(cache, storage=evolve(cache.storage, base_path=base_path))


def relocate_cache_tag(node: CacheTag, base_path: Path) -> CacheTag:
    """Re-point a pinned cache's frozen read at a new ``base_path``.

    Only the directory the read resolves to changes; the read's table name *is*
    its cache key, so it is preserved verbatim (re-deriving the key from a
    round-tripped ``uncached`` could drift). A pinned read stays a read -- this
    does not re-materialize or re-validate; if the artifact is absent at the new
    location, execution fails like any other missing read.

    When the parent read has a ``read_path`` (bundled into the build by
    ``--relocate-reads``), the read is self-contained and resolves from the
    build directory, so ``base_path`` relocation is skipped for the parent.
    The cache object is still relocated (for unpin round-trips).
    """
    from xorq.common.utils.graph_utils import to_node  # noqa: PLC0415

    new_cache = relocate_cache(node.cache, base_path)
    parent_kw = dict(to_node(node.parent).read_kwargs)
    if "read_path" in parent_kw:
        return CacheTag(
            schema=node.schema,
            parent=node.parent,
            uncached=node.uncached,
            cache=new_cache,
        )
    key = to_node(node.parent).name
    return CacheTag(
        schema=node.schema,
        parent=new_cache.storage.get(key, schema=node.schema),
        uncached=node.uncached,
        cache=new_cache,
    )


def make_cached_node(schema: Schema, parent: Expr, cache: Any) -> CachedNode:
    """Build a ``CachedNode`` from its essential parts.

    Single source of truth for the node's invariant fields -- the placeholder
    name and the ``source`` derived from the cache storage -- shared by
    ``Expr.cache`` and ``unpin_cache`` so the two construction sites cannot
    drift.
    """
    from xorq.vendor.ibis.expr.types.relations import (  # noqa: PLC0415
        CACHED_NODE_NAME_PLACEHOLDER,
    )

    return CachedNode(
        name=CACHED_NODE_NAME_PLACEHOLDER,
        schema=schema,
        parent=parent,
        source=cache.storage.source,
        cache=cache,
    )


def _cache_tag_to_cached_node(node: CacheTag) -> CachedNode:
    return make_cached_node(node.schema, node.uncached, node.cache)


def _replace_op_type(
    expr: Expr, op_type: type[Node], transform: Callable[[Node], Node]
) -> Expr:
    """Rewrite every ``op_type`` node in *expr* via *transform*, descending into
    opaque sub-expressions. *transform* maps a node of ``op_type`` to its
    replacement.
    """
    from xorq.common.utils.graph_utils import replace_nodes  # noqa: PLC0415

    def replacer(node, kwargs):
        if kwargs:
            node = node.__recreate__(kwargs)
        if isinstance(node, op_type):
            node = transform(node)
        return node

    return replace_nodes(replacer, expr).to_expr()


def pin_cache(expr: Expr, ensure_materialized: bool = False) -> Expr:
    """Freeze every ``CachedNode`` into a ``CacheTag`` reading its cache location.

    Each cache must already be materialized; the resulting expression reads the
    cached artifacts directly without re-deriving them. Inverse of
    :func:`unpin_cache`.

    When ``ensure_materialized`` is set, every cache that is not yet populated is
    materialized before freezing -- already-materialized caches are skipped, and
    operations downstream of the caches are never run. ``cached_nodes`` is
    outermost-first, so executing an outer cold cache cascades through and warms
    its nested caches; the per-node check then skips them. The result is one
    ``head(0)`` execute per independent cold subtree, and -- because every cache
    is checked -- a cache that went cold independently of its outer (TTL expiry,
    eviction) is still re-materialized rather than silently skipped.

    The materializing execute is wrapped in ``head(0)``: cache population is a
    side effect of the execute pass (the full parent is written to storage
    independent of any row limit, which applies only on read-back), so
    requesting zero rows back fully writes the cache without pulling its
    contents into client memory.
    """
    if ensure_materialized:
        for node in expr.ls.cached_nodes:
            if not _cached_node_materialized(node):
                node.to_expr().head(0).execute()

    return _replace_op_type(expr, CachedNode, _cached_node_to_cache_tag)


def unpin_cache(expr: Expr) -> Expr:
    """Rebuild every ``CacheTag`` back into its original ``CachedNode``.

    Inverse of :func:`pin_cache` up to fusing: a pinned cache keeps the
    expression its key was computed on, so a cache pinned from a fused
    expression comes back as its unfused form, keyed as before. Fuse the
    result (``.ls.fused``) to compute it fused again.
    """
    return _replace_op_type(expr, CacheTag, _cache_tag_to_cached_node)


gen_name_namespace = "rbr-placeholder"
gen_name = toolz.compose(
    # some engines simply truncate long names
    operator.itemgetter(slice(0, 35)),
    functools.partial(ibis.util.gen_name, gen_name_namespace),
)


class RemoteTable(DatabaseTableView):
    remote_expr: Expr

    @classmethod
    def from_expr(cls, con, expr, name=None):
        name = name or gen_name()
        return cls(
            name=name,
            schema=expr.schema(),
            source=con,
            remote_expr=expr,
        )


def into_backend(expr, con, name=None):
    return RemoteTable.from_expr(con=con, expr=expr, name=name).to_expr()


class FlightExpr(DatabaseTableView):
    input_expr: Expr = None
    unbound_expr: Expr = None
    make_server: Callable = None
    make_connection: Callable = None
    do_instrument_reader: bool = False

    @classmethod
    def validate_schema(cls, input_expr, unbound_expr):
        from xorq.common.utils.graph_utils import walk_nodes  # noqa: PLC0415

        (dt, *rest) = walk_nodes(ops.UnboundTable, unbound_expr)
        if rest or not isinstance(dt, ops.UnboundTable):
            raise ValueError("unbound_expr must contain exactly one UnboundTable")
        if dt.schema != input_expr.schema():
            raise ValueError(
                "Schema of unbound_expr does not match schema of input_expr"
            )

    @classmethod
    def from_exprs(
        cls,
        input_expr,
        unbound_expr,
        make_server=None,
        make_connection=None,
        name=None,
        **kwargs,
    ):
        from xorq.flight import FlightServer  # noqa: PLC0415

        def roundtrip_cloudpickle(obj):
            import cloudpickle  # noqa: PLC0415

            return cloudpickle.loads(cloudpickle.dumps(obj))

        cls.validate_schema(input_expr, unbound_expr)
        return cls(
            name=name or gen_name(),
            schema=unbound_expr.schema(),
            source=input_expr._find_backend(),
            input_expr=input_expr,
            unbound_expr=roundtrip_cloudpickle(unbound_expr),
            make_server=make_server or FlightServer,
            make_connection=make_connection or xo_connect,
            **kwargs,
        )

    def to_rbr(self, do_instrument_reader=None):
        from xorq.flight.action import AddExchangeAction  # noqa: PLC0415
        from xorq.flight.exchanger import (  # noqa: PLC0415
            UnboundExprExchanger,
        )

        if do_instrument_reader is None:
            do_instrument_reader = self.do_instrument_reader

        def inner(flight_exchange):
            rbr_in = flight_exchange.input_expr.to_pyarrow_batches()
            if do_instrument_reader:
                rbr_in = instrument_reader(rbr_in, "input: ")
            with flight_exchange.make_server() as server:
                client = server.client
                unbound_expr_exchanger = UnboundExprExchanger(
                    flight_exchange.unbound_expr
                )
                client.do_action(
                    AddExchangeAction.name,
                    unbound_expr_exchanger,
                    options=client._options,
                )
                (fut, rbr_out) = client.do_exchange_batches(
                    unbound_expr_exchanger.command, rbr_in
                )
                if do_instrument_reader:
                    rbr_out = instrument_reader(rbr_out, "output: ")

                # HAK: account for https://github.com/apache/arrow-rs/issues/6471
                rbr_out = copy_rbr_batches(rbr_out)
                yield from rbr_out

        gen = inner(self)
        schema = self.schema.to_pyarrow()
        return pa.RecordBatchReader.from_batches(schema, gen)

    def serve(self, make_server=None, **kwargs):
        return flight_serve_unbound(
            self.unbound_expr, make_server=make_server, **kwargs
        )


def flight_serve(
    expr,
    make_server=None,
    **kwargs,
):
    return flight_serve_unbound(expr.unbind(), make_server=make_server, **kwargs)


def flight_serve_unbound(
    unbound_expr,
    make_server=None,
    **kwargs,
):
    from xorq.flight import FlightServer  # noqa: PLC0415
    from xorq.flight.exchanger import (  # noqa: PLC0415
        UnboundExprExchanger,
    )

    @toolz.curry
    def do_exchange(server, command, expr):
        (_, rbr_out) = server.client.do_exchange(command, expr)
        return rbr_out

    unbound_expr_exchanger = UnboundExprExchanger(unbound_expr)
    server = (make_server or FlightServer)(**kwargs)
    server.exchangers += (unbound_expr_exchanger,)
    server.serve()
    return server, do_exchange(server, unbound_expr_exchanger.command)


@toolz.curry
def flight_expr(
    expr,
    unbound_expr,
    name=None,
    make_server=None,
    make_connection=None,
    inner_name=None,
    con=None,
    **kwargs,
):
    return (
        FlightExpr.from_exprs(
            expr,
            unbound_expr,
            make_server=make_server,
            make_connection=make_connection,
            name=inner_name,
            **kwargs,
        )
        .to_expr()
        .into_backend(con=con or expr._find_backend(), name=name)
    )


class FlightUDXF(DatabaseTableView):
    input_expr: Expr = None
    # FIXME: fix circular import issue so we can possibly pass an instance of AbstractExchanger
    udxf: type = None
    make_server: Callable = None
    make_connection: Callable = None
    do_instrument_reader: bool = False

    @classmethod
    def validate_schema(cls, input_expr, udxf):
        if not udxf.schema_in_condition(input_expr.schema()):
            schema_in_required = getattr(udxf, "schema_in_required", None)
            raise ValueError(
                "Schema validation failed"
                if schema_in_required is None
                else f"Schema validation failed, expected: {schema_in_required} found: {input_expr.schema()}"
            )
        schema_out = udxf.calc_schema_out(input_expr.schema())
        return schema_out

    @classmethod
    def from_expr(
        cls,
        input_expr,
        udxf,
        make_server=None,
        make_connection=None,
        name=None,
        **kwargs,
    ):
        from xorq.common.utils.tls_utils import TLSKwargs  # noqa: PLC0415
        from xorq.flight import FlightServer  # noqa: PLC0415

        def make_mtls_server():
            tls_kwargs = TLSKwargs.from_common_name(verify_client=True)
            return FlightServer(verify_client=True, **tls_kwargs.server_kwargs)

        # FIXME do we need make_connection

        schema = cls.validate_schema(input_expr, udxf)
        return cls(
            name=name or gen_name(),
            schema=schema,
            source=input_expr._find_backend(),
            input_expr=input_expr,
            udxf=udxf,
            make_server=make_server or make_mtls_server,
            make_connection=make_connection or xo_connect,
            **kwargs,
        )

    def to_rbr(self, do_instrument_reader=None):
        from xorq.flight.action import AddExchangeAction  # noqa: PLC0415

        if do_instrument_reader is None:
            do_instrument_reader = self.do_instrument_reader

        def inner(flight_udxf):
            rbr_in = flight_udxf.input_expr.to_pyarrow_batches()
            if do_instrument_reader:
                rbr_in = instrument_reader(rbr_in, "input: ")
            with flight_udxf.make_server() as server:
                client = server.client
                if not getattr(self.udxf, "_xorq_server_has_command", False):
                    client.do_action(
                        AddExchangeAction.name,
                        self.udxf,
                        options=client._options,
                    )
                (fut, rbr_out) = client.do_exchange_batches(self.udxf.command, rbr_in)
                if do_instrument_reader:
                    rbr_out = instrument_reader(rbr_out, "output: ")
                # HAK: account for https://github.com/apache/arrow-rs/issues/6471
                rbr_out = copy_rbr_batches(rbr_out)
                yield from rbr_out

        gen = inner(self)
        schema = self.schema.to_pyarrow()
        return pa.RecordBatchReader.from_batches(schema, gen)


@toolz.curry
def flight_udxf(
    expr,
    process_df,
    maybe_schema_in,
    maybe_schema_out,
    name=None,
    make_server=None,
    make_connection=None,
    con=None,
    inner_name=None,
    make_udxf_kwargs=(),
    **kwargs,
):
    """
    Create a User-Defined Exchange Function (UDXF) that executes a pandas DataFrame
    transformation via Apache Arrow Flight protocol.

    This function wraps a pandas-based data processing function in an Arrow Flight
    ephemeral server, enabling distributed execution of custom user-defined functions.
    The function creates a FlightUDXF operation that can be integrated into xorq
    expression pipelines for scalable data processing.

    Parameters
    ----------
    expr : Expr
        The input Ibis expression that provides data to the UDXF. This expression's
        output will be streamed to the Flight server for processing.

    process_df : callable
        A function that takes a pandas DataFrame as input and returns a transformed
        pandas DataFrame. This function defines the core transformation logic that
        will be executed on the Flight server. The function signature should be:
        `process_df(df: pd.DataFrame) -> pd.DataFrame`

    maybe_schema_in : Schema or callable
        Input schema specification. Can be either:
        - A pyarrow Schema object defining the expected input schema
        - A callable that validates the input schema and returns True/False
        Used to validate that the input expression's schema matches expectations.

    maybe_schema_out : Schema or callable
        Output schema specification. Can be either:
        - A pyarrow Schema object defining the expected output schema
        - A callable that computes the output schema from the input schema
        Used to determine the schema of the transformed data.

    name : str, optional
        Name for the resulting table in the target backend. If not provided,
        a unique name will be generated automatically.

    make_server : callable, optional
        Factory function for creating the Arrow Flight server. Defaults to
        creating an mTLS-enabled FlightServer with client verification.
        The function should return a FlightServer instance.

    make_connection : callable, optional
        Factory function for creating connections to backends. Defaults to
        `xo.connect`. Used for establishing connections during Flight operations.

    con : Backend, optional
        Target backend connection where the result will be materialized.
        If not provided, uses the backend from the input expression.

    inner_name : str, optional
        Internal name for the FlightUDXF operation. If not provided,
        a unique name will be generated.

    make_udxf_kwargs : tuple, optional
        Additional keyword arguments to pass to the UDXF creation process.
        Should be a tuple of (key, value) pairs that will be converted to
        a dictionary and passed to `make_udxf`.

    **kwargs : dict
        Additional keyword arguments passed to the FlightUDXF constructor.

    Returns
    -------
    Expr
        A Xorq expression representing the transformed data. This expression
        can be further chained with other operations or executed to materialize
        the results.

    Examples
    --------
    Basic sentiment analysis:

    >>> import pandas as pd
    >>> import xorq.api as xo
    >>> from xorq.common.utils.toolz_utils import curry
    >>>
    >>> @curry
    >>> def add_sentiment(df: pd.DataFrame, input_col, output_col):
    ...     # Simplified sentiment analysis
    ...     sentiments = df[input_col].apply(lambda x: "POSITIVE" if "good" in x.lower() else "NEGATIVE")
    ...     return df.assign(**{output_col: sentiments})
    >>>
    >>> # Define schemas
    >>> schema_in = xo.schema({"text": "string"})
    >>> schema_out = xo.schema({"text": "string", "sentiment": "string"})
    >>>
    >>> # Create the UDXF
    >>> sentiment_udxf = xo.expr.relations.flight_udxf(
    ...     process_df=add_sentiment(input_col="text", output_col="sentiment"),
    ...     maybe_schema_in=schema_in,
    ...     maybe_schema_out=schema_out,
    ...     name="SentimentAnalyzer"
    ... )
    >>>
    >>> # Apply to data
    >>> data = xo.memtable({"text": ["This is good", "This is bad"]})
    >>> result = data.pipe(sentiment_udxf).execute()

    Data fetching and processing:

    >>> @curry
    >>> def fetch_external_data(df, api_endpoint):
    ...     # Fetch additional data for each row
    ...     results = []
    ...     for _, row in df.iterrows():
    ...         # Simulate API call
    ...         enriched_data = {"id": row["id"], "enriched": f"data_for_{row['id']}"}
    ...         results.append(enriched_data)
    ...     return pd.DataFrame(results)
    >>>
    >>> fetch_udxf = xo.expr.relations.flight_udxf(
    ...     process_df=fetch_external_data(api_endpoint="https://api.example.com"),
    ...     maybe_schema_in=xo.schema({"id": "int64"}).to_pyarrow(),
    ...     maybe_schema_out=xo.schema({"id": "int64", "enriched": "string"}).to_pyarrow(),
    ...     name="DataEnricher"
    ... ) # quartodoc: +SKIP

    Notes
    -----
    - The function uses Apache Arrow Flight for efficient data transfer between
      the client and server processes
    - By default, the Flight server uses mTLS (mutual TLS) for secure communication
    - The process_df function is executed in a separate process/server, enabling
      distributed processing and isolation
    - Schema validation ensures type safety and prevents runtime errors
    - The function is curried using toolz.curry, allowing partial application
    """

    from xorq.flight.exchanger import make_udxf  # noqa: PLC0415

    udxf = make_udxf(
        process_df,
        maybe_schema_in,
        maybe_schema_out,
        **dict(make_udxf_kwargs),
    )
    return (
        FlightUDXF.from_expr(
            input_expr=expr,
            udxf=udxf,
            make_server=make_server,
            make_connection=make_connection,
            name=inner_name,
            **kwargs,
        )
        .to_expr()
        .into_backend(con=con or expr._find_backend(), name=name)
    )


def conform_to_schema(table, schema):
    """Cast the columns whose type differs from ``schema``'s.

    A read records the schema its inference saw, which can be wider than what
    the engine registers (a ``large_string`` column reads back as ``string``).
    Executing in the recorded schema keeps set operations and streamed batches
    consistent with ``.schema()``. A table whose columns differ by name is
    returned as is.
    """
    actual = table.schema()
    if actual == schema or tuple(actual.names) != tuple(schema.names):
        return table
    return table.cast(
        {name: dtype for name, dtype in schema.items() if actual[name] != dtype}
    )


class Read(ops.DatabaseTable):
    method_name: str = None
    read_kwargs: Any = ()
    normalize_method: Callable = None

    def make_dt(self):
        from xorq.common.constants import READ_EXCLUDE_KEYS  # noqa: PLC0415

        method = getattr(self.source, self.method_name)
        args = tuple(v for k, v in self.read_kwargs if k == "hash_path")
        kwargs = {k: v for k, v in self.read_kwargs if k not in READ_EXCLUDE_KEYS}
        return conform_to_schema(method(*args, **kwargs), self.schema).op()

    def make_unbound_dt(self):
        return ops.UnboundTable(
            name=self.name,
            schema=self.schema,
        )


# Backends whose single, non-re-entrant connection deadlocks the streaming tee
# transport (it pulls the parent reader while that connection serves the outer
# query). See ADR-0014.
_NON_REENTRANT_TEE_BACKENDS = frozenset({"duckdb"})


def _make_tee_replacer(scope: RemoteTableScope) -> Replacer:
    """Build the per-node replacer that turns each surviving `TeeNode` into a
    backend table fed by the writer's ``write_through(batches)`` generator,
    adopting every resource it materializes into the caller-owned ``scope``.

    The writer wraps the parent's batch stream: it pulls, writes as a side
    effect, and yields each batch onward. Runs after cache resolution, so a
    downstream cache hit prunes the `TeeNode` before this pass sees it and the
    write never fires.

    ``scope`` owns everything this pass materializes -- upstream readers, the
    pass-through tables registered on each parent backend, and the write-through
    ``DrainingIterator`` drains -- so a failure in a *later* pass still tears
    them down. The replacer never closes ``scope``; teardown stays with the
    caller (``_transform_expr``) that created it.
    """
    from xorq.common.utils.caching_utils import find_backend  # noqa: PLC0415

    def replacer(node, kwargs):
        if not isinstance(node, TeeNode):
            return node.__recreate__(kwargs) if kwargs else node
        if kwargs:
            node = node.__recreate__(kwargs)
        parent_expr = node.parent.to_expr()
        con, _ = find_backend(node.parent, use_default=True)
        if con.name in _NON_REENTRANT_TEE_BACKENDS:
            warnings.warn(
                f"tee() on a {con.name!r} backend is likely to deadlock: the "
                "streaming write pulls the parent reader on the same single "
                "connection that serves the outer query. Phase 1 targets "
                "engines that allow concurrent reader pulls (e.g. datafusion). "
                "See ADR-0014.",
                stacklevel=2,
            )
        # adopt the reader (it holds a live backend cursor): a later-pass failure
        # would otherwise leak it before the stream is consumed.
        reader = scope.adopt_reader(parent_expr.to_pyarrow_batches())
        write_iter = node.writer.write_through(reader)
        if node.drain:
            write_iter = DrainingIterator(write_iter)
            scope.adopt_drain(write_iter)
        wrapped = pa.RecordBatchReader.from_batches(
            reader.schema,
            write_iter,
        )
        table_name = gen_name()
        # adopt before registering: a partial read_record_batches failure can't
        # strand the placeholder (drop_placeholder no-ops if it never landed).
        scope.adopt_table(con, table_name)
        table = con.read_record_batches(wrapped, table_name=table_name)
        return table.op()

    return replacer


# BOUNDARY: this replacer has side effects (registers pass-through tables, starts
# writers), so it must fire only at *this* execution boundary -- see Traversal.
# Runs after cache: a cache hit prunes the TeeNode before its write fires.
TEE_PASS = TransformPass(
    name="tee",
    traversal=Traversal.BOUNDARY,
    build=lambda expr, ctx: _make_tee_replacer(ctx.scope),
    produces_resources=True,
    after=("cache",),
)


def render_backend(con: BaseBackend) -> str:
    return f"{con.name}-{id(con)}"


def get_cache_params(cache):
    from xorq.caching import (  # noqa: PLC0415
        ParquetCache,
        ParquetSnapshotCache,
        SourceCache,
        SourceSnapshotCache,
    )

    cache_repr = None, None
    match cache:
        case ParquetCache():
            cache_repr = "modification_time", True
        case ParquetSnapshotCache():
            cache_repr = "snapshot", True
        case SourceCache():
            cache_repr = "modification_time", False
        case SourceSnapshotCache():
            cache_repr = "snapshot", False
    return cache_repr + (render_backend(cache.storage.source),)


def _fmt_cache_like(op: Node, schema: Schema, parent: str, cache: Any) -> str:
    strategy, parquet, backend = get_cache_params(cache)
    name = f"{op.__class__.__name__}[{parent}, strategy={strategy}, parquet={parquet}, source={backend}]\n"
    return name + render_schema(schema, 1)


@fmt.register(CachedNode)
def _fmt_cache_node(
    op: CachedNode,
    schema: Schema,
    parent: str,
    source: Any,
    cache: Any,
    **kwargs: Any,
) -> str:
    return _fmt_cache_like(op, schema, parent, cache)


@fmt.register(CacheTag)
def _fmt_cache_tag(
    op: CacheTag,
    schema: Schema,
    parent: str,
    cache: Any,
    **kwargs: Any,
) -> str:
    # ``CacheTag`` reuses the ``CachedNode`` rendering (frozen read + cache
    # params only). A dedicated handler is still needed because the generic
    # relation formatter chokes on ``uncached`` (an Ibis Expr) via its ``if v``
    # truthiness check. ``parent`` is already the rendered read ref.
    return _fmt_cache_like(op, schema, parent, cache)


@fmt.register(RemoteTable)
def _fmt_remote_table(op, name, remote_expr, **kwargs):
    name = f"{op.__class__.__name__}[{remote_expr}, name={name}]\n"
    return name + render_schema(op.schema, 1)


@fmt.register(Read)
def _fmt_read(op, name, method_name, source, **kwargs):
    backend = render_backend(source)
    name = f"{op.__class__.__name__}[name={name}, method_name={method_name}, source={backend}]\n"
    return name + render_schema(op.schema, 1)


def _decompile_backend(con: BaseBackend) -> str:
    return (
        "xo.connect()" if con.name == "xorq_datafusion" else f"xo.{con.name}.connect()"
    )


def _decompile_schema(schema: Schema) -> str:
    return f"ibis.schema({dict(zip(schema.names, map(str, schema.types)))})"


@translate.register(RemoteTable)
def _decompile_remote_table(
    op: RemoteTable, remote_expr: str, source: BaseBackend, name: str, **kwargs: Any
) -> str:
    return f"{remote_expr}.into_backend({_decompile_backend(source)}, {name!r})"


@translate.register(CachedNode)
def _decompile_cached_node(
    op: CachedNode, parent: str, cache: Any, **kwargs: Any
) -> str:
    source = _decompile_backend(cache.storage.source)
    return f"{parent}.cache(xo.{type(cache).__name__}.from_kwargs(source={source}))"


@translate.register(Read)
def _decompile_read(
    op: Read,
    name: str,
    schema: Schema,
    source: BaseBackend,
    method_name: str,
    read_kwargs: tuple,
    **kwargs: Any,
) -> str:
    match dict(read_kwargs):
        case {"hash_path": path} if method_name in ("read_csv", "read_parquet"):
            args = (repr(str(path)), _decompile_backend(source), repr(name))
            return f"xo.deferred_{method_name}({', '.join(args)}, {_decompile_schema(schema)})"
        case _:
            return decompile_table(op, schema=schema, name=name)


@translate.register(FlightUDXF)
def _decompile_flight_udxf(
    op: FlightUDXF, input_expr: str, udxf: type, name: str, **kwargs: Any
) -> str:
    # the definition _define_flight_udxf emits, whatever the exchanger is named
    source = getattr(udxf, "process_df_source", None)
    process_df = ast.parse(source).body[0].name if source else "process_df"
    schemas = map(_decompile_schema, (op.input_expr.schema(), op.schema))
    make_udxf = f"xo.flight.exchanger.make_udxf({process_df}, {', '.join(schemas)})"
    return f"xo.expr.relations.FlightUDXF.from_expr({input_expr}, {make_udxf}, name={name!r}).to_expr()"


@define.register(FlightUDXF)
def _define_flight_udxf(op: FlightUDXF) -> str | None:
    return getattr(op.udxf, "process_df_source", None)
