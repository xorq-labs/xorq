import importlib
import itertools
from enum import Enum

import toolz

import xorq.expr.relations as rel
import xorq.vendor.ibis.expr.operations as ops
from xorq.caching.strategy import SnapshotStrategy
from xorq.common.utils.content_hash import content_hash
from xorq.common.utils.graph_utils import (
    bfs,
    find_all_sources,
    replace_nodes,
    walk_nodes,
)
from xorq.vendor.ibis.common.graph import Node
from xorq.vendor.ibis.expr.operations import UnboundTable


replace_typs = (
    ops.PhysicalTable,
    rel.CachedNode,
    rel.Read,
    # can't use Tag for anything involving hashes: hash value is the same as parent
    # rel.Tag,
    rel.HashingTag,
)


def compute_expr_hash(expr, strategy=None):
    """
    Compute hash for an expression with optional normalization strategy.

    Args:
        expr: Expression to hash (can be Expr or node, will convert to expr if needed)
        strategy: Optional normalization strategy for consistent hashing

    Returns:
        Hash string for the expression. Under ``SnapshotStrategy`` this is the
        ``node_hash`` expr.yaml stores, not the strategy's cache key: a cache
        keys with ``strategy.calc_key``.
    """
    # Convert to expr if it's a node
    if hasattr(expr, "to_expr"):
        expr = expr.to_expr()

    match strategy:
        case None:
            return expr.ls.tokenized
        case SnapshotStrategy():
            # the node_hash expr.yaml stores, so a hash copied from a
            # build finds its node; a plain Tag at the root is stripped too.
            # An expression yaml cannot serialize has no stored hash to
            # match, and hashes by its tokens instead
            try:
                return content_hash(expr.ls.untagged.op())
            except NotImplementedError:
                return _tokenize_untagged(expr, strategy)
        case _:
            return _tokenize_untagged(expr, strategy)


def _tokenize_untagged(expr, strategy):
    with strategy.normalization_context(expr) as hasher:
        return hasher.tokenize(expr.ls.untagged)


@toolz.curry
def do_replace_dct(node, kwargs, *, replace_dct):
    if (replaced := replace_dct.get(node)) is not None:
        return replaced
    elif kwargs:
        return node.__recreate__(kwargs)
    else:
        return node


def get_typs(maybe_typs):
    match maybe_typs:
        case None:
            typs = replace_typs
        case tuple():
            typs = maybe_typs
        case str():
            (module, attr) = maybe_typs.rsplit(".", 1)
            typs = (getattr(importlib.import_module(module), attr),)
        case _:
            raise ValueError(
                f"unsupported maybe_typs type {type(maybe_typs)}: {maybe_typs!r}"
            )
    return typs


def only_match(matches, description):
    # Two matches already prove ambiguity: stop before hashing the rest.
    match tuple(itertools.islice(matches, 2)):
        case (node,):
            return node
        case ():
            raise ValueError(f"found no node with {description}")
        case _:
            raise ValueError(f"found multiple nodes with {description}")


def _format_1_hash(node: Node) -> str | None:
    # compute_expr_hash's SnapshotStrategy arm, spelled as build format 1
    try:
        return content_hash(node.to_expr().ls.untagged.op(), build_format_version=1)
    except NotImplementedError:
        return None


def find_by_expr_hash(expr, to_replace_hash, typs=None, strategy=None, as_stored=None):
    """Return the one node of *expr* among *typs* whose hash is *to_replace_hash*.

    *as_stored*, given for a loaded build (``LoadedBuild.stored_nodes``),
    maps each node of *expr* to the node the build's expr.yaml stores for
    it. Loading replaces a bundled read with a memtable or a backend table,
    so such a node and every node above it hash differently from the
    ``node_hash`` the build recorded; under ``SnapshotStrategy`` each node is
    hashed as its stored counterpart, so a hash copied from the build's
    expr.yaml or lineage finds it.

    Twin RemoteTables (one remote expression moved twice) share a
    ``node_hash`` (see ``OrdinalName``), and so do equal nodes above each
    twin. A lookup of one of them raises "found multiple nodes", live and,
    since a loaded build keeps the twins apart, loaded.
    """

    def matching(hash_of):
        nodes = walk_nodes(typs, expr)
        # two matches already prove ambiguity: stop before hashing the rest
        found = (node for node in nodes if hash_of(node) == to_replace_hash)
        return tuple(itertools.islice(found, 2))

    typs = get_typs(typs)
    stored = (
        as_stored(expr)
        if as_stored is not None and isinstance(strategy, SnapshotStrategy)
        else {}
    )
    matches = matching(lambda node: compute_expr_hash(stored.get(node, node), strategy))
    if not matches and stored:
        # a hash from a sidecar written before lineage hashed the stored
        # graph (version 4 and older): it hashed the expression as built,
        # which a loaded memtable or in-memory datafusion table, and each
        # node above one, hashes as itself. A loaded duckdb table does not,
        # so its version 4 hash still misses, as on main.
        matches = matching(lambda node: compute_expr_hash(node, strategy))
    if not matches and isinstance(strategy, SnapshotStrategy):
        # a node_hash a format 1 or 2 build recorded: it spelled a window
        # frame as bare offsets, so a window, and every node above one, hashed
        # otherwise than the current format hashes it
        matches = matching(lambda node: _format_1_hash(stored.get(node, node)))
    if not matches and stored:
        # the same spelling, of the expression as built: a version 4 sidecar's
        # hash (above) of a window over a loaded memtable
        matches = matching(lambda node: _format_1_hash(node))
    if not matches and isinstance(strategy, SnapshotStrategy):
        # a hash from a build made before node_hash: the strategy's own
        # token, which this finder matched then and pinned hashes carry. A
        # Read's snapshot_hash in such an expr.yaml is another token, which
        # never matched.
        matches = matching(lambda node: _tokenize_untagged(node.to_expr(), strategy))
    return only_match(
        iter(matches),
        f"hash {to_replace_hash!r} among {[typ.__name__ for typ in typs]}",
    )


def find_by_expr_tag(expr, tag):
    yield from (node for node in walk_nodes(rel.Tag, expr) if node.tag == tag)


def find_node(expr, hash, tag, typs=None, strategy=None, as_stored=None):
    match [hash, tag]:
        case [None, None]:
            raise ValueError("at least one of hash or tag must be provided")
        case [_, None]:
            typs = get_typs(typs)
            if rel.Tag in typs:
                raise ValueError("typs must not include Tag when searching by hash")
            return find_by_expr_hash(
                expr, hash, typs=typs, strategy=strategy, as_stored=as_stored
            )
        case [None, _]:
            return only_match(find_by_expr_tag(expr, tag), f"tag {tag!r}")
        case _:
            raise ValueError("cannot specify both hash and tag")


def replace_by_expr_hash(expr, to_replace_hash, replace_with, typs=None, strategy=None):
    typs = get_typs(typs)
    to_replace = find_by_expr_hash(expr, to_replace_hash, typs=typs, strategy=strategy)
    replaced = replace_nodes(
        do_replace_dct(
            replace_dct={to_replace: replace_with},
        ),
        expr,
    )
    return replaced.to_expr()


def unbind_expr_hash(expr, to_replace_hash, typs=None, strategy=None):
    typs = get_typs(typs)
    to_replace = find_by_expr_hash(expr, to_replace_hash, typs=typs, strategy=strategy)
    replace_with = ops.UnboundTable("unbound", to_replace.schema)
    unbound_expr = replace_nodes(
        do_replace_dct(
            replace_dct={to_replace: replace_with},
        ),
        expr,
    )
    return unbound_expr.to_expr()


def gen_downstream(expr, downstream_of):
    gi = bfs(expr).invert()
    visited = set()

    def inner(op):
        for child in gi[op]:
            if child not in visited:
                visited.add(child)
                yield child
                yield from inner(child)

    yield from inner(downstream_of)


def elide_downstream_cached_node(expr, downstream_of):
    cns = {
        el
        for el in gen_downstream(expr, downstream_of)
        if isinstance(el, rel.CachedNode)
    }

    def elide_cached_node(node, kwargs):
        if node in cns:
            while isinstance(node, rel.CachedNode):
                node = node.parent.op()
            node = replace_nodes(elide_cached_node, node.to_expr())
        if kwargs:
            node = node.__recreate__(kwargs)
        return node

    return elide_cached_node


def expr_to_unbound(expr, hash, tag, typs, strategy=None, as_stored=None):
    """create an unbound expr that only needs to have a source of record batches fed in

    *as_stored*: see ``find_by_expr_hash``.
    """

    found = find_node(
        expr, hash=hash, tag=tag, typs=typs, strategy=strategy, as_stored=as_stored
    )
    found_expr = found.to_expr()
    found_con = None
    # execution_only: don't let a pin's discarded ``uncached`` upstream drive
    # connection selection -- only its frozen parent actually executes.
    match find_all_sources(found_expr, execution_only=True):
        case []:
            match walk_nodes(ops.InMemoryTable, found_expr):
                case []:
                    raise ValueError("found no connections")
                case [mt] if len(mt.data) == 0:
                    import warnings  # noqa: PLC0415

                    import xorq.api as xo  # noqa: PLC0415

                    warnings.warn(
                        "Found empty memtable, presuming partial_expr, using xo.connect()",
                        stacklevel=2,
                    )
                    found_con = xo.connect()
                case _:
                    raise ValueError(
                        "found multiple in-memory tables, cannot determine source"
                    )
            if not found_con:
                raise ValueError("found no connections")
        case [found_con]:
            pass
        case _:
            found_con = found_expr._find_backend()
            assert found_con
    unbound_table = UnboundTable("unbound", found.schema)
    replace_with = unbound_table.to_expr().into_backend(found_con).op()
    # Replace the node already found, not whatever shares its hash: a Tag
    # hashes like its parent, so stacked tags would all match.
    replaced = replace_nodes(do_replace_dct(replace_dct={found: replace_with}), expr)
    elided = replace_nodes(
        elide_downstream_cached_node(replaced, unbound_table), replaced
    )
    return elided


def recreate(op, **kwargs):
    new_kwargs = dict(zip(op.argnames, op.args)) | kwargs
    return op.__recreate__(new_kwargs)


def plain_key(name):
    # read_kwargs keys live in op state: a StrEnum member would survive into the
    # node and show up in repr diagnostics, so coerce once here rather than at
    # every call site
    return name.value if isinstance(name, Enum) else name


def update_read_kwargs(old_read_kwargs, new_read_kwargs):
    old_read_kwargs = tuple((plain_key(name), value) for name, value in old_read_kwargs)
    new_read_kwargs = tuple((plain_key(name), value) for name, value in new_read_kwargs)
    existing = {name for name, _ in old_read_kwargs}
    to_append = tuple(
        (name, value) for (name, value) in new_read_kwargs if name not in existing
    )
    new_read_kwargs = dict(new_read_kwargs)
    modified_read_kwargs = (
        tuple(
            (name, new_read_kwargs.get(name, value)) for name, value in old_read_kwargs
        )
        + to_append
    )
    return modified_read_kwargs


def change_read_table_name(read, table_name):
    assert isinstance(read, rel.Read)
    read_kwargs = update_read_kwargs(read.read_kwargs, (("table_name", table_name),))
    return recreate(read, name=table_name, read_kwargs=read_kwargs)
