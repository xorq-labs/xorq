"""Rebuild a loaded build over the sources a drift report found changed.

Runs after ``load_expr``: changed sources get their live schema and every op
above them is recreated, so signature validation re-runs. A ``CacheTag`` pin
is kept as recorded.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import xorq.vendor.ibis.expr.operations as ops
from xorq.catalog.drift import (
    RECORDED_SCHEMA_KEYS,
    LeafReport,
    iter_leaf_reports,
    make_profile,
    unchecked_leaves,
)
from xorq.catalog.enums import LeafKind, RebaseTag, Verdict
from xorq.catalog.inspection import BuildRecord, SourceLeaf, join_read_path
from xorq.common.exceptions import (
    InternalError,
    SchemaRefreshError,
    UnmatchedSourceError,
    XorqError,
)
from xorq.common.utils.graph_utils import (
    _opaque_lookup,
    opaque_ops,
    recreate_opaque,
    replace_nodes,
    to_node,
    walk_nodes,
)
from xorq.common.utils.node_utils import recreate, update_read_kwargs
from xorq.expr.relations import (
    CachedNode,
    CacheTag,
    FlightExpr,
    FlightUDXF,
    HashingTag,
    PyIcebergTable,
    Read,
    RemoteTable,
    Tag,
    TeeNode,
    snapshot_pin,
)
from xorq.ibis_yaml.enums import ReadKwarg
from xorq.vendor.ibis.backends.profiles import Profile
from xorq.vendor.ibis.common.annotations import ValidationError
from xorq.vendor.ibis.common.graph import Node
from xorq.vendor.ibis.expr.schema import Schema
from xorq.vendor.ibis.expr.types import Expr


# Ops storing a schema their parent determines -> the parent field.
SCHEMA_FOLLOWS_PARENT = {
    CachedNode: "parent",
    RemoteTable: "remote_expr",
    TeeNode: "parent",
    Tag: "parent",
}

# (kind, name, snapshot_id, schema, bundled): a source's identity without its
# profile.
SourceIdentity = tuple[str, str, int | None, Schema, bool]
# (kind, profile content hash, name, snapshot_id, schema, bundled).
LeafKey = tuple[str, str | None, str, int | None, Schema, bool]

# Exact source op class -> the `op` name it serializes as in expr.yaml.
SOURCE_LEAF_KINDS: dict[type[Node], LeafKind] = {
    ops.DatabaseTable: LeafKind.DATABASE_TABLE,
    PyIcebergTable: LeafKind.DATABASE_TABLE,
    Read: LeafKind.READ,
}


def reads_bundled(read_kwargs: Iterable[tuple[str, Any]]) -> bool:
    """Whether ``read_kwargs`` still read from the archive: ADR-0006's one key.

    Keyed apart, since a bundled read is named by its archive path, which an
    external read can name too.
    """
    return ReadKwarg.read_path in dict(read_kwargs)


def leaf_profile_key(leaf: SourceLeaf, record: BuildRecord) -> str | None:
    """The content hash of the profile ``leaf`` records, or ``None`` if none."""
    profile_dict = record.get_profile_dict(leaf)
    return None if profile_dict is None else make_profile(profile_dict).content_hash


def leaf_key(leaf: SourceLeaf, record: BuildRecord) -> LeafKey:
    """``leaf``'s identity, matched against ``op_key``.

    Profile content hash, not backend name, so one table name on two
    connections is two sources; the snapshot pin, so a pinned and a current
    read of one table are two sources whose live schemas may differ.
    """
    return (
        str(leaf.kind),
        leaf_profile_key(leaf, record),
        leaf.name,
        leaf.snapshot_id,
        leaf.recorded,
        reads_bundled(leaf.read_kwargs),
    )


def source_identity(node: Node) -> SourceIdentity | None:
    """``op_key`` minus the profile; never touches ``node.source``.

    Exact class: ``CachedNode``/``RemoteTable`` subclass ``DatabaseTable``.
    """
    match kind := SOURCE_LEAF_KINDS.get(type(node)):
        case LeafKind.DATABASE_TABLE:
            name = node.to_expr().get_name()
            bundled = False
        case LeafKind.READ:
            # Same fallback as `SourceLeaf`. A loaded bundled read points into
            # the extract dir; its record names it by its archive path.
            kwargs = dict(node.read_kwargs)
            path = (
                kwargs.get(ReadKwarg.read_path)
                or kwargs.get(ReadKwarg.hash_path)
                or node.name
            )
            name = join_read_path(path)
            bundled = reads_bundled(node.read_kwargs)
        case _:
            return None
    return (kind, name, snapshot_pin(node), node.schema, bundled)


def op_key(node: Node) -> LeafKey | None:
    """``node``'s ``leaf_key``, or ``None`` when it is not a source.

    Profile name carries a session-local index; content hash does not.
    """
    if (identity := source_identity(node)) is None:
        return None
    (kind, name, snapshot_id, schema, bundled) = identity
    profile = Profile.from_con(node.source)
    profile_key = None if profile is None else profile.content_hash
    return (kind, profile_key, name, snapshot_id, schema, bundled)


def keyed_source(keys: Iterable[LeafKey]) -> Callable[[Node], LeafKey | None]:
    """``node`` -> its ``op_key`` when that is one of ``keys``, else ``None``.

    Screened by ``source_identity`` first: resolving a profile connects a lazy
    backend.
    """
    keys = frozenset(keys)
    candidates = {(kind, *identity) for (kind, _, *identity) in keys}

    def key_of(node: Node) -> LeafKey | None:
        if source_identity(node) in candidates and (key := op_key(node)) in keys:
            return key
        return None

    return key_of


def refuse_unmatched(keys: Iterable[LeafKey], matched: set[LeafKey]) -> None:
    """Raise, naming each, if one of ``keys`` matched no source."""
    if unmatched := [key for key in keys if key not in matched]:
        refuse(
            (
                (kind, f"{name} matched no source of the loaded expression")
                for (kind, _, name, *_) in unmatched
            ),
            error_type=UnmatchedSourceError,
        )


def with_live_schema(node: Node, schema: Schema) -> Node:
    """``node`` carrying ``schema``, including a read's schema ``read_kwargs``.

    duckdb's ``types`` override can't be derived from a schema, so it is dropped.
    A key recorded as ``None`` is a bound default, not an instruction (duckdb's
    ``read_json`` binds ``columns=None``), so it stays unset.
    """
    if not isinstance(node, Read):
        return recreate(node, schema=schema)
    recorded = dict(node.read_kwargs)
    instructions = tuple(
        (key, schema)
        for key in RECORDED_SCHEMA_KEYS - {ReadKwarg.types}
        if recorded.get(key) is not None
    )
    read_kwargs = tuple(
        (key, value)
        for key, value in update_read_kwargs(node.read_kwargs, instructions)
        if key != ReadKwarg.types
    )
    return recreate(node, schema=schema, read_kwargs=read_kwargs)


def rebuild(node: Node, build: Callable[[], Node]) -> Node:
    """``build()``, an op rejecting its new inputs named after ``node``.

    Other errors are rewrite bugs, not drift, and propagate unchanged.
    """
    try:
        return build()
    except (SchemaRefreshError, InternalError):
        raise
    except (ValidationError, XorqError) as e:
        raise SchemaRefreshError(type(node).__name__, e) from e


def rebind_unbound(unbound_expr: Any, schema: Schema) -> Any:
    """``unbound_expr`` rebuilt over its one ``UnboundTable`` carrying ``schema``.

    Each op above is recreated, so one that no longer fits is named.
    Found via ``__children__``, the edges ``replace`` follows.
    """
    if not (tables := to_node(unbound_expr).find(ops.UnboundTable)):
        raise ValueError("unbound_expr has no UnboundTable reachable via __children__")
    (table, *_) = tables
    moved = recreate(table, schema=schema)

    def replacer(node: Node, kwargs: dict | None) -> Node:
        if node == table:
            return moved
        if kwargs is None:
            return node
        return rebuild(node, lambda: node.__recreate__(kwargs))

    return to_node(unbound_expr).replace(replacer).to_expr()


def revalidate_flight(node: Node, overrides: dict) -> dict:
    """``overrides`` checked against a moved ``input_expr``.

    Flight ops validate only in ``from_expr``/``from_exprs``, not ``__init__``.
    A ``FlightExpr``'s ``unbound_expr`` is rebuilt over the new input schema.
    """
    if (input_expr := overrides.get("input_expr")) is None:
        return overrides
    # Bare `ValueError`: too broad for `rebuild` to catch.
    try:
        match node:
            case FlightUDXF():
                return overrides | {
                    "schema": FlightUDXF.validate_schema(input_expr, node.udxf)
                }
            case FlightExpr():
                unbound_expr = rebind_unbound(node.unbound_expr, input_expr.schema())
                FlightExpr.validate_schema(input_expr, unbound_expr)
                return overrides | {
                    "unbound_expr": unbound_expr,
                    "schema": unbound_expr.schema(),
                }
    except ValueError as e:
        raise SchemaRefreshError(type(node).__name__, e) from e
    return overrides


def recreate_over(node: Node, overrides: dict) -> Node:
    """``node`` recreated with ``overrides``; a stored schema follows its parent."""
    if (attr := _opaque_lookup(node, SCHEMA_FOLLOWS_PARENT)) is not None:
        parent = overrides.get(attr, getattr(node, attr))
        overrides = overrides | {"schema": to_node(parent).schema}
    return recreate_opaque(node, revalidate_flight(node, overrides))


def recreate_changed(node: Node, kwargs: dict) -> Node:
    """``node`` over the inputs ``replace_nodes`` rewrote; ``node`` if none moved."""
    changed = {
        name: value
        for name, value in kwargs.items()
        if not (isinstance(value, Expr) and value.op() is to_node(getattr(node, name)))
    }
    return rebuild(node, lambda: recreate_over(node, changed)) if changed else node


def refuse(
    offenders: Iterable[tuple[str, str]],
    *,
    separator: str = ", ",
    error_type: type[SchemaRefreshError] = SchemaRefreshError,
) -> None:
    """Raise one ``error_type`` for ``(kind, detail)`` pairs, labeled with
    their distinct kinds in order."""
    kinds, details = zip(*offenders)
    op_name = ", ".join(dict.fromkeys(map(str, kinds)))
    raise error_type(op_name, LookupError(separator.join(details)))


def with_renames(
    node: Node, renames: Mapping[str, str], remapped: Iterable[str] = ()
) -> Node:
    """``node`` under a marked rename that gives each live column its
    expression name; ``node`` itself when there is none.

    ``renames`` maps expression name -> live name, as ``Table.rename`` takes
    it; a name kept as itself still counts toward a live column's names. The
    rename is a Project listing every column of ``node``, so the
    ``RebaseTag.RENAME`` mark above it holds the mapping: a later refresh
    rebuilds the rename from it instead of recreating a stale column list.

    ``remapped`` (``--remap``) are expression names ``renames`` maps that
    read their live column as a copy: the column keeps its own name too, and
    a live column of the remapped name is replaced, not refused. The mark
    holds them as ``remapped``, so every later refresh copies again.
    """
    remapped = frozenset(name for name in remapped if renames.get(name, name) != name)
    copies = {name: renames[name] for name in remapped}
    moves = {name: column for name, column in renames.items() if name not in copies}
    # `Table.rename` over a live column no rename moves away would keep that
    # column and silently drop the renamed one: refuse it. A chain or swap
    # (`a <- x, b <- a`) moves it, and is fine. One live column under two
    # names is refused too, where `Table.rename` raises a bare `ValueError`.
    moved = Counter(moves.values())
    if offenders := [
        (
            type(node).__name__,
            f"{name!r} is still a live column, and no rename moves it away",
        )
        for name in moves
        if name in node.schema and name not in moved
    ] + [
        (type(node).__name__, f"{column!r} is renamed to more than one name")
        for column, count in moved.items()
        if count > 1
    ]:
        refuse(offenders)
    if (
        not (
            moves := {name: column for name, column in moves.items() if name != column}
        )
        and not copies
    ):
        return node
    table = node.to_expr()
    if not copies:
        renamed = table.rename(moves)
    else:
        by_live = {column: name for name, column in moves.items()}
        renamed = table.select(
            [
                # A live column a remap replaces may still feed a move (a chain,
                # `--remap t a x --rename t b a`): both are emitted.
                expr
                for column in table.columns
                for expr in (
                    (table[copies[column]].name(column),)
                    + (
                        (table[column].name(by_live[column]),)
                        if column in by_live
                        else ()
                    )
                    if column in copies
                    else (table[column].name(by_live.get(column, column)),)
                )
            ]
            + [
                # A remapped name no live column has (dropped upstream).
                table[column].name(name)
                for name, column in copies.items()
                if name not in table.columns
            ]
        )
    # Only a remap's mark holds `remapped`, so a plain rename's hash is unchanged.
    extra = {"remapped": tuple(sorted(copies))} if copies else {}
    marked = renamed.hashing_tag(
        RebaseTag.RENAME,
        renames=tuple(sorted({**moves, **copies}.items())),
        **extra,
    )
    return to_node(marked)


def marked_renames(node: Node) -> dict[str, str] | None:
    """The mapping a ``with_renames`` mark holds, or ``None`` if ``node`` isn't one."""
    if isinstance(node, HashingTag) and node.tag == RebaseTag.RENAME:
        return dict(node.metadata["renames"])
    return None


def held_with_remaps(
    held: Mapping[str, str], remapped: Iterable[str]
) -> dict[str, str]:
    """``held`` with each remapped name's column also held as itself: a
    remap copies its live column, which keeps its own name in the expression,
    so a later rename of that column renames it there too."""
    return {
        **{
            held[name]: held[name]
            for name in remapped
            if name in held and held[name] not in held
        },
        **held,
    }


def marked_remaps(node: Node) -> frozenset[str]:
    """The names a ``with_renames`` mark copies for a ``--remap``."""
    if marked_renames(node) is None:
        return frozenset()
    return frozenset(node.metadata.get("remapped", ()))


def kept_and_composed(
    held: Mapping[str, str],
    declared: Mapping[str, str],
    live: set[str],
    remapped: Iterable[str] = (),
) -> tuple[dict[str, str], dict[str, str]]:
    """The held names ``compose_renames`` keeps, and the composition,
    identities included, before it checks either. ``remapped`` are the
    declared names that are ``--remap``s: a copy consumes nothing."""
    # A declared rename this binding already holds (another binding's `old`
    # recorded under the name this mark gives it) consumes nothing here.
    remapped = set(remapped)
    consumed = {
        new
        for old, new in declared.items()
        if held.get(old) != new and old not in remapped
    }
    kept = {
        name: column
        for name, column in held.items()
        # Moved onward by `declared`, or still live and fed to no other name.
        if column in declared or (column in live and column not in consumed)
    }
    composed = {name: declared.get(column, column) for name, column in kept.items()}
    covered = set(held.values())
    composed |= {
        old: new
        for old, new in declared.items()
        # A held name is this binding's own: another binding's column of the
        # same name, renamed, doesn't rebind it.
        if old not in covered and old not in held
    }
    return kept, composed


def skipped_onto_exposed(
    held: Mapping[str, str],
    declared: Mapping[str, str],
    exposed: Iterable[str],
    renamed: Mapping[str, str],
) -> list[tuple[str, str]]:
    """Each declared ``(old, new)`` this binding skips, because it holds
    ``old``, while it still reads ``new`` as its own column."""
    (covered, exposed) = (set(held.values()), set(exposed))
    return [
        (old, new)
        for old, new in declared.items()
        if old in held
        and old not in covered
        and new in exposed
        and new not in renamed
        # Already held as declared: re-running the same rename or remap.
        and held[old] != new
    ]


def ambiguity(old: str, new: str, column: str) -> str:
    return (
        f"{new!r} is declared as {old!r}'s live column, but this binding "
        f"holds {old!r} from {column!r} and reads {new!r} as its own"
    )


def compose_renames(
    held: Mapping[str, str],
    declared: Mapping[str, str],
    live: Iterable[str],
    exposed: Iterable[str] = (),
    remapped: Iterable[str] = (),
) -> dict[str, str]:
    """``held`` (expression name -> recorded column), then ``declared``
    (recorded column -> live column): expression name -> live column.

    ``declared`` names only source columns, as ``check-sources`` prints them;
    one ``held`` doesn't cover keeps its name in the expression. A held name
    whose column is gone, or now feeds a declared rename, is retired, as a
    bare source's column would be: an op over it is what conflicts. Refused
    when a live column of the same name, renamed nowhere, would take its
    place: every op over the name would silently read that column instead.

    ``exposed`` are the names the binding's ops see. A declared rename this
    binding skips, because it holds that name, is refused when the binding
    still exposes the declared live column under its own name: the user said
    that column is another binding's ``old`` now, so the ops reading it here
    would silently read that.

    A ``--remap`` is held as a rename: one whose live column is gone is
    refused the same way, as the live column of its own name would take its
    place.
    """
    live = set(live)
    (kept, composed) = kept_and_composed(held, declared, live, remapped)
    # A name kept as itself stays in what is returned: `with_renames` counts it.
    renamed = {name: column for name, column in composed.items() if name != column}
    if ambiguous := skipped_onto_exposed(held, declared, exposed, renamed):
        refuse(
            (HashingTag.__name__, ambiguity(old, new, held[old]))
            for old, new in ambiguous
        )
    taken = set(renamed) | set(renamed.values())
    if clashes := [
        name for name in held if name not in kept and name in live and name not in taken
    ]:
        refuse(
            (
                HashingTag.__name__,
                f"{name!r} was renamed from {held[name]!r}, which is gone or "
                f"renamed; the live column {name!r} would take its place",
            )
            for name in clashes
        )
    return composed


def marked_projects(expr: Any) -> frozenset[Node]:
    """The rename under each ``with_renames`` mark over a source, opaque
    sub-expressions included."""
    return frozenset(
        mark.parent
        for mark in walk_nodes(HashingTag, expr)
        if marked_renames(mark) is not None
        and isinstance(mark.parent, ops.Project)
        and source_identity(mark.parent.parent) is not None
    )


def ambiguous_renames(
    expr: Any,
    live: Mapping[LeafKey, Schema],
    renames: Mapping[LeafKey, Mapping[str, str]],
    names: Mapping[LeafKey, str] = MappingProxyType({}),
    remapped: Mapping[LeafKey, Iterable[str]] = MappingProxyType({}),
) -> tuple[str, ...]:
    """Why each declared rename a marked binding of ``expr`` would skip, while
    it reads the declared live column as its own, is ambiguous: what
    ``compose_renames`` refuses, for a caller to refuse as a bad rename before
    ``refresh_schemas``. ``names`` names a swapped source as it was recorded.

    Also why each ``--remap`` (``remapped``: ``leaf_key`` -> recorded names)
    of a column a held rename gives another name is refused: the mark would
    have to drop that renamed live column, which it does not record."""
    # Screen before `op_key`: resolving a profile connects a lazy backend.
    candidates = {(kind, *identity) for (kind, _, *identity) in renames}
    details = []
    for mark in walk_nodes(HashingTag, expr):
        if (held := marked_renames(mark)) is None or not isinstance(
            mark.parent, ops.Project
        ):
            continue
        source = mark.parent.parent
        if source_identity(source) not in candidates:
            continue
        if (key := op_key(source)) not in renames or key not in live:
            continue
        declared = renames[key]
        (name, remaps) = (names.get(key, key[2]), set(remapped.get(key, ())))
        held = held_with_remaps(held, marked_remaps(mark))
        details += [
            f"{name}: {old!r} is read as {held_name!r} through an earlier "
            "rename; a remap of a renamed column is not supported, so nothing "
            "was remapped"
            for old in sorted(remaps)
            for held_name, column in held.items()
            if column == old and held_name != old
        ]
        (_, composed) = kept_and_composed(held, declared, set(live[key]), remaps)
        renamed = {name: column for name, column in composed.items() if name != column}
        details += [
            f"{names.get(key, key[2])}: {ambiguity(old, new, held[old])}"
            for old, new in skipped_onto_exposed(
                held, declared, mark.schema.names, renamed
            )
        ]
    return tuple(dict.fromkeys(details))


def refresh_schemas(
    expr: Any,
    live: Mapping[LeafKey, Schema],
    renames: Mapping[LeafKey, Mapping[str, str]] = MappingProxyType({}),
    remapped: Mapping[LeafKey, Iterable[str]] = MappingProxyType({}),
) -> Any:
    """``expr`` rebuilt over ``live`` (``leaf_key`` -> live schema).

    ``renames`` (``leaf_key`` -> recorded name -> live name) puts a marked
    rename above a refreshed source, so every op over it still sees its
    recorded names. A source already under a mark gets that rename rebuilt
    over its live columns, composed with any new ``renames``. ``remapped``
    (``leaf_key`` -> recorded names) are ``--remap``s: each reads its live
    column as a copy, as the mark's own do. Raises if
    a key matches no source, or is renamed but not refreshed: that source
    would stay stale silently.
    """
    if stray := [key for key in renames if key not in live]:
        refuse(
            (
                (kind, f"{name} is renamed but not refreshed")
                for (kind, _, name, *_) in stray
            ),
            error_type=UnmatchedSourceError,
        )
    if not live:
        return expr
    matched: set[LeafKey] = set()
    refreshed_key = keyed_source(live)
    # Recreated bottom-up, the rename under a mark would keep its stale column
    # list over the refreshed source: the walk stops there, and the mark
    # rebuilds it from the mapping it holds.
    projects = marked_projects(expr)

    def replacer(node: Node, kwargs: dict | None) -> Node:
        # A mark over a source stands for it, with the rename it holds.
        if (held := marked_renames(node)) is not None and node.parent in projects:
            (source, kept_remaps) = (node.parent.parent, marked_remaps(node))
            held = held_with_remaps(held, kept_remaps)
        else:
            (source, held, kept_remaps) = (node, {}, frozenset())
        if (key := refreshed_key(source)) is not None:
            matched.add(key)
            composed = compose_renames(
                held,
                renames.get(key, {}),
                live[key],
                exposed=node.schema.names,
                remapped=remapped.get(key, ()),
            )
            return rebuild(
                node,
                lambda: with_renames(
                    with_live_schema(source, live[key]),
                    composed,
                    kept_remaps | set(remapped.get(key, ())),
                ),
            )
        # A mark over an unchanged source has no rewritten edge, so it stands as
        # recorded. An opaque op is rebuilt by `recreate_changed`, over its
        # rewritten edges.
        if kwargs is None or isinstance(node, opaque_ops):
            return node
        return rebuild(node, lambda: recreate_over(node, kwargs))

    refreshed = replace_nodes(
        replacer,
        expr,
        recreate=recreate_changed,
        stop=lambda node: isinstance(node, CacheTag),
        filter=(lambda node: node not in projects) if projects else None,
    ).to_expr()
    refuse_unmatched(live, matched)
    return refreshed


def repointed_source(node: Node, leaf: SourceLeaf, source: Any = None) -> Node:
    """``node`` reading where its swapped ``leaf`` does, through ``source``
    if given: a read keeps its method and kwargs but its path, a table is
    renamed in its namespace.

    A bundled read drops its archive path, so the dump bundles the new file's
    bytes under a path derived from them.
    """
    source = node.source if source is None else source
    if isinstance(node, Read):
        path = dict(leaf.read_kwargs)[ReadKwarg.hash_path]
        read_kwargs = update_read_kwargs(
            node.read_kwargs, ((ReadKwarg.hash_path, path),)
        )
        return recreate(
            node,
            source=source,
            read_kwargs=tuple(
                (key, value) for key, value in read_kwargs if key != ReadKwarg.read_path
            ),
        )
    return recreate(node, name=leaf.table, source=source)


def repoint_tables(
    expr: Any, tables: Mapping[LeafKey, SourceLeaf], source: Any = None
) -> Any:
    """``expr`` with each source ``tables`` keys (``leaf_key`` -> the leaf as
    swapped) reading where that leaf does, at its recorded schema, through
    the connection ``source`` if given.

    ``refresh_schemas`` then rebuilds it over the new source's live schema,
    keyed under the new name. Raises if a key matches no source, or if a
    ``SQLStringView`` reads a repointed source.
    """
    if not tables:
        return expr
    matched: set[LeafKey] = set()
    repointed_key = keyed_source(tables)

    def replacer(node: Node, kwargs: dict | None) -> Node:
        if (key := repointed_key(node)) is not None:
            matched.add(key)
            return repointed_source(node, tables[key], source)
        if kwargs is None or isinstance(node, opaque_ops):
            return node
        # Its query names the old table as text, which no rewrite reaches.
        if isinstance(node, ops.SQLStringView):
            refuse(
                [
                    (
                        type(node).__name__,
                        f"its query reads the table by name: {node.query}",
                    )
                ],
                error_type=UnmatchedSourceError,
            )
        return recreate_over(node, kwargs)

    repointed = replace_nodes(
        replacer,
        expr,
        recreate=recreate_changed,
        stop=lambda node: isinstance(node, CacheTag),
    ).to_expr()
    refuse_unmatched(tables, matched)
    return repointed


def live_schemas(
    record: BuildRecord, reports: Iterable[LeafReport]
) -> dict[LeafKey, Schema]:
    """The ``refresh_schemas`` mapping for the changed leaves in ``reports``.

    Raises, naming every offender, on an uncomparable source or on a key seen
    at two schemas (two reads of one path with different options).
    """
    found: dict[LeafKey, dict[Schema, LeafReport]] = {}
    uncomparable = []
    for report in reports:
        match report.verdict:
            case Verdict.EQUAL | Verdict.CHANGED:
                key = leaf_key(report.leaf, record)
                found.setdefault(key, {})[report.live] = report
            case _:
                uncomparable.append(report)
    ambiguous = [
        next(iter(by_live.values())) for by_live in found.values() if len(by_live) > 1
    ]
    if uncomparable or ambiguous:
        refuse(
            [
                (
                    report.leaf.kind,
                    f"{report.leaf.name} is {report.verdict}"
                    + (f": {report.error}" if report.error else ""),
                )
                for report in uncomparable
            ]
            + [
                (
                    report.leaf.kind,
                    f"{report.leaf.name} is read more than once, and its reads "
                    "disagree on its live schema",
                )
                for report in ambiguous
            ],
            separator="; ",
        )
    return {
        key: live
        for key, by_live in found.items()
        for (live, report) in by_live.items()
        if report.verdict == Verdict.CHANGED
    }


def check_refreshable(record: BuildRecord) -> None:
    """Raise, naming each, if ``record`` has external sources the sweep skips."""
    if unchecked := unchecked_leaves(record):
        refuse(
            (leaf.kind, f"{leaf.name} cannot be probed without writing to it")
            for leaf in unchecked
        )


def refresh_build(
    build_path: str | Path, con_cache: dict | None = None, **kwargs: Any
) -> Any:
    """Load ``build_path`` rebuilt over its drifted sources; sweeps before loading."""
    from xorq.ibis_yaml.compiler import load_expr  # noqa: PLC0415

    record = BuildRecord.from_build_dir(build_path)
    check_refreshable(record)
    live = live_schemas(record, iter_leaf_reports(record, con_cache))
    return refresh_schemas(load_expr(build_path, **kwargs), live)
