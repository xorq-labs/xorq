from __future__ import annotations

import warnings
from functools import reduce
from typing import TYPE_CHECKING

from xorq.catalog.enums import CatalogTag
from xorq.common.utils.caching_utils import database_key
from xorq.common.utils.graph_utils import (
    find_all_sources,
    replace_nodes,
    replace_unbound,
    walk_nodes,
)
from xorq.expr.relations import (
    CachedNode,
    CacheTag,
    HashingTag,
    Read,
    RemoteTable,
    gen_name,
)
from xorq.ibis_yaml.enums import ExprKind
from xorq.vendor.ibis.expr.schema import Schema


if TYPE_CHECKING:
    from xorq.catalog.catalog import CatalogEntry
    from xorq.vendor.ibis.backends import BaseBackend
    from xorq.vendor.ibis.expr.types.core import Expr


def _get_transform_schema_issues(
    source_schema: Schema, transform_schema: Schema
) -> tuple[dict, dict]:
    bads = {
        col: (source_typ, transform_typ)
        for col, transform_typ in transform_schema.items()
        if (source_typ := source_schema.get(col)) != transform_typ
    }
    missing = {
        col: transform_typ
        for col, (source_typ, transform_typ) in bads.items()
        if source_typ is None
    }
    mismatch = {
        col: (source_typ, transform_typ)
        for col, (source_typ, transform_typ) in bads.items()
        if source_typ is not None
    }
    return missing, mismatch


def _validate_schema(source_schema, transform_schema, source_name, transform_name):
    """Validate that source schema is a superset of transform's input schema."""
    missing, mismatch = _get_transform_schema_issues(source_schema, transform_schema)
    if missing or mismatch:
        errors = (
            *(f"  missing: {col}" for col in missing),
            *(
                f"  type mismatch: {col} (source: {source_typ}, transform: {transform_typ})"
                for (col, (source_typ, transform_typ)) in mismatch.items()
            ),
        )
        raise ValueError(
            "\n".join(
                (
                    f"Schema mismatch between source {source_name!r} and transform {transform_name!r}:",
                    *errors,
                )
            )
        )


def _validate_chain(source_schema, transforms):
    """Pre-validate the full transform chain before building expressions.

    Checks that every transform has an UnboundTable and that schemas are
    compatible through the chain: source → transform[0] → transform[1] → …
    """
    from xorq.catalog.catalog import CatalogEntry  # noqa: PLC0415

    metas = []
    for i, entry in enumerate(transforms):
        if not isinstance(entry, CatalogEntry):
            raise TypeError(
                f"transforms[{i}] must be a CatalogEntry, got {type(entry)}"
            )

        meta = entry.metadata
        if meta.kind != ExprKind.UnboundExpr:
            raise ValueError(
                f"transforms[{i}] ({entry.name!r}) has no UnboundTable "
                f"(kind: {meta.kind}). Only unbound_expr entries can be used as transforms."
            )
        metas.append((entry.name, meta))

    current_schema = source_schema
    for name, meta in metas:
        _validate_schema(current_schema, meta.schema_in, "(current)", name)
        current_schema = meta.schema_out

    return tuple(metas)


def _ensure_remote(node, con, expr):
    """Return *node* as-is if already a RemoteTable, otherwise wrap *expr*."""
    return node if isinstance(node, RemoteTable) else RemoteTable.from_expr(con, expr)


def _make_source_tag(expr, entry, alias):
    """Wrap *expr* in a HashingTag recording the catalog source provenance."""
    resolved_alias = (
        alias
        if isinstance(alias, str)
        else next((a.alias for a in getattr(entry, "aliases", ())), None)
    )
    return expr.hashing_tag(
        CatalogTag.SOURCE,
        entry_name=entry.name,
        alias=resolved_alias,
        kind=str(entry.kind),
    )


def _wrapping_con(loaded, con_cache):
    """The backend the ``RemoteTable`` around a loaded entry is put on.

    Called only when the caller passed no ``con``. The entry's own backend,
    except for unnamed in-memory duckdb (`is_in_memory_duckdb`): duckdb
    streams one result per connection, and the query over the ``RemoteTable``
    cannot run on the connection its payload streams from. Such a load wraps
    instead on a host connection of the same profile: a fresh one, or with
    ``con_cache`` one kept there under a key no load hydrates from, so such
    loads through that dict wrap on it and compose (``hydrate_cons`` gives
    each its own payload connection); with a ``SessionPool``, the pool's
    ``host``, which the pool closes.
    """
    from xorq.common.utils.session_utils import is_in_memory_duckdb  # noqa: PLC0415
    from xorq.ibis_yaml.compiler import (  # noqa: PLC0415
        SessionPool,
        profile_content_key,
    )

    backend = loaded._find_backend()  # xorq-style: disable=protected-access
    profile = backend._profile  # xorq-style: disable=protected-access
    match (con_cache, is_in_memory_duckdb(profile)):
        case (None, True):
            return profile.get_con()
        case (dict(), True):
            # the profile in the key keeps two in-memory profiles' hosts apart;
            # no test pins that part of the key (accepted limit)
            key = f"remote-table-host:{profile_content_key(profile)}"
            if key not in con_cache:
                con_cache[key] = profile.get_con()
            return con_cache[key]
        case (SessionPool(), True):
            return con_cache.host(profile)
        case _:
            return backend


def _warn_unshared_duckdb(loaded: Expr, con_cache: dict | None) -> None:
    """Warn a caller who passed ``con_cache`` that an in-memory duckdb load in
    it was not shared (``hydrate_cons`` gave it its own connection).

    Warned here, on the ``Catalog.load`` / ``bind`` path, not in
    ``hydrate_cons``: internal callers (``catalog join``/``union``,
    ``join_builds``/``union_builds``, rebase) pass a ``con_cache`` of their own,
    and their users did not ask to share. ``load_expr(con_cache=)`` called
    directly does not warn either.

    The check reads the loaded sources' profiles, not what ``hydrate_cons``
    did: an in-memory duckdb connection the caller put in ``con_cache`` itself
    is shared, yet still warned about. Detection through a source below the
    root backend is not pinned by a test. Both are accepted limits.
    """
    from xorq.common.utils.session_utils import is_in_memory_duckdb  # noqa: PLC0415
    from xorq.ibis_yaml.compiler import (  # noqa: PLC0415
        _CON_CACHE_DUCKDB_MESSAGE,
        ConCacheDuckDBWarning,
    )

    if con_cache is not None and any(
        is_in_memory_duckdb(source._profile)  # xorq-style: disable=protected-access
        for source in find_all_sources(loaded)
    ):
        # stacklevel=1: the warning's location is this line, so the default
        # filter shows it once, not once per caller
        warnings.warn(ConCacheDuckDBWarning(_CON_CACHE_DUCKDB_MESSAGE), stacklevel=1)


def _resolve_source(source, con, alias, cache_dir=None, con_cache=None):
    """Resolve *source* to a ``(tagged_expr, backend)`` pair.

    ``con_cache`` reaches ``CatalogEntry.load_expr``, so the entry's own
    connections are hydrated from it; ``con`` only picks the backend of the
    wrapping ``RemoteTable``. The two are independent: passing both hydrates
    the entry through ``con_cache`` and wraps it on ``con``. An ``Expr`` source
    is already hydrated, so ``con_cache`` does not touch it.
    """
    from xorq.catalog.catalog import CatalogEntry  # noqa: PLC0415
    from xorq.vendor.ibis.expr.types.core import Expr  # noqa: PLC0415

    match source:
        case CatalogEntry():
            if not source.is_content_local:
                source.fetch()
            loaded = source.load_expr(cache_dir=cache_dir, con_cache=con_cache)
            _warn_unshared_duckdb(loaded, con_cache)
            resolved_con = con if con is not None else _wrapping_con(loaded, con_cache)
            node = RemoteTable.from_expr(resolved_con, loaded)
            tagged = _make_source_tag(node.to_expr(), source, alias)
            return tagged, resolved_con
        case Expr():
            resolved_con = con if con is not None else source._find_backend()
            node = _ensure_remote(source.op(), resolved_con, source)
            return node.to_expr(), resolved_con
        case _:
            raise TypeError(
                f"source must be a CatalogEntry or Expr, got {type(source)}"
            )


def _bind_one(current_expr, transform_entry, con):
    """Bind a single transform entry onto *current_expr*, tagging the result."""
    if not transform_entry.is_content_local:
        transform_entry.fetch()
    transform_expr = transform_entry.expr
    source_node = _ensure_remote(current_expr.op(), con, current_expr)
    composed_expr = replace_unbound(transform_expr, source_node)

    result = RemoteTable(
        name=gen_name(),
        schema=composed_expr.as_table().schema(),
        source=con,
        remote_expr=composed_expr,
    ).to_expr()

    return result.hashing_tag(
        CatalogTag.TRANSFORM,
        entry_name=transform_entry.name,
        kind=str(transform_entry.kind),
    )


def _validate_one_catalog(source, transforms):
    """Assert all CatalogEntry arguments belong to the same catalog."""
    from xorq.catalog.catalog import CatalogEntry  # noqa: PLC0415

    catalog, *others = tuple(
        {
            entry.catalog
            for entry in (source, *transforms)
            if isinstance(entry, CatalogEntry)
        }
    )
    if others:
        repo_paths = (catalog.repo_path, *(other.repo_path for other in others))
        raise ValueError(f"Got multiple catalogs: {', '.join(map(str, repo_paths))}")


def bind(
    source: "CatalogEntry | Expr",
    *transforms: "CatalogEntry",
    con: "BaseBackend | None" = None,
    alias: str | None = None,
    cache_dir: str | None = None,
    con_cache: dict | None = None,
) -> "Expr":
    """Bind a source through one or more unbound transform entries.

    Parameters
    ----------
    source : CatalogEntry or Expr
        The data source. CatalogEntry is wrapped in RemoteTable + HashingTag.
    *transforms : CatalogEntry
        One or more catalog entries with UnboundTable, applied in order.
        Each step is tagged with a ``HashingTag(CatalogTag.TRANSFORM)``.
    con : Backend, optional
        Override the backend connection.
    alias : str, optional
        Override the source alias.
    cache_dir : str, optional
        Cache directory threaded into the entry load so a pinned cache's frozen
        ``CacheTag`` is re-pointed at ``cache_dir`` (``replace_base_path``),
        matching ``_make_source_expr``. Without it a lean pinned entry can't
        relocate its external cache on the fuse/bind path (#2133).
    con_cache : dict, optional
        Connections keyed by profile content, shared across loads: pass the
        same dict to several ``bind`` / ``Catalog.load`` calls and entries on
        one profile hydrate onto one connection, so the results compose
        without "Multiple backends found" (unnamed in-memory duckdb loads
        each get their own connection and compose on a shared host one
        instead; see ``_wrapping_con``). ``None`` (the default) hydrates fresh connections
        per load. Independent of ``con``, which picks the
        backend of the ``RemoteTable`` wrappers ``bind`` adds around the
        source and each step. Only ``source`` is
        hydrated through it: a transform entry that holds a table of its own
        still loads it on a fresh connection. ``bind`` never closes the
        connections in it: whoever owns the dict calls ``disconnect()`` on them.
    """
    if not transforms:
        raise ValueError("At least one transform entry is required.")

    _validate_one_catalog(source, transforms)

    source_expr, resolved_con = _resolve_source(
        source, con, alias, cache_dir=cache_dir, con_cache=con_cache
    )
    source_schema = source_expr.as_table().schema()
    _validate_chain(source_schema, transforms)

    return reduce(
        lambda expr, transform: _bind_one(expr, transform, resolved_con),
        transforms,
        source_expr,
    )


def _eval_code(code, source):
    """Evaluate inline Ibis code with a restricted namespace.

    Only xorq, vendored ibis, and the bound ``source`` expression are
    available.  The expression is AST-whitelisted to prevent object
    introspection escapes.
    """
    import xorq.api as xo  # noqa: PLC0415
    from xorq.common.utils.eval_utils import safe_eval  # noqa: PLC0415
    from xorq.vendor import ibis  # noqa: PLC0415

    namespace = {"__builtins__": {}, "xo": xo, "ibis": ibis, "source": source}
    return safe_eval(code, namespace)


def _make_source_expr(source, con=None, alias=None, cache_dir=None, con_cache=None):
    """Wrap a CatalogEntry as a RemoteTable + HashingTag without transforms."""
    source_expr, _ = _resolve_source(
        source, con, alias, cache_dir=cache_dir, con_cache=con_cache
    )
    return source_expr


def _reads_span_backends(expr: Expr) -> bool:
    """Whether ``expr``'s own payload (not behind a RemoteTable) needs rows moved
    between its backends to run.

    It does when it spans several backends and either holds a deferred read
    (each registers on its own connection) or reads tables from more than one
    database (see ``database_key``). Separate connections to one database do not.
    """
    backends, _ = expr._find_backends()  # xorq-style: disable=protected-access
    return len(backends) > 1 and (
        bool(expr.op().find(Read)) or len(frozenset(map(database_key, backends))) > 1
    )


def fuse_catalog_source(expr):
    """Strip catalog-created RemoteTable + HashingTag layers for catalog sources.

    When ``bind()`` composes catalog entries it wraps everything in
    RemoteTable and HashingTag layers for provenance tracking.  These
    layers add unnecessary indirection that prevents query push-down.

    This function detects catalog source tags and, when fusable, strips the
    catalog wrappers to produce a single flat expression that the backend
    can execute as one query.  This applies to both database-backed sources
    (DatabaseTable / DatabaseTableView) and deferred reads (Read).
    """
    from xorq.common.utils.otel_utils import tracer  # noqa: PLC0415

    with tracer.start_as_current_span("catalog.fuse") as span:
        source_tags = tuple(
            ht
            for ht in (walk_nodes(HashingTag, expr) or ())
            if ht.metadata.get("tag") == CatalogTag.SOURCE
        )
        span.set_attribute("source_tags_count", len(source_tags))

        if not source_tags:
            span.set_attribute("fused", False)
            span.set_attribute("reason", "no_catalog_source_tags")
            return expr

        fusable = all(isinstance(st.parent, RemoteTable) for st in source_tags)
        if not fusable:
            span.set_attribute("fused", False)
            span.set_attribute("reason", "not_fusable")
            return expr

        catalog_tags_set = frozenset(CatalogTag)

        fused_caches = set()

        def fuse(expr):
            return replace_nodes(replacer, expr, stop=fused_caches.__contains__)

        def replacer(node, kwargs):
            if kwargs:
                node = node.__recreate__(kwargs)
            match node:
                case CachedNode():
                    # fusing changes how the rows are computed, not which rows:
                    # every cache in a fused expression stays keyed as unfused
                    node = node.copy(
                        parent=fuse(node.parent).to_expr(), keyed_on=node.key_parent
                    )
                    fused_caches.add(node)
                    return node
                case CacheTag():
                    # a pinned cache reads its file; the expression it keeps is
                    # what its key was computed on, so fusing leaves it alone
                    fused_caches.add(node)
                    return node
                case HashingTag() if node.metadata.get("tag") in catalog_tags_set:
                    match node.parent:
                        case RemoteTable():
                            return node.parent.remote_expr.op()
                        case _:
                            return node.parent
                case RemoteTable():
                    # RemoteTable_B: _ensure_remote can't see through the
                    # HashingTag to RemoteTable_A, so _bind_one wraps it
                    # again. Fuse this redundant layer by stripping the
                    # inner tag.
                    inner = node.remote_expr.op()
                    match inner:
                        case HashingTag() if (
                            inner.metadata.get("tag") in catalog_tags_set
                        ):
                            return fuse(inner.to_expr())
                        case _:
                            return node
                case _:
                    return node

        result = fuse(expr).to_expr()
        retained = walk_nodes(RemoteTable, result) or ()
        # a cache's parent runs as its own query, which backend discovery on
        # the expression above the cache does not see
        cached = walk_nodes(CachedNode, result) or ()
        payloads = (
            result,
            *(cn.parent for cn in cached),
            *(rt.remote_expr for rt in retained),
        )
        if any(map(_reads_span_backends, payloads)):
            # A deferred read registers on its own connection, so reads spread
            # over several connections need the stripped RemoteTables to move
            # their rows into one backend. Tables already in one database do not.
            span.set_attribute("fused", False)
            span.set_attribute("reason", "multiple_backends")
            return expr
        span.set_attribute("fused", True)
        # #2133: bundled (relocated) reads are already resolved before fuse runs.
        # `_resolve_source` loads each source entry via `load_expr`, rewriting its
        # reads to absolute paths under that entry's extract dir (kept alive for
        # the fused expr; see `_pin_extract_dir_lifetime`), so no guard is needed.
        return result
