from __future__ import annotations

import base64
import contextlib
import datetime
import functools
import json
import operator
import os
import pathlib
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterator

import toolz
import yaml12
from attr import (
    evolve,
    field,
    frozen,
)
from attr.validators import (
    instance_of,
    is_callable,
    optional,
    or_,
)

import xorq
import xorq.vendor.ibis as ibis
import xorq.vendor.ibis.expr.types as ir
from xorq.backends._lazy import LazyBackend
from xorq.caching import (
    ParquetCache,
    ParquetSnapshotCache,
    ParquetTTLSnapshotCache,
    SnapshotStrategy,
)
from xorq.common.compat import StrEnum
from xorq.common.constants import REMOTE_SCHEMES
from xorq.common.enums import BackendName
from xorq.common.exceptions import (
    UnboundExpressionError,
    XorqError,
)
from xorq.common.utils.caching_utils import _ConnectConfig, get_xorq_cache_dir
from xorq.common.utils.dasher import tokenize
from xorq.common.utils.defer_utils import (
    is_multi_read_path,
    relocatable_read_path,
    relocatable_read_path_str,
)
from xorq.common.utils.file_utils import (
    normalize_read_path_md5sum,
)
from xorq.common.utils.graph_utils import (
    BACKEND_LEAF_NODE_TYPES,
    _node_cons,
    exclusively_pinned_leaves,
    find_all_sources,
    opaque_ops,
    recreate_opaque,
    replace_nodes,
    replace_sources,
    walk_nodes,
)
from xorq.common.utils.name_utils import get_uid_prefix
from xorq.common.utils.node_utils import (
    change_read_table_name,
    plain_key,
    recreate,
    update_read_kwargs,
)
from xorq.common.utils.session_utils import is_in_memory_duckdb, is_session_held
from xorq.config import default_backend
from xorq.expr.api import deferred_read_parquet
from xorq.expr.relations import (
    CachedNode,
    CacheTag,
    Read,
    RemoteTable,
    key_form,
    relocate_cache,
    relocate_cache_tag,
)
from xorq.ibis_yaml.build_format import (
    BUILD_FORMAT_VERSION,
    check_build_format_version,
    parse_build_format_version,
)
from xorq.ibis_yaml.common import (
    Registry,
    TranslationContext,
    reachable_node_refs,
    translate_from_yaml,
    translate_to_yaml,
    warm_translate_to_yaml,
)
from xorq.ibis_yaml.config import config
from xorq.ibis_yaml.enums import (
    BundledSourceTypes,
    DocKey,
    DumpFiles,
    ExprKind,
    ReadKwarg,
    RefEnum,
    RegistryEnum,
    WritePhase,
)
from xorq.ibis_yaml.sql import find_relations, generate_sql_plans
from xorq.ibis_yaml.utils import freeze
from xorq.loader import _find_entry_point
from xorq.vendor.ibis.backends import BaseBackend
from xorq.vendor.ibis.backends.profiles import Profile
from xorq.vendor.ibis.common.collections import FrozenOrderedDict
from xorq.vendor.ibis.common.graph import Node
from xorq.vendor.ibis.expr.operations import (
    DatabaseTable,
    InMemoryTable,
    SQLQueryResult,
)
from xorq.vendor.ibis.expr.types.core import ExprMetadata, SqlQueries


@functools.cache
def _ensure_translate_registered():
    import xorq.ibis_yaml.translate  # noqa: PLC0415, F401


memory_backends = ("pandas", "duckdb", "datafusion", "xorq_datafusion")
table_like_ops = tuple(o for o in opaque_ops if issubclass(o, DatabaseTable))


def _is_relocatable_candidate(node: Any) -> bool:
    """Local-file Read that has not yet been marked ``relocatable``."""
    if not isinstance(node, Read):
        return False
    kw = dict(node.read_kwargs)
    if kw.get(ReadKwarg.relocatable, False):
        return False
    hash_path = kw.get(ReadKwarg.hash_path)
    if hash_path is None or is_multi_read_path(hash_path):
        return False
    return not str(hash_path).startswith(REMOTE_SCHEMES)


def _bundles_database_table(node: DatabaseTable) -> bool:
    """Whether a build bundles *node*'s data rather than naming the table.

    True for a table of a memory backend, file-backed duckdb included, and
    for a ``temp`` or ``main`` table of an in-memory sqlite database, which a
    load could not find by name. A sqlite table in an attached file database
    stays named, so the loaded build reads the file's current rows; so does a
    ``temp`` table on a file database, whose reload would write into the file.
    """
    backend = node.source
    return backend.name in memory_backends or (
        backend.name == BackendName.SQLITE
        and backend.holds_in_session(node.name, node.namespace.database)
    )


def _is_relocatable_read(node: Any) -> bool:
    """Return True if *node* is a Read already marked ``relocatable``."""
    if not isinstance(node, Read):
        return False
    return any(k == ReadKwarg.relocatable and v for k, v in node.read_kwargs)


def _prepare_relocatable_reads(expr: ir.Expr, *, mark: bool) -> ir.Expr:
    """Mark local-file reads relocatable and bake their bundled ``read_path`` in.

    One pre-hash pass (before ``canonicalize_expr``): ``read_path`` is normally
    injected by the write phase, which is too late for the build hash, so a fresh
    build would be named differently from every later load+rebuild. Baking the
    content-derived ``read_path`` here -- it equals the write-phase value exactly
    -- keeps a relocated build load+rebuild hash-stable.

    ``mark`` (i.e. ``--relocate-reads``) flips local-file candidates to
    ``relocatable=True``; reads already relocatable (e.g.
    ``deferred_read_parquet(relocatable=True)``) get ``read_path`` baked whether
    or not ``mark`` is set. Note this pass only ever *adds* relocation: there is
    deliberately no un-marking branch, because relocation is lossy -- it replaces
    a read's original path with a content hash, so once relocated the source
    location is gone and ``mark=False`` cannot recover a lean, machine-local read.
    When ``mark=True``, pinned cache reads (exclusively under a ``CacheTag``) are
    bundled into the build alongside regular reads, making the pinned artifact
    self-contained. When ``mark=False``, pinned reads are skipped and remain
    portable via ``base_path`` relocation (``relocate_cache_tag``). DAG-shared
    reads also live on a non-pinned branch, so they are not exclusively pinned
    and are always marked.
    """
    if not mark:
        # mark=False never *marks* reads relocatable; it only bakes read_path into
        # reads that are already relocatable but haven't had it baked yet. If none
        # qualify, the pass is a structural no-op, so skip both the pinned-leaf
        # walk and the full replace_nodes rebuild. This is the hot
        # relocate_reads=False path -- every fuse/bind and Catalog.add build hits
        # it, and the vast majority carry no already-relocatable reads. (The scan
        # spans all reads, including pinned ones the rebuild would skip; that only
        # ever makes us do a no-op rebuild we could have skipped, never skip a
        # bake that was needed.)
        if not any(
            _is_relocatable_read(node)
            and ReadKwarg.read_path not in dict(node.read_kwargs)
            for node in walk_nodes(Read, expr)
        ):
            return expr
    pinned = frozenset() if mark else exclusively_pinned_leaves(expr, (Read,))

    def _relocate(node, kwargs):
        if isinstance(node, Read) and node not in pinned:
            kw = dict(node.read_kwargs)
            marking = mark and _is_relocatable_candidate(node)
            baking = _is_relocatable_read(node) and ReadKwarg.read_path not in kw
            if marking or baking:
                # Internal invariant (not user input): make_read_kwargs sets
                # hash_path for every path-based read, and a relocatable read is
                # always path-based, so absence means a malformed / hand-built node.
                assert ReadKwarg.hash_path in kw, "relocatable Read must have hash_path"
                read_kwargs = node.read_kwargs
                overrides = {}
                if marking:
                    read_kwargs += ((ReadKwarg.relocatable, True),)
                    overrides["normalize_method"] = normalize_read_path_md5sum
                read_kwargs = update_read_kwargs(
                    read_kwargs,
                    (
                        (
                            ReadKwarg.read_path,
                            relocatable_read_path_str(kw[ReadKwarg.hash_path]),
                        ),
                    ),
                )
                # Read is a graph leaf, so replace_nodes passes empty kwargs here
                # and recreate can override the node's own args directly.
                return recreate(node, read_kwargs=read_kwargs, **overrides)
        return node.__recreate__(kwargs) if kwargs else node

    op = replace_nodes(_relocate, expr.op())
    return op.to_expr()


def _to_yaml_safe(data):
    if isinstance(data, (RefEnum, RegistryEnum)):
        return data.name
    elif isinstance(data, FrozenOrderedDict):
        return _to_yaml_safe(dict(data))
    elif isinstance(data, ibis.Schema):
        # same spelling as dasher._relations._declarative, which keys a Read on it
        return {name: str(dtype) for name, dtype in zip(data.names, data.types)}
    elif isinstance(data, (pathlib.PurePath, StrEnum)):
        return str(data)
    elif isinstance(data, (datetime.date, datetime.time)):
        # a temporal nested in a struct literal reaches here raw; the yaml
        # writer refuses it, and Literal's loader coerces the iso string back.
        # Keyed on type, not on position: only Literal and NamedScalarParameter
        # loaders coerce back, so a temporal elsewhere loads as str (and pd.NaT,
        # a datetime, writes "NaT", which the loader refuses)
        return data.isoformat()
    elif isinstance(data, bytes):
        # a binary literal value reaches here raw; Literal's loader decodes it
        return base64.b64encode(data).decode("ascii")
    elif isinstance(data, dict):
        return {k: _to_yaml_safe(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return [_to_yaml_safe(v) for v in data]
    return data


def read_build_format_version(artifact_store: ArtifactStore) -> int:
    """The build format version a build records; see ``parse_build_format_version``."""
    return parse_build_format_version(
        artifact_store.get_path(DumpFiles.build_metadata).read_bytes()
        if artifact_store.exists(DumpFiles.build_metadata)
        else None
    )


@frozen
class ArtifactStore:
    root_path = field(validator=instance_of(Path), converter=Path)

    def __attrs_post_init__(self):
        self.root_path.mkdir(parents=True, exist_ok=True)

    def get_path(self, *parts) -> pathlib.Path:
        return self.root_path.joinpath(*parts)

    def _read(self, read_f, *parts):
        path = self.get_path(*parts)
        with path.open("r") as f:
            return read_f(f)

    def read_yaml(self, *path_parts) -> Dict[str, Any]:
        return yaml12.read_yaml(self.get_path(*path_parts))

    def read_json(self, *path_parts) -> Dict[str, Any]:
        return self._read(json.load, *path_parts)

    def read_text(self, *path_parts) -> str:
        return self._read(operator.methodcaller("read"), *path_parts)

    @contextlib.contextmanager
    def _write(self, *path_parts):
        path = self.get_path(*path_parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            yield (path, f)

    def write_yaml(self, data: Dict[str, Any], *path_parts) -> pathlib.Path:
        with self._write(*path_parts) as (path, _):
            yaml12.write_yaml(_to_yaml_safe(data), path)
        return path

    def write_text(self, content: str, *path_parts) -> pathlib.Path:
        with self._write(*path_parts) as (path, f):
            f.write(content)
        return path

    def write_parquet(self, table, *path_parts) -> pathlib.Path:
        import pyarrow.parquet as pq  # noqa: PLC0415

        with self._write(*path_parts) as (path, f):
            pq.write_table(table, path)
        return path

    def copy_file(self, source: pathlib.Path, *path_parts: str) -> pathlib.Path:
        dest = self.get_path(*path_parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # rebuilding a relocated build into its own builds_dir can resolve a
        # bundled read's source to the very dest it would write (e.g. a no-op
        # pin, now that relocated builds are hash-stable); copy2 would raise
        # SameFileError, so skip the self-copy.
        if dest.exists() and source.resolve() == dest.resolve():
            return dest
        shutil.copy2(source, dest)
        return dest

    def exists(self, *path_parts) -> bool:
        return self.get_path(*path_parts).exists()

    def write_json(self, data: Dict[str, Any], *path_parts) -> pathlib.Path:
        return self.write_text(json.dumps(data, indent=2), *path_parts)

    def save_yaml(self, yaml_dict: Dict[str, Any], filename) -> pathlib.Path:
        return self.write_yaml(yaml_dict, filename)

    def load_yaml(self, filename) -> Dict[str, Any]:
        return self.read_yaml(filename)

    @staticmethod
    def get_expr_hash(expr) -> str:
        from xorq.common.utils.provenance_utils import (  # noqa: PLC0415
            get_expr_hash,
        )

        return get_expr_hash(expr)

    @classmethod
    def from_path_and_expr(cls, builds_dir, expr):
        return cls(root_path=builds_dir.joinpath(cls.get_expr_hash(expr)))


class YamlExpressionTranslator:
    @staticmethod
    def to_yaml(
        expr: ir.Expr,
        profiles=(),
        cache_dir=None,
        context: TranslationContext | None = None,
    ) -> Dict[str, Any]:
        """Translate *expr* to the expr.yaml document.

        Pass *context* to keep the translation for a later pass over the same
        graph (the build's lineage); it is then used in place of a fresh one,
        and *profiles* and *cache_dir* are ignored.
        """
        _ensure_translate_registered()
        if context is None:
            context = TranslationContext(
                profiles=freeze(dict(profiles)),
                cache_dir=cache_dir,
            )
        with SnapshotStrategy().normalization_context(expr):
            warm_translate_to_yaml(expr.op(), context)
            expr_dict = translate_to_yaml(expr, context)
            expr_dict = freeze(
                expr_dict
                | {
                    RefEnum.schema_ref: context.registry.register_schema(expr.schema())
                    if hasattr(expr, "schema")
                    else None,
                }
            )
            return freeze(
                {
                    DocKey.definitions: context.definitions,
                    DocKey.expression: expr_dict,
                }
            )

    @staticmethod
    def from_yaml(
        yaml_dict: Dict[str, Any],
        profiles=(),
    ) -> ir.Expr:
        _ensure_translate_registered()
        context = TranslationContext(
            registry=Registry(**yaml_dict.get(DocKey.definitions, {})),
            profiles=freeze(dict(profiles)),
        )
        expr_dict = freeze(yaml_dict[DocKey.expression])
        # translating children before parents keeps recursion depth bounded
        for node_ref in reachable_node_refs(context.registry, expr_dict):
            context.get_node(node_ref)
        return translate_from_yaml(expr_dict, context)


def _clone_backend_with_profile(backend, profile):
    """Shallow-copy a backend and assign a new profile; ``backend`` is left as
    it was.

    A backend that holds its connection in ``.con`` (sqlite, duckdb, postgres,
    snowflake, ...) is copied attribute by attribute, so the clone shares the
    original's connection and nothing connects. It shares the attributes as
    they are at clone time: state reached through them (the connection, its
    tables, a dict mutated in place) is shared, but an attribute either one
    rebinds later is that one's own. ``copy(backend)`` does not do that:
    ``BaseBackend.__reduce__`` rebuilds the backend from its profile, which
    opens a connection (a login on snowflake) that assigning ``.con``
    afterwards would drop without closing.

    A ``LazyBackend`` gets a new wrapper: around this same kind of clone of
    the backend it wraps if connected, unconnected otherwise.

    Other backends keep ``copy``: nothing on them says which state to share.
    Those are pandas, a backend that keeps its connection under another name
    (bigquery ``.client``, pyiceberg ``.catalog``) and most backends that
    have not connected yet.
    """
    from copy import copy  # noqa: PLC0415

    match backend:
        # first: isinstance(lazy, BaseBackend) asks its __class__, which
        # reports the wrapped backend's
        case LazyBackend():
            return backend.clone_with_profile(profile, _clone_backend_with_profile)
        case BaseBackend() if "con" in vars(backend):
            cloned = object.__new__(type(backend))
            vars(cloned).update(vars(backend))
        case _:
            cloned = copy(backend)
            # true only for a ``con`` outside the instance dict (a class
            # attribute or property); no in-tree backend has one, so no test
            # reaches the assignment
            if hasattr(backend, "con"):
                cloned.con = backend.con
    cloned._profile = profile
    return cloned


def _sanitize_generated_names(expr, normalize_method):
    """Replace auto-generated InMemoryTable/Read names with content-based names."""
    # InMemoryTable and Read are independent leaf nodes: renaming one cannot
    # affect the other, so a single walk collecting both is equivalent to
    # the previous two sequential walks.
    replacements = {}
    # Leave alone the leaves a pin's cache-key token already represents (those
    # exclusively under a CacheTag); sanitizing them would stat a possibly-
    # absent upstream source. DAG-shared leaves stay live -- see
    # exclusively_pinned_leaves, shared with _decompose_expr.
    pinned_leaves = exclusively_pinned_leaves(expr, (InMemoryTable, Read))
    for node in walk_nodes((InMemoryTable, Read), expr):
        if node in pinned_leaves:
            continue
        if isinstance(node, InMemoryTable):
            if prefix := get_uid_prefix(node.name):
                name = f"{prefix}{tokenize(recreate(node, name='name').to_expr())}"
                replacements[node] = recreate(
                    node, name=name, normalize_method=normalize_method
                )
        else:
            if prefix := get_uid_prefix(node.name):
                # relocatable reads keep their md5sum method; path-less reads
                # (no hash_path, e.g. API-backed) keep their registered
                # source-identity method -- the dumper-wide default is a
                # path normalizer and cannot apply to them
                read_nm = (
                    node.normalize_method
                    if (
                        _is_relocatable_read(node)
                        or ReadKwarg.hash_path not in dict(node.read_kwargs)
                    )
                    else normalize_method
                )
                table_name = f"{prefix}{tokenize(recreate(node, name='name', normalize_method=read_nm).to_expr())}"
                replacements[node] = recreate(
                    change_read_table_name(node, table_name=table_name),
                    normalize_method=read_nm,
                )
    op = expr.op()
    if replacements:
        op = replace_nodes(replace_from_mapping(replacements), op)
    return op.to_expr()


def canonicalize_expr(expr, read_normalize_method=normalize_read_path_md5sum):
    """Single normalization pass: deterministic names and canonical profile IDs.

    Both the YAML serialization path (ExprDumper) and the hashing path
    (xorq.common.utils.dasher.tokenize) should operate on a canonicalized expression so
    that build hashes are stable across sessions.
    """
    expr = _sanitize_generated_names(expr, read_normalize_method)
    expr = normalize_profiles(expr)
    return expr


def profile_content_key(profile: Profile) -> str:
    """Content-only identity of a `Profile`, ignoring the session-local `idx`.

    Shared by every place that needs to tell whether two `Profile`s describe
    the same underlying connection regardless of which session constructed
    them: `normalize_profiles` (canonical `idx` ordering), `hydrate_cons`
    (connection cache keying), and `combine._rebind_same_profile_sources`
    (same-profile backend rebinding). Delegates to `Profile.content_hash`,
    which also backs `hash_name` -- one computation, not two.
    """
    return profile.content_hash


def normalize_profiles(expr):
    """Rewrite the expression graph so Profile.idx values are canonical.

    Session-global sequential IDs (Profile.idx) leak into hash_name, YAML,
    and the build hash.  This function sorts profiles by their content-only
    hash (idx excluded) and assigns idx = 0, 1, 2, … in that order.

    Returns a **new** expression with cloned backends whose ``con`` is
    shared with the originals — the original expression and its backends
    are not mutated.
    """
    backends = _serialized_sources(expr)
    if not backends:
        return expr

    def content_key(backend):
        return profile_content_key(
            backend._profile  # xorq-style: disable=protected-access
        )

    # sort by content hash → deterministic canonical order
    # Python sort is stable so backends with the same content hash
    # preserve their discovery order from find_all_sources
    sorted_backends = sorted(backends, key=content_key)

    # build id(old_backend) → cloned_backend mapping
    source_mapping = {}
    for canonical_idx, backend in enumerate(sorted_backends):
        if backend._profile.idx != canonical_idx:
            canonical_profile = backend._profile.clone(idx=canonical_idx)
            source_mapping[id(backend)] = _clone_backend_with_profile(
                backend, canonical_profile
            )

    if not source_mapping:
        return expr

    return replace_sources(source_mapping, expr)


def _serialized_sources(expr: ir.Expr) -> tuple:
    """Every backend expr.yaml names, in discovery order.

    expr.yaml writes a fused cache's ``keyed_on``, which source discovery does
    not walk (it is never executed), so its backends are found on the
    expression's key form as well.
    """
    return tuple(
        toolz.unique(
            (*find_all_sources(expr), *find_all_sources(key_form(expr))), key=id
        )
    )


def dehydrate_cons(cons):
    dehydrated = dict(
        sorted(
            (
                profile.hash_name,
                profile.as_dict()
                | {
                    "kwargs_tuple": dict(profile.as_dict()["kwargs_tuple"]),
                },
            )
            for profile in (con._profile for con in cons)
        )
    )
    return dehydrated


def _contains_bytes(value: Any) -> bool:
    if isinstance(value, bytes):
        return True
    elif isinstance(value, dict):
        return any(map(_contains_bytes, value.values()))
    elif isinstance(value, (list, tuple)):
        return any(map(_contains_bytes, value))
    return False


def _refuse_bytes_profile_kwargs(profiles: dict) -> None:
    # _to_yaml_safe writes bytes as base64 for literal values; a bytes
    # connection kwarg (e.g. a DER private key) is a secret, so it must not
    # reach profiles.yaml in a reversible encoding
    for hash_name, profile in profiles.items():
        for key, value in profile["kwargs_tuple"].items():
            if _contains_bytes(value):
                raise TypeError(
                    f"profile {hash_name!r}: connection kwarg {key!r} holds "
                    "bytes, which a build does not write to profiles.yaml"
                )


# Leaves that only name a table on their backend's connection. Any other
# leaf that holds a backend (a Read, RemoteTable, CachedNode, TeeNode, ...)
# creates or registers a table there when it runs.
# Accepted unpinned: SQLQueryResult's place here (dropping it costs only an
# extra connection for a .sql() leaf), SessionPool.key's backend_cls (two
# classes binding identical kwargs), is_sharing's pool-membership clause
# (matters only with two pools), and XORQ_SESSION_POOL taking click's
# boolean values (any other value exits 2).
_SESSION_NEUTRAL_LEAVES = (DatabaseTable, SQLQueryResult)


# eq=False: a pool is equal only to itself, and hashes by identity
@frozen(eq=False)
class SessionPool:
    """One connection per connection content, shared by the backends of every
    load made through it, for as long as the ``with`` block lasts.

    Pass it where a load takes ``con_cache``::

        with SessionPool() as pool:
            expr = catalog.load("entry", con_cache=pool)
            expr.execute()

    A load's profiles that differ only in ``idx`` (a composed entry records
    one per upstream load) then connect once -- one login, on snowflake.
    Each profile still gets a backend object of its own on the pooled
    connection, so fuse and streaming see as many backends as without the
    pool. Profiles are matched by what they connect with (``_ConnectConfig``:
    the connect arguments bound, normalised and ``${ENV}``-resolved, without
    connecting) and by process, so what a forked child loads never uses its
    parent's connection (a backend handed out before the fork still does, as
    without the pool) and two profiles reading different environment values
    never share.

    Every backend shares unless:

    - its class sets ``supports_shared_sessions = False`` (postgres and
      redshift: interleaved streams on one psycopg connection are unsafe);
    - its profile holds its tables in the session (pandas, datafusion,
      in-memory sqlite or duckdb): two such profiles are two databases,
      however equal their arguments, so each keeps its own;
    - it keeps its connection somewhere other than ``.con`` (bigquery
      ``.client``, pyiceberg ``.catalog``): nothing says what to share, so
      each profile connects as without the pool;
    - the load is lazy (``lazy=True``): it connects on first use.

    A backend may take a handle of its own on the pooled session
    (``BaseBackend._on_share``): duckdb serves one pending result per
    connection, so each of its sharers runs on its own cursor, a client
    context with its own TEMP objects.

    A backend on the pooled connection itself that would create a table
    there when it runs (a ``Read``'s temporary table, a ``RemoteTable``
    target, a cache, a tee) reconnects on a connection of its own as the
    load finishes (``privatise``): two of them could otherwise create the
    same name on one session. That covers the leaves a load reads, not the
    ``RemoteTable`` that ``catalog.bind`` wraps a whole load in afterwards:
    it stays on the pooled connection, under a fresh generated name, so it
    meets no other table's. One on a handle of its own creates its TEMP
    objects there and keeps sharing. A memtable with an explicit name still
    registers on the pooled connection: two different memtables given one
    name in two expressions run through one pool would see one table (within
    one expression the registered-name check raises).

    The pool owns what it opened: leaving the ``with`` block closes each
    pooled connection, each per-sharer handle, each private connection
    ``privatise`` opened and each ``host``, once. ``disconnect()`` on a
    sharer leaves the session open for the others; ``reconnect()`` on one gives it a
    connection of its own, which its caller closes. A backend used after the
    block has a closed connection. A connection ``get_con`` returns unpooled
    (session-held, opted out, lazy, or kept outside ``.con``) is not the
    pool's to close: an in-memory duckdb load's own connection, for one,
    stays open after the block, as without a ``con_cache``.
    """

    _shared: dict = field(factory=dict, init=False, repr=False)
    _handles: list = field(factory=list, init=False, repr=False)
    _private: list = field(factory=list, init=False, repr=False)
    _hosts: dict = field(factory=dict, init=False, repr=False)

    def __enter__(self) -> SessionPool:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    @staticmethod
    def config(profile: Profile) -> _ConnectConfig:
        """What ``profile`` connects with; never connects."""
        return _ConnectConfig.from_backend(profile.get_con(lazy=True))

    @classmethod
    def key(cls, profile: Profile) -> tuple:
        """The pool key of ``profile`` in this process; never connects."""
        config = cls.config(profile)
        return (config.backend_cls, config.kwargs_tuple, os.getpid())

    def get_con(self, profile: Profile, lazy: bool = False) -> BaseBackend:
        """A backend for ``profile``: on the pooled connection where it may share."""
        backend_cls = _find_entry_point(profile.con_name).load().Backend
        match (lazy, backend_cls.supports_shared_sessions):
            case (False, True) if not is_session_held(self.config(profile)):
                return self._share(profile)
            case _:
                return profile.get_con(lazy=lazy)

    def _share(self, profile: Profile) -> BaseBackend:
        key = self.key(profile)
        if key not in self._shared:
            primary = profile.get_con()
            if "con" not in vars(primary):
                # the connection lives elsewhere: this profile, and each
                # later one of its content, connects as without the pool
                return primary
            self._shared[key] = primary
        primary = self._shared[key]
        recorded = primary._profile  # xorq-style: disable=protected-access
        # a profile of its own, as connecting gives each backend: equal
        # content, a fresh idx, so no two of these backends compare equal
        sharer = _clone_backend_with_profile(
            primary,
            Profile(con_name=recorded.con_name, kwargs_tuple=recorded.kwargs_tuple),
        )
        sharer._on_share()  # xorq-style: disable=protected-access
        if sharer.con is not primary.con:
            self._handles.append((os.getpid(), sharer.con))
        # what SQLBackend.disconnect leaves open, and is_sharing looks for
        sharer._session_pool_con = sharer.con  # xorq-style: disable=protected-access
        return sharer

    def host(self, profile: Profile) -> BaseBackend:
        """A connection of ``profile``'s content that no load hydrates from,
        kept for the pool's life: ``catalog.bind`` wraps an in-memory duckdb
        load on it, since the query over that load cannot run on the
        connection its payload streams from. Closed with the pool."""
        key = self.key(profile)
        if key not in self._hosts:
            self._hosts[key] = profile.get_con()
        return self._hosts[key]

    def _pooled_cons(self) -> tuple:
        return (
            *(primary.con for primary in self._shared.values()),
            *(con for _, con in self._handles),
        )

    def is_sharing(self, backend: BaseBackend) -> bool:
        """Whether ``backend`` is on this pool's connections, as handed out."""
        # through vars: asking a lazy backend for an attribute connects it
        con = vars(backend).get("_session_pool_con")
        return (
            con is not None
            and vars(backend).get("con") is con
            and any(con is pooled for pooled in self._pooled_cons())
        )

    def _on_pooled_connection(self, backend: BaseBackend) -> bool:
        """Whether ``backend`` shares the pooled connection itself, not a
        handle of its own ``_on_share`` took."""
        con = vars(backend).get("con")
        return self.is_sharing(backend) and any(
            con is primary.con for primary in self._shared.values()
        )

    def privatise(self, expr: ir.Expr) -> None:
        """Give each backend of ``expr`` on the pooled connection itself that
        creates tables when it runs a connection of its own; see the class
        docstring."""
        leaves = walk_nodes(BACKEND_LEAF_NODE_TYPES, expr)
        creating = {
            id(backend): backend
            for leaf in leaves
            if type(leaf) not in _SESSION_NEUTRAL_LEAVES
            for backend in _node_cons(leaf)
            if self._on_pooled_connection(backend)
        }
        for backend in creating.values():
            backend.reconnect()
            self._private.append((os.getpid(), backend))

    def close(self) -> None:
        """Close each connection this process opened through the pool, once;
        a parent process's are the parent's to close."""
        pid = os.getpid()
        handles = tuple(con for owner, con in self._handles if owner == pid)
        backends = (
            *(
                primary
                for (*_, key_pid), primary in self._shared.items()
                if key_pid == pid
            ),
            *(backend for owner, backend in self._private if owner == pid),
            *(host for (*_, key_pid), host in self._hosts.items() if key_pid == pid),
        )
        self._shared.clear()
        self._hosts.clear()
        self._handles.clear()
        self._private.clear()
        # every one is closed even if one raises; the first error propagates.
        # ExitStack runs callbacks last-in first-out: handles before the
        # connections they were taken from.
        with contextlib.ExitStack() as stack:
            for backend in backends:
                stack.callback(backend.disconnect)
            for con in handles:
                stack.callback(con.close)


class ConCacheDuckDBWarning(UserWarning):
    """A ``Catalog.load`` / ``bind`` caller passed ``con_cache`` and
    `hydrate_cons` gave an in-memory duckdb profile its own connection
    instead of sharing it."""


_CON_CACHE_DUCKDB_MESSAGE = (
    "con_cache does not share in-memory duckdb connections: duckdb streams "
    "one result per connection, so two loads reading through one connection "
    "would cut each other's streams; each such load gets its own connection"
)


def hydrate_cons(
    hash_to_profile_kwargs: dict,
    lazy: bool = False,
    con_cache: dict | SessionPool | None = None,
    cons: dict | None = None,
) -> dict:
    """Reconstruct connections from their dumped profile kwargs.

    cons : dict[str, BaseBackend] | None
        Connections to use as they are, by the profile name they were dumped
        under, in place of connecting those profiles. Every other profile is
        hydrated as without it: a build loading itself passes its own
        connections, so a profile maps to one connection as in a run.

    con_cache : dict[str, BaseBackend] | None
        When given, connections are shared across calls by profile *content*
        (con_name + kwargs, matching `normalize_profiles`'s own comparison --
        `idx` is session-local and excluded): a caller loading several builds
        that share a same-config connection (e.g. `join_builds`/`union_builds`
        loading each side) gets one connection object per distinct config
        instead of a fresh one per build, the way a single `load_expr` call
        already shares one connection across every read in that build. Pass
        the *same* dict across those calls; leave it `None` (the default) for
        an unrelated single load, which keeps today's per-call behavior.
        A `SessionPool` instead gives each profile a backend of its own on
        a shared connection; see its docstring.

        An unnamed in-memory duckdb connection (``database=":memory:"``, see
        `is_in_memory_duckdb`) is not shared through ``con_cache``: each load
        connects its own, since two loads' remote streams on one duckdb
        connection cannot both be open -- duckdb streams one result per
        connection. Each is still held in ``con_cache``, under a key of its
        own that no load reads, so the dict's owner closes it with the rest.
        Two exceptions share as before: a named in-memory database
        (``":memory:<name>"``) and a connection the caller placed under a
        profile's content key itself. A file-backed duckdb profile shares like
        any other. ``Catalog.load`` / ``bind`` warn (`ConCacheDuckDBWarning`);
        this function does not, so neither does ``load_expr(con_cache=)``:
        its internal callers (catalog join/union, join_builds/union_builds,
        rebase) did not ask to share.
    """

    def kwargs_to_con(kwargs):
        match dct := dict(kwargs):
            case {"kwargs_tuple": dict()}:
                dct["kwargs_tuple"] = tuple(dct["kwargs_tuple"].items())
            case _:
                dct["kwargs_tuple"] = tuple(map(tuple, dct["kwargs_tuple"]))
        profile = Profile(**dct)
        match con_cache:
            case None:
                return profile.get_con(lazy=lazy)
            case SessionPool():
                return con_cache.get_con(profile, lazy=lazy)
            case _:
                pass
        key = profile_content_key(profile)
        match (key in con_cache, is_in_memory_duckdb(profile)):
            case (False, True):
                con = profile.get_con(lazy=lazy)
                # held for the dict's owner to close, under a key no load reads
                con_cache[f"unshared:{key}:{id(con)}"] = con
                return con
            case (False, False):
                con_cache[key] = profile.get_con(lazy=lazy)
            case _:
                pass
        return con_cache[key]

    cons = cons or {}
    profiles = {
        name: cons[name] if name in cons else kwargs_to_con(kwargs)
        for name, kwargs in hash_to_profile_kwargs.items()
    }
    return profiles


def make_read_op(parquet_path, read_kwargs, con=None):
    if con is None:
        con = default_backend()
    # keys land in the op's read_kwargs verbatim, so strip any StrEnum members
    read_kwargs = {plain_key(name): value for name, value in read_kwargs.items()}
    op = deferred_read_parquet(parquet_path, con, **read_kwargs).op()
    args = dict(zip(op.__argnames__, op.__args__))
    op = op.__recreate__(args)
    return op


def _stub_catalog_sources(expr: ir.Expr) -> tuple[ir.Expr, frozenset[str]]:
    """Replace each catalog source's RemoteTable with a table of the same name.

    For SQL extraction only, so an entry records its own queries and not its
    upstream entries': the stand-in keeps the RemoteTable's
    name, schema and connection, so the entry's queries still read from the
    same placeholder name, but there is no upstream expression behind it to
    generate queries for. Returns the stubbed expression and the stubbed names.
    """
    from xorq.common.utils.lineage_utils import (  # noqa: PLC0415
        catalog_source_remote_tables,
    )

    sources = catalog_source_remote_tables(expr)

    def replacer(node, kwargs):
        match node:
            case RemoteTable() if node in sources:
                return DatabaseTable(
                    name=node.name,
                    schema=node.schema,
                    source=node.source,
                    namespace=node.namespace,
                )
            case _ if kwargs:
                return node.__recreate__(kwargs)
            case _:
                return node

    if not sources:
        return expr, frozenset()
    stubbed = replace_nodes(replacer, expr, stop=sources.__contains__).to_expr()
    return stubbed, frozenset(source.name for source in sources)


def _extract_sql_queries(expr: ir.Expr, kind: ExprKind) -> SqlQueries:
    """Extract (name, engine, sql, relations) tuples from an expression for caching.

    Only this entry's own queries: a catalog source is a leaf whose name the
    queries still read from, and no relation names it (``_stub_catalog_sources``).
    """
    from xorq.expr.api import _remove_tag_nodes, bind_params  # noqa: PLC0415
    from xorq.expr.api import to_sql as xorq_to_sql  # noqa: PLC0415
    from xorq.expr.operations import NamedScalarParameter  # noqa: PLC0415

    stubbed, source_names = _stub_catalog_sources(expr)

    def own(relations):
        return tuple(r for r in relations if r not in source_names)

    clean = _remove_tag_nodes(stubbed)
    # Bind named params to their defaults so SQL generation doesn't see them.
    # bind_params walks across RemoteTable, so params behind into_backend bind
    # too; a param without a default raises ValueError, which the caller treats
    # as "no SQL to record".
    if walk_nodes(NamedScalarParameter, clean):
        clean = bind_params(clean, {})
    match kind:
        case ExprKind.UnboundExpr:
            sql = str(xorq_to_sql(clean)).strip()
            return (
                (("main", "xorq_datafusion", sql, own(find_relations(clean))),)
                if sql
                else ()
            )
        case _:
            sql_plans, deferred_reads = generate_sql_plans(clean)
            return tuple(
                (
                    name,
                    info.get("engine", "?"),
                    info.get("sql", "").strip(),
                    own(info.get("relations", ())),
                )
                for mapping in (
                    sql_plans.get("queries", {}),
                    deferred_reads.get("reads", {}),
                )
                for name, info in mapping.items()
                if info.get("sql", "").strip()
            )


def _validate_normalize_method(instance: Any, attribute: Any, value: Any) -> None:
    # lock down: the build-time normalize_method must be serializable by name so
    # the resulting build loads across xorq versions (#2155).
    from xorq.ibis_yaml.normalize_registry import validate  # noqa: PLC0415

    validate(value)


@frozen
class WritePlan:
    """A single deferred write: where, how, when, and whether duplicates are safe.

    dedupable marks content-addressed paths (parquet, SQL files) whose repeated
    plans always write identical bytes, so dropping duplicates is lossless. Fixed
    singleton files are not dedupable and colliding on one signals a bug.
    """

    path = field(validator=instance_of(Path), converter=Path)
    writer = field(validator=is_callable())
    phase = field(validator=instance_of(WritePhase))
    dedupable = field(validator=instance_of(bool), default=False)

    @classmethod
    def build(
        cls,
        artifact_store: "ArtifactStore",
        write_fn: Callable[..., Path],
        payload: Any,
        path_parts: str | tuple[str, ...],
        *,
        phase: WritePhase = WritePhase.ARTIFACT,
        dedupable: bool = False,
    ) -> "WritePlan":
        """Build a WritePlan whose path and deferred writer share one path_parts.

        write_fn is an ArtifactStore method taking (payload, *path_parts); binding
        both the path and the writer to the same parts keeps them from drifting.

        phase defaults to ARTIFACT (order-independent metadata), the common case;
        content files that the expr YAML tokenizes pass phase=WritePhase.DATA.
        """
        parts = path_parts if isinstance(path_parts, tuple) else (path_parts,)
        path = artifact_store.get_path(*parts)
        writer = functools.partial(write_fn, payload, *parts)
        return cls(path, writer, phase, dedupable=dedupable)


@frozen
class ExprDumper:
    """
    expr: the expr to be built
    builds_dir: root directory where expr builds are stored
    cache_dir: optional directory for parquet cache files
    debug: when True, output SQL files and debug artifacts (sql.yaml, deferred_reads.yaml)
    relocate_reads: when True, copy local-file Read sources into the build artifact
    """

    expr = field(validator=instance_of(ir.Expr))
    builds_dir = field(validator=instance_of(Path), converter=Path, default="./builds")
    cache_dir = field(validator=optional(instance_of(Path)), factory=get_xorq_cache_dir)
    debug = field(validator=instance_of(bool), default=False)
    # Defaults True to match the CLI: bundle local-file reads so the build is
    # self-contained. The fuse/bind execute path resolves bundled reads too (the
    # extract dir is kept alive for the fused expr's lifetime); see #2133.
    relocate_reads = field(validator=instance_of(bool), default=True)
    read_normalize_method = field(
        validator=[is_callable(), _validate_normalize_method],
        default=normalize_read_path_md5sum,
    )

    def __attrs_post_init__(self) -> None:
        expr = _prepare_relocatable_reads(self.expr, mark=self.relocate_reads)
        expr = canonicalize_expr(expr, self.read_normalize_method)
        object.__setattr__(self, "expr", expr)
        attrname = "cache_dir"
        match value := getattr(self, attrname):
            case None:
                object.__setattr__(self, attrname, get_xorq_cache_dir())
            case Path():
                pass
            case _:
                object.__setattr__(self, attrname, Path(value))

    @functools.cached_property
    def artifact_store(self):
        return ArtifactStore.from_path_and_expr(self.builds_dir, self.expr)

    @functools.cached_property
    def expr_path(self):
        return self.artifact_store.root_path

    @property
    def expr_hash(self):
        return self.expr_path.name

    def _prepare_expr_file(
        self,
        expr: ir.Expr,
        profiles: dict,
        context: TranslationContext | None = None,
    ) -> WritePlan:
        path = self.artifact_store.get_path(DumpFiles.expr)
        # phase EXPR: translation tokenizes memtable parquets, which the DATA
        # phase must have written first
        writer = toolz.compose(
            functools.partial(self.artifact_store.save_yaml, filename=DumpFiles.expr),
            functools.partial(
                YamlExpressionTranslator.to_yaml,
                expr,
                profiles,
                self.cache_dir,
                context,
            ),
        )
        return WritePlan(path, writer, WritePhase.EXPR)

    def _prepare_sql_file(self, sql: str) -> WritePlan:
        filename = f"{tokenize(sql)[: config.hash_length]}.sql"
        return WritePlan.build(
            self.artifact_store,
            self.artifact_store.write_text,
            sql,
            filename,
            dedupable=True,
        )

    def _prepare_memtable(
        self, mt: InMemoryTable | DatabaseTable, which: BundledSourceTypes
    ) -> WritePlan:
        assert which in BundledSourceTypes
        table = mt.to_expr().to_pyarrow()
        return WritePlan.build(
            self.artifact_store,
            self.artifact_store.write_parquet,
            table,
            (which, f"{tokenize(table)}.parquet"),
            phase=WritePhase.DATA,
            dedupable=True,
        )

    def _prepare_relocatable_read(self, read_node: Read) -> WritePlan:
        kw = dict(read_node.read_kwargs)
        # Internal invariant; see the matching guard in _prepare_relocatable_reads.
        assert ReadKwarg.hash_path in kw, "relocatable Read must have hash_path"
        source_path = Path(kw[ReadKwarg.hash_path])
        return WritePlan.build(
            self.artifact_store,
            self.artifact_store.copy_file,
            source_path,
            relocatable_read_path(source_path),
            phase=WritePhase.DATA,
            dedupable=True,
        )

    def _prepare_sql_bundle(
        self,
        mapping: Dict[str, Any],
        collection_key: str,
        dump_file: DumpFiles,
    ) -> tuple[WritePlan, ...]:
        """Plan one SQL file per entry, plus the index YAML naming those files.

        mapping is name -> info dict carrying a "sql" key; each entry's SQL is
        spilled to its own content-addressed file and the info is rewritten to
        reference that file by name under collection_key in dump_file.
        """
        items = {}
        sql_file_plans = []
        for name, info in mapping.items():
            plan = self._prepare_sql_file(info["sql"])
            sql_file_plans.append(plan)
            items[name] = toolz.dissoc(info, "sql") | {"sql_file": plan.path.name}
        yaml_plan = WritePlan.build(
            self.artifact_store,
            self.artifact_store.write_yaml,
            {collection_key: items},
            dump_file,
        )
        return (*sql_file_plans, yaml_plan)

    @staticmethod
    def _make_build_metadata() -> str:
        import xorq.common.utils.logging_utils as lu  # noqa: PLC0415

        metadata = {
            "current_library_version": xorq.__version__,
            "metadata_version": BUILD_FORMAT_VERSION,
            "git_state": lu.get_git_state(hash_diffs=False)
            if lu._git_is_present()
            else None,
            "sys-version_info": tuple(sys.version_info),
        }
        metadata_json = json.dumps(metadata, indent=2)
        return metadata_json

    def _prepare_build_metadata_file(self) -> WritePlan:
        return WritePlan.build(
            self.artifact_store,
            self.artifact_store.write_text,
            self._make_build_metadata(),
            DumpFiles.build_metadata,
        )

    def _make_expr_metadata(
        self,
        expr,
        lineage_expr: ir.Expr,
        context: TranslationContext,
        bundled_from: tuple[tuple[Node, Node], ...] = (),
    ) -> Dict[str, Any]:
        """The expr_metadata.json payload for *expr*.

        Lineage is extracted from *lineage_expr*, the graph the build
        serialized to expr.yaml, in that translation's *context*, so lineage
        reuses the translation and its
        relation hashes are expr.yaml's ``node_hash`` values. *bundled_from*
        pairs each bundled read in that graph with the node it replaced, so
        lineage can still name a bundled file's original location.
        """
        from xorq.common.utils.lineage_utils import (  # noqa: PLC0415
            extract_lineage_dag,
        )

        with self._loaded_for_cache_key() as key_expr:
            metadata = ExprMetadata.from_expr(expr, key_expr=key_expr)
        try:
            sql_queries = _extract_sql_queries(expr, metadata.kind)
        except (ValueError, RuntimeError, KeyError, XorqError) as e:
            warnings.warn(
                f"Failed to extract SQL queries for caching: {e}",
                stacklevel=2,
            )
            sql_queries = ()
        lineage = extract_lineage_dag(
            lineage_expr,
            context=context,
            bundled_from=bundled_from,
        )
        metadata = evolve(metadata, sql_queries=sql_queries, lineage=lineage)
        return metadata.to_dict()

    @contextlib.contextmanager
    def _loaded_for_cache_key(self) -> Iterator[ir.Expr | None]:
        """This build as a load returns it, for its recorded cache key.

        A run keys what it loads, and a load is not the expression the build
        was handed: bundling can merge two reads of one file into one, and a
        bundled session table comes back as a table of that name.

        The load reuses the build's own connections, so nothing reconnects to
        a warehouse, except those holding a table the build bundles: the load
        rehydrates a bundled table on the connection it loads with (as a view
        of the bundle), which must not be the caller's. Each of those gets a
        connection of its own, opened lazily and closed on exit so no file
        stays held. The load leaves a bundled memtable's read
        registered on the process default backend, as any load does. Yields
        None, with a warning, if the build cannot be loaded here; the key is
        then the handed expression's.
        """
        bundling = {
            id(node.source)
            for node in walk_nodes(DatabaseTable, self.expr)
            if not isinstance(node, table_like_ops) and _bundles_database_table(node)
        }
        profiles = tuple(
            (con, con._profile)  # xorq-style: disable=protected-access
            for con in find_all_sources(self.expr)
        )
        # Accepted limit: no test pins that these open lazily, that they are
        # closed on exit, or that hydrate_cons uses ``cons``; each regression
        # (a reconnect, a held file handle) changes no key and no result.
        opened = {
            profile.hash_name: profile.get_con(lazy=True)
            for con, profile in profiles
            if id(con) in bundling
        }
        cons = {
            profile.hash_name: con
            for con, profile in profiles
            if id(con) not in bundling
        } | opened
        try:
            try:
                loaded = ExprLoader(self.expr_path, cons=cons).load_expr(
                    raise_on_unbound=False
                )
                # a table the load rehydrated through a lazy connection
                # belongs to the backend inside it, its sibling reads to the
                # wrapper: one source, as in a run, keys them alike. The
                # is_connected filter is defensive and no test reaches it: an
                # opened connection holds a bundled table, whose rehydration
                # connects it, and no load was found leaving one unconnected
                connected = {
                    id(con): con.connected_backend
                    for con in opened.values()
                    if con.is_connected
                }
                if connected:
                    loaded = replace_sources(connected, loaded)
            except Exception as e:  # noqa: BLE001
                warnings.warn(
                    f"Recording the cache key of the expression as built, not as "
                    f"loaded ({type(e).__name__}: {e}); a run may key it "
                    "differently.",
                    stacklevel=3,
                )
                loaded = None
            yield loaded
        finally:
            for con in opened.values():
                if con.is_connected:
                    con.disconnect()

    def _prepare_expr_metadata_file(
        self,
        expr: ir.Expr,
        lineage_expr: ir.Expr,
        context: TranslationContext,
        bundled_from: tuple[tuple[Node, Node], ...] = (),
    ) -> WritePlan:
        # lineage and expr.yaml share *context*, so either order translates
        # the graph once and writes the same files; phase METADATA, after
        # EXPR, lets lineage read translations rather than make them. No
        # output depends on the order.
        path = self.artifact_store.get_path(DumpFiles.expr_metadata)

        def write() -> Path:
            return self.artifact_store.write_json(
                self._make_expr_metadata(expr, lineage_expr, context, bundled_from),
                DumpFiles.expr_metadata,
            )

        return WritePlan(path, write, WritePhase.METADATA)

    def _prepare_profiles_file(self, profiles: dict) -> WritePlan:
        _refuse_bytes_profile_kwargs(profiles)
        return WritePlan.build(
            self.artifact_store,
            self.artifact_store.write_yaml,
            profiles,
            DumpFiles.profiles,
        )

    def _prepare_debug_info(self) -> tuple[WritePlan, ...]:
        sql_plans, deferred_reads = generate_sql_plans(self.expr)
        return (
            *self._prepare_sql_bundle(sql_plans["queries"], "queries", DumpFiles.sql),
            *self._prepare_sql_bundle(
                deferred_reads["reads"], "reads", DumpFiles.deferred_reads
            ),
        )

    def _replace_tables(self, expr):
        """Single-pass replacement of InMemoryTable and qualifying DatabaseTable nodes.

        Combines what were previously two separate walk_nodes + replace_nodes
        calls (_memtables_to_deferred_reads and _replace_inmemory_backend_tables)
        into one graph traversal and one replacement pass.

        Returns the expression, the data write plans, and each bundled read
        paired with the node it replaced.
        """
        plans = []
        replacements = {}
        for node in walk_nodes((InMemoryTable, DatabaseTable), expr):
            if isinstance(node, InMemoryTable):
                which = BundledSourceTypes.inmemory
                # The `inmemory` marker flags this Read for memtable
                # reconstruction on load; InMemoryTable data is deterministic,
                # so content-hash normalization keeps the YAML reproducible
                # across processes and rebuild timestamps.
                type_kwargs = {which: True}
                con_kwargs = {}
            elif _is_relocatable_read(node):
                plan = self._prepare_relocatable_read(node)
                # read_path via the single-source-of-truth helper (same one the
                # pre-hash bake pass uses) so the two stay byte-equal -- that
                # equality is what keeps a relocated build load+rebuild hash-stable
                read_path = relocatable_read_path_str(
                    dict(node.read_kwargs)[ReadKwarg.hash_path]
                )
                new_kwargs = update_read_kwargs(
                    node.read_kwargs,
                    (
                        (ReadKwarg.hash_path, plan.path),
                        (ReadKwarg.read_path, read_path),
                    ),
                )
                args = dict(zip(node.__argnames__, node.__args__)) | {
                    "read_kwargs": new_kwargs
                }
                plans.append(plan)
                replacements[node] = node.__recreate__(args)
                continue
            elif isinstance(node, table_like_ops) or not _bundles_database_table(node):
                continue
            else:
                which = BundledSourceTypes.database_table
                type_kwargs = {}
                con_kwargs = {"con": node.source}

            plan = self._prepare_memtable(node, which)
            dr_op = make_read_op(
                parquet_path=plan.path,
                read_kwargs={
                    ReadKwarg.table_name: node.name,
                    ReadKwarg.schema: node.schema,
                    **type_kwargs,
                    "normalize_method": normalize_read_path_md5sum,
                    ReadKwarg.read_path: str(Path(which, plan.path.name)),
                },
                **con_kwargs,
            )
            plans.append(plan)
            replacements[node] = dr_op
        op = expr.op()
        if replacements:
            op = replace_nodes(replace_from_mapping(replacements), op)
        bundled_from = tuple(
            (bundled, original) for (original, bundled) in replacements.items()
        )
        return op.to_expr(), tuple(plans), bundled_from

    @staticmethod
    def _execute_write_plans(plans: tuple[WritePlan, ...]) -> None:
        """Run every plan's writer, sorted by phase, after deduping paths.

        Content-addressed plans (dedupable) may target the same path more than
        once with byte-identical output, so extra copies are dropped. Any other
        path collision is a bug and raises rather than silently losing a writer.
        """
        by_path = toolz.groupby(operator.attrgetter("path"), plans)
        conflicts = tuple(
            f"{keeper.path}: non-dedupable collision "
            f"(phases {keeper.phase.name}, {other.phase.name})"
            for (keeper, *rest) in by_path.values()
            for other in rest
            if not (keeper.dedupable and other.dedupable)
        )
        if conflicts:
            raise ValueError(
                "conflicting non-dedupable write plans:\n" + "\n".join(conflicts)
            )
        keepers = (keeper for (keeper, *_) in by_path.values())
        for plan in sorted(keepers, key=operator.attrgetter("phase")):
            plan.writer()

    def dump_expr(self) -> str:
        # we will mutate the expr below
        expr = self.expr

        # write in-memory data to build dir (single walk + single replacement pass)
        expr, data_plans, bundled_from = self._replace_tables(expr)

        profiles = dehydrate_cons(_serialized_sources(expr))
        # expr.yaml and the lineage in expr_metadata.json share one translation
        # of the serialized graph: lineage then translates nothing again
        context = TranslationContext(
            profiles=freeze(dict(profiles)), cache_dir=self.cache_dir
        )
        plans = (
            *data_plans,
            self._prepare_expr_metadata_file(self.expr, expr, context, bundled_from),
            self._prepare_build_metadata_file(),
            self._prepare_profiles_file(profiles),
            # phase ordering guarantees this runs after the DATA parquets exist
            self._prepare_expr_file(expr, profiles, context),
        )
        if self.debug:
            # write SQL plan and deferred-read artifacts if debug enabled
            plans += self._prepare_debug_info()
        self._execute_write_plans(plans)
        return self.expr_path


@frozen
class ExprLoader:
    expr_path = field(validator=instance_of(Path), converter=Path)
    cache_dir = field(
        validator=optional(or_(instance_of(Path), instance_of(str))), default=None
    )
    # Shared with `hydrate_cons` -- see its docstring. `None` (the default)
    # keeps this load's connections private to it, matching prior behavior.
    con_cache = field(
        validator=optional(instance_of((dict, SessionPool))), default=None
    )
    # Connections to use as they are, by profile name -- see `hydrate_cons`.
    cons = field(factory=dict, validator=instance_of(dict))

    @property
    def expr_hash(self):
        return self.expr_path.name

    @functools.cached_property
    def artifact_store(self):
        return ArtifactStore(self.expr_path)

    def load_build(
        self,
        raise_on_unbound: bool = True,
        lazy: bool = False,
        read_only_parquet_metadata: bool = False,
    ) -> LoadedBuild:
        """Load the build, recording the bundled reads the load rehydrated.

        See :class:`LoadedBuild`: a lookup by a ``node_hash`` the build
        recorded (``--to-unbind-hash``) needs them.
        """
        check_build_format_version(read_build_format_version(self.artifact_store))
        profiles = hydrate_cons(
            self.artifact_store.load_yaml(DumpFiles.profiles),
            lazy=lazy,
            con_cache=self.con_cache,
            cons=self.cons,
        )
        yaml_dict = self.artifact_store.load_yaml(DumpFiles.expr)
        # only the unbound check reads the metadata: a build projecting its
        # cache key loads itself before writing it
        if (
            raise_on_unbound
            and self.artifact_store.read_json(DumpFiles.expr_metadata).get("kind")
            == ExprKind.UnboundExpr
        ):
            raise UnboundExpressionError(
                "expression is unbound; pass raise_on_unbound=False to load anyway"
            )
        expr = YamlExpressionTranslator.from_yaml(yaml_dict, profiles=profiles)
        match self.con_cache:
            case SessionPool() as pool:
                # before any Read resolves to a table on its connection
                pool.privatise(expr)
            case _:
                pass
        expr, rehydrated = self.rehydrate_bundled_reads(
            expr, self.expr_path, read_only_parquet_metadata=read_only_parquet_metadata
        )
        if self.cache_dir:
            expr = self.replace_base_path(expr, base_path=Path(self.cache_dir))
        return LoadedBuild(expr=expr, rehydrated=rehydrated)

    def load_expr(
        self,
        raise_on_unbound: bool = True,
        lazy: bool = False,
        read_only_parquet_metadata: bool = False,
    ):
        return self.load_build(
            raise_on_unbound=raise_on_unbound,
            lazy=lazy,
            read_only_parquet_metadata=read_only_parquet_metadata,
        ).expr

    @staticmethod
    def deferred_reads_to_memtables(
        loaded, expr_path, read_only_parquet_metadata=False
    ):
        (expr, _) = ExprLoader.rehydrate_bundled_reads(
            loaded, expr_path, read_only_parquet_metadata=read_only_parquet_metadata
        )
        return expr

    @staticmethod
    def rehydrate_bundled_reads(
        loaded, expr_path, read_only_parquet_metadata=False
    ) -> tuple[ir.Expr, tuple[tuple[Node, Read], ...]]:
        """Replace each bundled ``Read`` with what it stands for.

        Returns the expression and, for each read replaced by another node
        (a memtable, or a table on the read's backend), that node and the
        read as the build hashed it: its ``hash_path`` resolved under
        *expr_path*.
        """

        def resolved(dr):
            path = expr_path.joinpath(dict(dr.read_kwargs)[ReadKwarg.read_path])
            args = dict(zip(dr.__argnames__, dr.__args__)) | {
                "read_kwargs": update_read_kwargs(
                    dr.read_kwargs, ((ReadKwarg.hash_path, path),)
                )
            }
            return dr.__recreate__(args)

        def rehydrate(dr, node):
            kw = dict(dr.read_kwargs)
            if BundledSourceTypes.inmemory in kw:
                import pyarrow.parquet as pq  # noqa: PLC0415

                path = expr_path.joinpath(kw[ReadKwarg.read_path])
                df = (
                    pq.read_schema(path).empty_table().to_pandas()
                    if read_only_parquet_metadata
                    else default_backend().read_parquet(path).execute()
                )
                return ibis.memtable(df, schema=dr.schema, name=dr.name).op()
            relocatable = kw.get(ReadKwarg.relocatable, False)
            return node if relocatable else node.make_dt()

        resolved_reads = tuple(
            (dr, resolved(dr))
            for dr in walk_nodes(Read, loaded)
            if ReadKwarg.read_path in dict(dr.read_kwargs)
        )
        replacements = {dr: rehydrate(dr, node) for (dr, node) in resolved_reads}
        op = loaded.op()
        if replacements:
            op = replace_nodes(replace_from_mapping(replacements), op)
        rehydrated = tuple(
            (replacements[dr], node)
            for (dr, node) in resolved_reads
            if replacements[dr] != node
        )
        return op.to_expr(), rehydrated

    @staticmethod
    def replace_base_path(expr, base_path):
        parquet_cache_types = (
            ParquetCache,
            ParquetSnapshotCache,
            ParquetTTLSnapshotCache,
        )

        # replace_nodes (not op.replace) so the rewrite reaches CachedNodes
        # nested inside opaque sub-exprs like RemoteTable.remote_expr.
        def replacer(node, kwargs):
            cache = getattr(node, "cache", None)
            if isinstance(node, (CachedNode, CacheTag)) and isinstance(
                cache, parquet_cache_types
            ):
                if isinstance(node, CacheTag):
                    # A pinned cache is a frozen read; relocate it by re-pointing
                    # that read at the new base_path (the key is base_path-
                    # independent), so a pinned build is portable across cache dirs.
                    return relocate_cache_tag(node, base_path)
                evolved = relocate_cache(cache, base_path)
                return recreate(node, **((kwargs or {}) | {"cache": evolved}))
            return node.__recreate__(kwargs) if kwargs else node

        return replace_nodes(replacer, expr).to_expr()


@frozen
class LoadedBuild:
    """A loaded build, and the bundled reads its load rehydrated.

    expr.yaml stores each bundled table as a ``Read`` of its parquet; loading
    rehydrates the read (a memtable, or a table on the read's backend). The
    ``node_hash`` values expr.yaml and the build's lineage record are the
    stored nodes' hashes, so a rehydrated node, and every node above it,
    hashes differently on :attr:`expr`. :meth:`stored_nodes` maps each node
    back to the node expr.yaml stores for it, so a lookup by ``node_hash``
    (``find_by_expr_hash``'s *as_stored*) finds it. (Re-pointing parquet
    caches at ``cache_dir`` changes no ``node_hash``.)
    """

    expr = field(validator=instance_of(ir.Expr))
    # rehydrated node -> the bundled Read it replaced, hash_path resolved
    rehydrated = field(validator=instance_of(tuple), default=())

    def stored_nodes(self, expr: ir.Expr | None = None) -> dict[Node, Node]:
        """Map each node of *expr* to the node expr.yaml stores for it.

        *expr* defaults to :attr:`expr`; an expression derived from it (code
        applied, params bound, fused) works too, as far as it keeps the
        loaded nodes. A node maps to itself where nothing under it was
        replaced.
        """
        rehydrated = dict(self.rehydrated)
        if not rehydrated:
            # nothing was rehydrated: every node is as expr.yaml stores it
            return {}
        replaced: dict[Node, Node] = {}
        rebuilt: dict[Node, Node] = {}

        def replacer(op, kwargs):
            match rehydrated.get(op):
                case Read() as read:
                    made = read
                case _:
                    made = op.__recreate__(kwargs) if kwargs else op
            replaced[op] = made
            return made

        def recreate_recording(op, kwargs):
            # an opaque op (RemoteTable, CachedNode) is rebuilt after the
            # replacer returns it, its sub-expressions rewritten
            made = recreate_opaque(op, kwargs)
            rebuilt[op] = made
            return made

        replace_nodes(
            replacer,
            self.expr if expr is None else expr,
            recreate=recreate_recording,
        )
        return {op: rebuilt.get(made, made) for (op, made) in replaced.items()}


@functools.wraps(ExprLoader)
def load_expr(expr_path, **kwargs):
    raise_on_unbound = kwargs.pop("raise_on_unbound", False)
    lazy = kwargs.pop("lazy", False)
    read_only_parquet_metadata = kwargs.pop("read_only_parquet_metadata", False)
    expr_loader = ExprLoader(expr_path, **kwargs)
    return expr_loader.load_expr(
        raise_on_unbound=raise_on_unbound,
        lazy=lazy,
        read_only_parquet_metadata=read_only_parquet_metadata,
    )


def load_build(expr_path, **kwargs) -> LoadedBuild:
    """:func:`load_expr`, returning the :class:`LoadedBuild`."""
    raise_on_unbound = kwargs.pop("raise_on_unbound", False)
    lazy = kwargs.pop("lazy", False)
    read_only_parquet_metadata = kwargs.pop("read_only_parquet_metadata", False)
    return ExprLoader(expr_path, **kwargs).load_build(
        raise_on_unbound=raise_on_unbound,
        lazy=lazy,
        read_only_parquet_metadata=read_only_parquet_metadata,
    )


# todo: rename to dump_expr
@functools.wraps(ExprDumper)
def build_expr(expr, **kwargs):
    expr_dumper = ExprDumper(expr, **kwargs)
    expr_path = expr_dumper.dump_expr()
    return expr_path


@toolz.curry
def replace_from_to(from_, to_, node, kwargs):
    if node == from_:
        return to_
    elif kwargs:
        return node.__recreate__(kwargs)
    else:
        return node


@toolz.curry
def replace_from_mapping(mapping, node, kwargs):
    if node in mapping:
        return mapping[node]
    elif kwargs:
        return node.__recreate__(kwargs)
    else:
        return node
