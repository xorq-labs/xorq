from __future__ import annotations

import collections
import contextlib
import contextvars
import functools
import gc
import pathlib
import threading
import weakref
from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import toolz
from attr import field, frozen
from attr.validators import instance_of

from xorq.common.constants import NAME_ONLY_BACKEND_NAMES
from xorq.common.utils.dasher._relations import (
    lookup_view_normalizer,
    read_identity_kwargs,
)


if TYPE_CHECKING:
    from xorq_dasher import Hasher

    from xorq.expr.relations import Read
    from xorq.vendor.ibis import Expr
    from xorq.vendor.ibis.expr import operations as ops


# Per-outer-call memo for ``SnapshotStrategy.normalize_databasetable``.
# Mirrors ``_dt_normalize_memo`` in ``_relations.py`` but kept separate so
# snapshot-flavored DT results don't alias on the same ``dt`` key used by
# the global-hasher dispatcher.
_snapshot_dt_normalize_memo: contextvars.ContextVar[dict | None] = (
    contextvars.ContextVar("_xorq_snapshot_dt_normalize_memo", default=None)
)


def _lazy_default_key_prefix():
    from xorq.config import options  # noqa: PLC0415

    return options.get("cache.key_prefix")


def snapshot_normalize_read(read: Read) -> tuple:
    """Normalize Read for snapshot caching using path identity only, not file modification stats."""
    read_kwargs = dict(read.read_kwargs)
    if "hash_path" not in read_kwargs:
        # path-less Read (e.g. an API-backed source): the registered
        # normalize_method already yields declarative (stat-free) identity
        from xorq.common.utils.dasher._opaque import (  # noqa: PLC0415
            require_normalize_method,
        )

        return (
            "snapshot_normalize_read",
            read.schema,
            require_normalize_method(read)(read),
        )
    # Materialized build-bundle reads carry a content-hash-named read_path that is
    # stable across environments. Their hash_path is an absolute tmpdir path that
    # changes every run, so prefer read_path when available.
    read_path = read_kwargs.get("read_path")
    path = read_path if read_path is not None else read_kwargs["hash_path"]
    match path:
        case list() | tuple() if len(path) == 1:
            tpls = (("path", str(path[0])),)
        case list() | tuple():
            tpls = (("paths", tuple(str(p) for p in path)),)
        case str() | pathlib.Path():
            tpls = (("path", str(path)),)
        case _:
            raise NotImplementedError(f'Don\'t know how to deal with path "{path}"')
    tpls += read_identity_kwargs(read)
    return ("snapshot_normalize_read", read.schema, tpls)


def snapshot_keys_by_name(con: Any) -> bool:
    """Whether a snapshot key names *con* by its backend name, not its session.

    True for the name-only backends, and for an in-memory sqlite connection,
    which xorq_dasher's backend rule would key on ``id(con.con)``: an address
    that differs from process to process, and so does a build id over it.
    Such a sqlite key also carries the files it attached (``_attached_files``).
    ``SnapshotStrategy.normalize_backend`` keys by it, and the session-table
    refusals select by it, so a snapshot cache refuses two live sessions'
    same-named session-held tables of such a backend. ``get_expr_hash`` does
    not consult the refusals: two such tables get one build id, in one
    process or two.

    In-memory is read from the profile, as ``is_session_held`` reads it for
    the same tables. Reading ``con.name`` connects a lazy backend. The sqlite
    name test keeps a backend with no profile (xorq_flight) from being read.
    ``is_session_held`` implies this predicate today, so no test tells its use
    in ``_name_keyed_session_tables`` from its absence; it is there so a table
    the refusals select is one this predicate keys by name, should
    ``is_session_held`` change.
    """
    from xorq.common.enums import BackendName  # noqa: PLC0415
    from xorq.common.utils.session_utils import is_in_memory_sqlite  # noqa: PLC0415

    return con.name in NAME_ONLY_BACKEND_NAMES or (
        con.name == BackendName.SQLITE
        and is_in_memory_sqlite(con._profile)  # xorq-style: disable=protected-access
    )


def _attached_files(con: Any) -> tuple | None:
    """The ``(name, path)`` pairs an in-memory sqlite *con* attached, sorted.

    Its name key would otherwise be one for two connections that attach
    different files under one schema name and read a table there. They come
    from the profile, which ``attach`` updates; an ``ATTACH`` sent as SQL is
    not recorded there, and a relative path is kept as spelled. None for the
    name-only backends.

    They key the connection, not the table: attaching any file moves the key
    of every table on it, its in-memory main tables included, so a snapshot
    cached before the attach is not found after it.
    """
    from xorq.common.enums import BackendName  # noqa: PLC0415

    if con.name != BackendName.SQLITE:
        return None
    profile = con._profile  # xorq-style: disable=protected-access
    return tuple(sorted(dict(profile.kwargs_tuple).get("attached", ())))


def _name_keyed_session_tables(expr: Expr) -> tuple[ops.DatabaseTable, ...]:
    """The backend tables of *expr* whose snapshot key does not name a session.

    A backend keyed by name (``snapshot_keys_by_name``) normalizes to its
    name and, for in-memory sqlite, the files it attached
    (``_attached_files``), and a table to its name, schema and namespace, so
    where the session holds the data (``is_session_held``) nothing in the key
    says which session's table it is.
    """
    from xorq.common.utils.graph_utils import walk_nodes  # noqa: PLC0415
    from xorq.common.utils.session_utils import is_session_held  # noqa: PLC0415
    from xorq.vendor.ibis.expr import operations as ops  # noqa: PLC0415

    return tuple(
        dt
        for dt in walk_nodes(ops.DatabaseTable, expr)
        if lookup_view_normalizer(dt, snapshot=True) is None
        and snapshot_keys_by_name(dt.source)
        # read from the profile, as to_profile_name does: a lazy source stays
        # unconnected
        and is_session_held(dt.source._profile)  # xorq-style: disable=protected-access
    )


def refuse_session_table_collision(expr: Expr) -> None:
    """Refuse *expr* if two sessions hold a table it reads under one key.

    Their snapshot keys are equal, so a snapshot cache would serve the first
    table's rows for the second, and two expressions that differ only in
    which of the two tables sits where can get one key. This is the
    snapshot-key twin of the expr.yaml guard
    ``xorq.ibis_yaml.common._refuse_session_table_collision``.

    Like that guard, the check reads the profile, not the table, which errs
    both ways: one file read into two in-memory duckdb sessions under one
    name is refused, though both tables hold the same rows; and two TEMP
    tables of one name, on two connections to one duckdb file, are not,
    though each holds its own rows, so a snapshot cache can serve one's rows
    for the other.
    """
    from xorq.common.exceptions import SessionTableCollisionError  # noqa: PLC0415

    sources_by_key = toolz.valmap(
        lambda dts: frozenset(id(dt.source) for dt in dts),
        toolz.groupby(
            lambda dt: (
                dt.source.name,
                dt.name,
                dt.schema,
                dt.namespace,
                _attached_files(dt.source),
            ),
            _name_keyed_session_tables(expr),
        ),
    )
    match tuple(
        (key, sources) for key, sources in sources_by_key.items() if len(sources) > 1
    ):
        case ():
            return
        case (((backend_name, table, *_), sources), *_):
            raise SessionTableCollisionError(
                f"table {table!r} is held by {len(sources)} {backend_name}"
                " sessions in one expression, and a snapshot key names it by"
                " name, schema, namespace and, for in-memory sqlite, the files"
                " its connection attached, never by session, so a snapshot"
                " cache cannot keep them apart;"
                " give the tables distinct names or create them on one"
                " connection."
            )


def _table_identity(dt: ops.DatabaseTable) -> tuple:
    # what a name-keyed session table's snapshot key names it by
    return (dt.source.name, dt.name, dt.schema, dt.namespace)


@frozen
class LiveSource:
    """A live source of a snapshot key's table, as the process record holds it.

    ``ref`` is a weakref to the source, so the record never keeps a session
    alive, and a source whose id is reused after collection is never taken
    for the one recorded. ``token`` is reserved for a source's content token:
    no caller sets it yet, so every entry holds ``None`` and no claim
    compares it.
    """

    ref = field(validator=instance_of(weakref.ref))
    token = field(default=None)

    def live_source(self) -> Any:
        return self.ref()


class LiveSourceRecord:
    """Which live source produced each snapshot key, in this process.

    A snapshot key names a session-held table by backend, name, schema and
    namespace, never by session or data, by design: across processes a
    re-run that holds the table with new data is the same source, changed,
    and is served the snapshot already written. Within one process, two
    sessions alive at once that hold a same-named table are two sources, so
    a key the second produces is refused. A source collected since it
    produced a key frees it.

    The record is keyed by the computed key, so a table read under two
    different expressions collides only where their keys do. It is keyed by
    the key alone, not by the cache's storage: two caches that compute one
    key refuse alike whatever storage each writes to, since two storage
    objects can name one place. A cache on a source of another backend can
    compute another key. It is never part of a key. An entry is freed only when its source
    is collected, so a session that lives for the process keeps one entry per
    key it produced.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sources: dict[str, dict[tuple, LiveSource]] = {}
        # weakref callbacks may run during gc on a thread holding the lock,
        # so they only queue, and the queue is drained under the lock
        self._collected: collections.deque[tuple[str, tuple, weakref.ref]] = (
            collections.deque()
        )

    def __len__(self) -> int:
        with self._lock:
            self._drain_collected()
            return sum(map(len, self._sources.values()))

    def _drain_collected(self) -> None:
        while self._collected:
            key, identity, ref = self._collected.popleft()
            entries = self._sources.get(key, {})
            if (entry := entries.get(identity)) is not None and entry.ref is ref:
                del entries[identity]
                if not entries:
                    del self._sources[key]

    def _conflicts(self, key: str, dts: tuple[ops.DatabaseTable, ...]) -> tuple:
        entries = self._sources.get(key, {})
        return tuple(
            dt
            for dt in dts
            if (entry := entries.get(_table_identity(dt))) is not None
            and (source := entry.live_source()) is not None
            and source is not dt.source
        )

    def claim(self, key: str, expr: Expr) -> None:
        """Record *expr*'s session tables as *key*'s sources, or raise.

        Raises ``SessionTableCollisionError`` when another source that is
        still alive produced *key* for one of *expr*'s session tables.
        """
        dts = _name_keyed_session_tables(expr)
        if not dts:
            return
        with self._lock:
            self._drain_collected()
            conflicts = self._conflicts(key, dts)
        if conflicts:
            # a session kept alive only by a reference cycle is not live:
            # collect outside the lock, since collection runs the callbacks
            gc.collect()
        with self._lock:
            self._drain_collected()
            match self._conflicts(key, dts):
                case ():
                    pass
                case (dt, *_):
                    raise _live_collision_error(dt)
            entries = self._sources.setdefault(key, {})
            for dt in dts:
                identity = _table_identity(dt)
                entry = entries.get(identity)
                if entry is None or entry.live_source() is not dt.source:
                    entries[identity] = LiveSource(
                        weakref.ref(
                            dt.source,
                            functools.partial(self._queue_collected, key, identity),
                        )
                    )

    def _queue_collected(self, key: str, identity: tuple, ref: weakref.ref) -> None:
        self._collected.append((key, identity, ref))


def _live_collision_error(dt: ops.DatabaseTable) -> Exception:
    from xorq.common.exceptions import SessionTableCollisionError  # noqa: PLC0415

    return SessionTableCollisionError(
        f"table {dt.name!r} of a {dt.source.name} session produced a snapshot"
        " key that another, still-live session's table of that name already"
        " produced in this process; a snapshot key names a session table by"
        " name, schema and namespace, never by session, so a snapshot cache"
        " could serve the first session's rows for the second. The refusal is"
        " per key in this process, whatever storage each cache writes to."
        " Give the tables distinct names, use ParquetCache (not for in-memory"
        " duckdb tables, whose ParquetCache key does not follow their data),"
        " or write the data to a file and read it with a deferred read."
    )


LIVE_SOURCES = LiveSourceRecord()


@frozen
class CacheStrategy:
    key_prefix = field(
        validator=instance_of(str),
        factory=_lazy_default_key_prefix,
    )

    @abstractmethod
    def calc_key(self, expr: Expr) -> str:
        pass

    def refuse_unkeyable(self, expr: Expr) -> None:
        """Raise if this strategy's key cannot tell *expr*'s data apart."""

    def claim_key(self, key: str, expr: Expr) -> None:
        """Raise if another live source in this process produced *key*."""

    def __dasher_tokenize__(self):
        return (type(self).__name__, self.key_prefix)


@frozen
class ModificationTimeStrategy(CacheStrategy):
    def calc_key(self, expr):
        return self.key_prefix + expr.ls.tokenized


@frozen
class SnapshotStrategy(CacheStrategy):
    def refuse_unkeyable(self, expr: Expr) -> None:
        # the fast path: two sessions in the one expression being keyed
        refuse_session_table_collision(expr)

    def claim_key(self, key: str, expr: Expr) -> None:
        # two sessions alive in one process, across expressions
        LIVE_SOURCES.claim(key, expr)

    def calc_key(self, expr: Expr) -> str:
        with self.normalization_context(expr) as local:
            # No RemoteTable rewrite needed: the snapshot key is independent of
            # RemoteTable.name, and the tokenizer recurses into remote_expr /
            # CachedNode.parent on its own.
            tokenized = local.tokenize(expr)
            return self.key_prefix + "-".join(("snapshot", tokenized))

    @contextlib.contextmanager
    def normalization_context(self, expr):
        """Yield a snapshot-flavored Hasher; callers tokenize through it.

        Replaces the previous dask-monkeypatching context manager: instead of
        swapping global normalizers, we hand out a per-call hasher whose rules
        override DatabaseTable/Read/backend normalization. The hasher is also
        installed in ``_current_hasher`` so transitive tokenize calls inside
        the opaque-placeholder replacer (``_parent_token``) propagate the
        snapshot-flavored rules instead of falling back to the data-sensitive
        global HASHER.  Per-call memos are installed alongside so repeated
        visits of the same nodes under deeply nested into_backend chains
        normalize once.
        """
        from xorq.common.utils.dasher import (  # noqa: PLC0415
            _current_hasher,
            _install_per_call_memos,
            _reset_per_call_memos,
        )

        memo_tokens = _install_per_call_memos()
        local = self._build_hasher(expr)
        hasher_token = _current_hasher.set(local)
        snapshot_memo_token = (
            _snapshot_dt_normalize_memo.set({})
            if _snapshot_dt_normalize_memo.get() is None
            else None
        )
        try:
            yield local
        finally:
            _current_hasher.reset(hasher_token)
            if snapshot_memo_token is not None:
                _snapshot_dt_normalize_memo.reset(snapshot_memo_token)
            _reset_per_call_memos(memo_tokens)

    def declared_rules(self) -> tuple:
        """The strategy's static (fqn, normalizer) rule overrides.

        This is the declared rule regime -- what the strategy layers on top of
        the base rules regardless of any particular expression. Per-expression
        derived rules (concrete-backend FQNs) are added by ``_build_hasher``.
        """
        from xorq.common.utils.dasher import fqn  # noqa: PLC0415
        from xorq.expr.relations import Read  # noqa: PLC0415
        from xorq.vendor import ibis  # noqa: PLC0415
        from xorq.vendor.ibis.expr import operations as ops  # noqa: PLC0415

        return (
            (fqn(ibis.backends.BaseBackend), self.normalize_backend),
            (fqn(ops.DatabaseTable), self.normalize_databasetable),
            (fqn(Read), snapshot_normalize_read),
        )

    def declared_hasher(self) -> Hasher:
        """Hasher for the declared rule regime only (no per-expr rules)."""
        from xorq.common.utils.dasher import snapshot_hasher  # noqa: PLC0415

        return snapshot_hasher(*self.declared_rules())

    def _build_hasher(self, expr: Expr) -> Hasher:
        from xorq.common.utils.dasher import fqn, snapshot_hasher  # noqa: PLC0415
        from xorq.common.utils.graph_utils import find_all_sources  # noqa: PLC0415

        extra = [
            *self.declared_rules(),
            # Each concrete backend subclass on the expression also needs the
            # snapshot backend rule registered against its concrete FQN, otherwise
            # the MRO lookup picks the more-specific subclass and bypasses our
            # override on BaseBackend. find_all_sources takes an Expr or a Node.
            *(
                (fqn(type(backend)), self.normalize_backend)
                for backend in find_all_sources(expr)
            ),
        ]
        return snapshot_hasher(*extra)

    @staticmethod
    def normalize_backend(con: Any) -> tuple:
        from xorq.common.utils.dasher import HASHER  # noqa: PLC0415

        # In-memory backends identified by name alone; remote backends
        # delegate to HASHER.normalize which raises if unregistered. The name
        # set is canonical (constants.NAME_ONLY_BACKEND_NAMES), never respelled
        # here — see test_backend_names.py (gh-1842). In-memory sqlite is keyed
        # by name too (``snapshot_keys_by_name``), with the files ``attach``
        # recorded on its profile.
        if snapshot_keys_by_name(con):
            return (con.name, _attached_files(con))
        return HASHER.normalize(con)

    @staticmethod
    def normalize_databasetable(dt: ops.DatabaseTable) -> tuple:
        # Concrete-type dispatch is shared with the global dispatcher through
        # ``view_rules`` — see its docstring for why the two tables must not be
        # hand-mirrored (gh-2229). The fallback deliberately keeps folding
        # `name` in — for a genuine backend table `name` *is* the identity —
        # and ``lookup_view_normalizer`` raises rather than let a
        # DatabaseTableView reach it.
        from xorq.common.enums import BackendName  # noqa: PLC0415
        from xorq.common.utils.dasher._relations import (  # noqa: PLC0415
            lookup_view_normalizer,
        )
        from xorq.common.utils.mssql_utils import (  # noqa: PLC0415
            resolve_mssql_schema,
        )
        from xorq.common.utils.redshift_utils import (  # noqa: PLC0415
            resolve_redshift_schema,
        )
        from xorq.expr.relations import snapshot_pin  # noqa: PLC0415

        memo = _snapshot_dt_normalize_memo.get()
        if memo is not None and dt in memo:
            return memo[dt]
        normalizer = lookup_view_normalizer(dt, snapshot=True)
        if normalizer is not None:
            result = normalizer(dt)
        else:
            keys = ("name", "schema", "source", "namespace")
            result = tuple((k, getattr(dt, k)) for k in keys)
            if (snapshot_id := snapshot_pin(dt)) is not None:
                # A pinned scan reads one fixed snapshot; an unpinned
                # table keeps the four-key form, so its key is unchanged.
                result = (*result, ("snapshot_id", snapshot_id))
            if dt.source.name == BackendName.REDSHIFT:
                # An unqualified Redshift table's namespace is empty, and the
                # connection identity carries no schema, so the fallback alone
                # would give same-named tables in two schemas one key.
                result = (
                    *result,
                    ("resolved_schema", resolve_redshift_schema(dt, memo)),
                )
            elif dt.source.name == BackendName.MSSQL:
                # The same gap on SQL Server: an unqualified name resolves
                # through the login's default schema, which the connection
                # identity does not carry.
                result = (
                    *result,
                    ("resolved_schema", resolve_mssql_schema(dt, memo)),
                )
        if memo is not None:
            memo[dt] = result
        return result


__all__ = [
    "CacheStrategy",
    "LiveSourceRecord",
    "ModificationTimeStrategy",
    "SnapshotStrategy",
    "snapshot_normalize_read",
]
