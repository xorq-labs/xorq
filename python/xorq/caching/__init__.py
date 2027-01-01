from __future__ import annotations

import contextlib
import contextvars
from typing import TYPE_CHECKING

from attr import field, frozen
from attr.validators import instance_of

from xorq.caching.storage import (
    CacheStorage,
    ParquetDummyStorage,
    ParquetStorage,
    ParquetTTLStorage,
    SourceStorage,
)
from xorq.caching.strategy import (
    CacheStrategy,
    ModificationTimeStrategy,
    SnapshotStrategy,
)
from xorq.common.exceptions import XorqError


if TYPE_CHECKING:
    from xorq.vendor.ibis import Expr
    from xorq.vendor.ibis.expr.operations import Node


__all__ = [
    "CacheEvent",
    "observe_cache_events",
    "report_cache_event",
    "ParquetCache",
    "ParquetSnapshotCache",
    "ParquetTTLSnapshotCache",
    "ParquetDummySnapshotCache",
    "SourceCache",
    "SourceSnapshotCache",
    "GCSCache",
]


@frozen
class CacheEvent:
    """One `Cache.set_default_for_key` (which `Cache.set_default` calls): the
    key it resolved and whether it held rows.

    ``path`` is the artifact's location when the storage has one (a parquet
    file), else ``None``. ``depth`` counts the `set_default` calls this one
    ran inside: filling a missed key executes its expression, which
    materializes the cache nodes beneath it, so those report at depth 1 and
    deeper while the node being filled reports at 0.
    """

    key: str = field(validator=instance_of(str))
    hit: bool = field(validator=instance_of(bool))
    path: str | None = field(default=None)
    depth: int = field(validator=instance_of(int), default=0)


_cache_event_sink = contextvars.ContextVar("xorq_cache_event_sink", default=None)
_set_default_depth = contextvars.ContextVar("xorq_set_default_depth", default=0)


@contextlib.contextmanager
def observe_cache_events(sink):
    """Call ``sink(CacheEvent)`` for every `Cache.set_default_for_key` in this
    context, `Cache.set_default` included, that writes its artifact or finds it
    present. A present artifact is read
    lazily, after the event, so a run can still fail reading it.

    An execution's outermost cache node is its last event at depth 0: a node
    beneath it reports either before it, at depth 0, or while it is being
    filled, at a greater depth. Two cache nodes at depth 0 with none above
    them have no outermost; the last one wins.

    The sink and depth are context variables, so a `set_default` run on
    another thread (a Flight server's, a thread pool's) is not observed.
    """
    token = _cache_event_sink.set(sink)
    try:
        yield
    finally:
        _cache_event_sink.reset(token)


def report_cache_event(event: CacheEvent) -> None:
    """Hand *event* to the sink observing this context, if there is one."""
    if (sink := _cache_event_sink.get()) is not None:
        sink(event)


@contextlib.contextmanager
def _nested_set_default():
    token = _set_default_depth.set(_set_default_depth.get() + 1)
    try:
        yield
    finally:
        _set_default_depth.reset(token)


@frozen
class Cache:
    strategy = field(validator=instance_of(CacheStrategy))
    storage = field(validator=instance_of(CacheStorage))

    strategy_typ = None
    storage_typ = None
    # a cache a build uses only to project a key for its metadata, so it is
    # not refused. The exemption is the class's: used as a real .cache(), such
    # a cache serves rows and is still not refused.
    projects_keys_only = False

    def __attrs_post_init__(self):
        if not isinstance(self.strategy, self.strategy_typ):
            raise TypeError(
                f"expected strategy of type {self.strategy_typ.__name__}, "
                f"got {type(self.strategy).__name__}"
            )
        if not isinstance(self.storage, self.storage_typ):
            raise TypeError(
                f"expected storage of type {self.storage_typ.__name__}, "
                f"got {type(self.storage).__name__}"
            )

    def _keyed(self, expr: Expr) -> tuple[Expr, str]:
        from xorq.expr.relations import key_form  # noqa: PLC0415

        # a cache keys on the unfused form of every fused cache below it
        expr = key_form(expr)
        # the order here matters: must check is_cached before calling maybe_prevent_cross_source_caching
        # every level of a same-cache stack keys as its innermost node: they
        # hold the same rows, so they share one artifact
        while expr.ls.is_cached and expr.ls.cache == self:
            expr = expr.ls.uncached_one
        expr = maybe_prevent_cross_source_caching(expr, self)
        if not self.projects_keys_only:
            self.strategy.refuse_unkeyable(expr)
        return expr, self.strategy.calc_key(expr)

    def project_key(self, expr: Expr) -> str:
        """The key :meth:`calc_key` gives *expr*, without claiming it.

        A build projects its root's key for its metadata from a copy of the
        expression whose session tables it has moved into sessions of its
        own, so claiming that key would refuse the build against the very
        session it copied.
        """
        _, key = self._keyed(expr)
        return key

    def calc_key(self, expr: Expr) -> str:
        expr, key = self._keyed(expr)
        if not self.projects_keys_only:
            self.strategy.claim_key(key, expr)
        return key

    def key_exists(self, key):
        return self.storage.exists(key)

    def exists(self, expr):
        key = self.calc_key(expr)
        return self.storage.exists(key)

    def get(self, expr):
        """Return the cached node for *expr*.

        Raises
        ------
        KeyError
            The key holds nothing, or holds an artifact past its TTL.
        CacheIntegrityError
            The key holds an artifact that cannot be read. **This is a
            behaviour change**: before integrity checking, a corrupt artifact
            raised `KeyError` like an absent one, so a caller doing
            ``try: cache.get(expr) except KeyError: recompute()`` silently
            recomputed over the damage. It now says which of the two it is.
            Catch `xorq.common.exceptions.CacheIntegrityError` alongside
            `KeyError` to restore the old control flow -- but prefer
            `Cache.drop`, which clears the artifact rather than papering over
            it.
        OSError
            The artifact could not be read for a reason that says nothing
            about it -- EMFILE, a stale handle, a permission change. Also new,
            and deliberately loud: reporting one of these as a miss recomputes
            the expression and overwrites a file that was never bad.
        """
        key = self.calc_key(expr)
        if not self.key_exists(key):
            # A corrupt artifact is not an absent one: say which it is, rather
            # than reporting a key that is sitting right there as missing.
            self.storage.check_integrity(key)
            raise KeyError(key)
        else:
            return self.storage.get(key)

    def put(self, expr, value, parquet_metadata=None):
        key = self.calc_key(expr)
        if self.key_exists(key):
            raise ValueError(f"cache entry already exists for key {key!r}")
        else:
            return self.storage.put(key, value, parquet_metadata=parquet_metadata)

    def set_default(self, expr, default, parquet_metadata=None):
        return self.set_default_for_key(
            self.calc_key(expr), default, parquet_metadata=parquet_metadata
        )

    def set_default_for_key(
        self, key: str, default: Node, parquet_metadata: dict | None = None
    ) -> Node:
        """:meth:`set_default` for a *key* the caller computed.

        For a caller that keys one expression and materializes another with
        the same rows: ``xorq catalog run-cached`` keys a catalog entry as it
        loads and writes its fused form. The cache event (`observe_cache_events`)
        is reported here, so a direct call is observed as `set_default` is.
        """
        from xorq.common.utils.otel_utils import tracer  # noqa: PLC0415

        with tracer.start_as_current_span("cache.set_default") as span:
            hit = self.key_exists(key)
            if not hit:
                span.add_event("cache.miss", {"key": key})
                with tracer.start_as_current_span("cache.put") as child_span:
                    child_span.add_event("cache.miss", {"key": key})
                    with _nested_set_default():
                        value = self.storage.put(
                            key, default, parquet_metadata=parquet_metadata
                        )
            else:
                span.add_event("cache.hit", {"key": key})
                value = self.storage.get(key)
            # reported once the artifact is written, or found present, so a run
            # that fails filling it reports nothing for it; a sink that raises
            # still fails the call, as a failing run-log write does elsewhere
            self._report(key, hit)
            return value

    def _report(self, key, hit):
        get_path = getattr(self.storage, "get_path", None)
        report_cache_event(
            CacheEvent(
                key=key,
                hit=hit,
                path=str(get_path(key)) if get_path is not None else None,
                depth=_set_default_depth.get(),
            )
        )

    def drop(self, expr):
        key = self.calc_key(expr)
        # is_present, not key_exists: dropping is how a corrupt or expired
        # artifact gets cleared, and `exists` refuses to acknowledge both.
        if not self.storage.is_present(key):
            raise KeyError(key)
        else:
            self.storage.drop(key)

    def __dasher_tokenize__(self):
        return (
            "normalize_cache",
            self.strategy,
            self.storage,
            self.strategy.key_prefix,
        )

    @classmethod
    def from_kwargs(cls, **kwargs):
        strategy = cls.strategy_typ()
        storage = cls.storage_typ(**kwargs)
        return cls(strategy=strategy, storage=storage)


@frozen
class ParquetCache(Cache):
    """Cache expression results as Parquet files, re-hashing when source data changes.

    Pairs ``ModificationTimeStrategy`` with ``ParquetStorage``: results are
    written as Parquet files on local disk, and the cache key folds in
    source-data metadata so the cache invalidates automatically when the
    upstream data changes. Build it with :meth:`from_kwargs`.

    Parameters
    ----------
    source : ibis.backends.BaseBackend, optional
        Backend used to write the file on a miss and read it back on a hit.
        Defaults to xorq's default backend.
    relative_path : Path, optional
        Subdirectory under the cache root. Defaults to
        ``xorq.config.options.cache.default_relative_path`` (``parquet``).
    base_path : Path, optional
        Cache root. Defaults to ``None``, which resolves to ``XORQ_CACHE_DIR``.
    """

    strategy_typ = ModificationTimeStrategy
    storage_typ = ParquetStorage


@frozen
class ParquetSnapshotCache(Cache):
    """Cache expression results as Parquet files with a stable, snapshot key.

    Unlike :class:`ParquetCache` (which uses ``ModificationTimeStrategy`` and
    re-hashes when source data changes), this class pairs ``SnapshotStrategy``
    with ``ParquetStorage``: the cache key is computed from the expression
    structure only, so source-data changes do not invalidate cached results.
    Build it with :meth:`from_kwargs`.

    Parameters
    ----------
    source : ibis.backends.BaseBackend, optional
        Backend used to write the file on a miss and read it back on a hit.
        Defaults to xorq's default backend.
    relative_path : Path, optional
        Subdirectory under the cache root. Defaults to
        ``xorq.config.options.cache.default_relative_path`` (``parquet``).
    base_path : Path, optional
        Cache root. Defaults to ``None``, which resolves to ``XORQ_CACHE_DIR``.
    """

    strategy_typ = SnapshotStrategy
    storage_typ = ParquetStorage


@frozen
class ParquetTTLSnapshotCache(Cache):
    """Cache expression results as Parquet files with a stable key and a time-to-live.

    Like :class:`ParquetSnapshotCache` (``SnapshotStrategy`` + Parquet storage)
    but backed by ``ParquetTTLStorage``: a cached file older than ``ttl`` is
    treated as expired and recomputed. Build it with :meth:`from_kwargs`.

    Parameters
    ----------
    source : ibis.backends.BaseBackend, optional
        Backend used to write the file on a miss and read it back on a hit.
        Defaults to xorq's default backend.
    relative_path : Path, optional
        Subdirectory under the cache root. Defaults to
        ``xorq.config.options.cache.default_relative_path`` (``parquet``).
    base_path : Path, optional
        Cache root. Defaults to ``None``, which resolves to ``XORQ_CACHE_DIR``.
    ttl : datetime.timedelta, optional
        How long a cached file stays valid. Defaults to one day.
    """

    strategy_typ = SnapshotStrategy
    storage_typ = ParquetTTLStorage


@frozen
class ParquetDummySnapshotCache(ParquetSnapshotCache):
    storage_typ = ParquetDummyStorage
    projects_keys_only = True


@frozen
class SourceCache(Cache):
    """Cache expression results as a table in a source backend, with automatic invalidation.

    Pairs ``ModificationTimeStrategy`` with ``SourceStorage``: the result is
    stored as a table in the ``source`` backend, and the cache key folds in
    source-data metadata so the cache invalidates automatically when the
    upstream data changes. Build it with :meth:`from_kwargs`.

    Parameters
    ----------
    source : ibis.backends.BaseBackend, optional
        Backend the cache table lives in. Defaults to xorq's default backend.
    """

    strategy_typ = ModificationTimeStrategy
    storage_typ = SourceStorage


@frozen
class SourceSnapshotCache(Cache):
    """Cache expression results as a table in a source backend, with a stable key.

    Pairs ``SnapshotStrategy`` with ``SourceStorage``: the result is stored as
    a table in the ``source`` backend, and the cache key is computed from the
    expression structure only, so source-data changes do not invalidate cached
    results. Build it with :meth:`from_kwargs`.

    Parameters
    ----------
    source : ibis.backends.BaseBackend, optional
        Backend the cache table lives in. Defaults to xorq's default backend.
    """

    strategy_typ = SnapshotStrategy
    storage_typ = SourceStorage


@frozen
class GCSCache(Cache):
    """Cache expression results as Parquet files in a Google Cloud Storage bucket.

    Pairs ``ModificationTimeStrategy`` with ``GCStorage``: results are written
    as Parquet to a GCS bucket via ``gcsfs`` instead of local disk, and the
    cache key folds in source-data metadata so the cache invalidates when the
    upstream data changes. Build it with :meth:`from_kwargs`.

    Parameters
    ----------
    bucket_name : str
        Name of the GCS bucket to store cached Parquet files in.
    source : ibis.backends.BaseBackend
        Backend used to write the file on a miss and read it back on a hit.
    """

    strategy_typ = ModificationTimeStrategy
    storage_typ = None

    def __attrs_post_init__(self):
        from xorq.common.utils.gcloud_utils import GCStorage  # noqa: PLC0415

        if not isinstance(self.strategy, self.strategy_typ):
            raise TypeError(
                f"expected strategy of type {self.strategy_typ.__name__}, "
                f"got {type(self.strategy).__name__}"
            )
        if not isinstance(self.storage, GCStorage):
            raise TypeError(
                f"expected storage of type GCStorage, got {type(self.storage).__name__}"
            )

    @classmethod
    def from_kwargs(cls, bucket_name, source):
        from xorq.common.utils.gcloud_utils import GCStorage  # noqa: PLC0415

        strategy = cls.strategy_typ()
        storage = GCStorage(bucket_name=bucket_name, source=source)
        return cls(strategy=strategy, storage=storage)


def maybe_prevent_cross_source_caching(expr, storage):
    with contextlib.suppress(XorqError):
        if storage.storage.source != expr._find_backend(use_default=False):
            return expr.into_backend(storage.storage.source)
    return expr
