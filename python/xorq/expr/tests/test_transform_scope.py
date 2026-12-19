"""Lifecycle regression tests for ``RemoteTableScope``.

Every resource materialized while transforming an expr -- upstream readers,
StreamCaches, registered placeholder tables -- is owned by a RemoteTableScope
so cleanup survives planning failures, cleanup-chain aborts and abandoned
result readers.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pytest
from packaging.version import Version

import xorq.api as xo
import xorq.expr.remote_table_exec as remote_table_exec
import xorq.vendor.ibis.expr.types as ir
from xorq.common.utils.defer_utils import deferred_read_parquet
from xorq.common.utils.graph_utils import walk_nodes
from xorq.expr.api import _transform_expr, get_plans, to_pyarrow_batches
from xorq.expr.relations import TEE_PASS, RemoteTable
from xorq.expr.remote_table_exec import (
    REMOTE_PASS,
    RemoteTableScope,
    bind_scope_to_reader,
    drop_placeholder,
    prepare_create_table_from_expr,
)
from xorq.expr.transform import TransformCtx, apply_pass
from xorq.tests.util import assert_frame_equal
from xorq.vendor.ibis.backends import BaseBackend
from xorq.writes import DrainingIterator, ParquetWriteThrough


pytest.importorskip("duckdb")


@pytest.fixture
def recording_caches(monkeypatch: pytest.MonkeyPatch) -> list:
    instances = []

    class RecordingStreamCache(remote_table_exec.StreamCache):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            self.close_count = 0
            instances.append(self)

        def close(self) -> None:
            self.close_count += 1
            super().close()

    monkeypatch.setattr(remote_table_exec, "StreamCache", RecordingStreamCache)
    return instances


@pytest.fixture
def recording_tee_providers(monkeypatch: pytest.MonkeyPatch) -> list:
    # (session context of the target backend, provider) pairs: a provider
    # registers only on a context of its own DataFusion major
    instances = []
    real = remote_table_exec.tee_provider_class

    def record(con: BaseBackend):
        if (cls := real(con)) is None:
            return None

        def make(*args: object, **kwargs: object):
            provider = cls(*args, **kwargs)
            instances.append((con.con, provider))
            return provider

        return make

    monkeypatch.setattr(remote_table_exec, "tee_provider_class", record)
    return instances


def assert_all_providers_closed(providers: list) -> None:
    # a closed provider refuses to plan a new scan
    assert providers
    for i, (ctx, provider) in enumerate(providers):
        ctx.register_table_provider(f"probe_{i}", provider)
        with pytest.raises(Exception, match="has been closed"):
            ctx.sql(f"SELECT * FROM probe_{i}").to_arrow_table()


def make_remote_expr(target: BaseBackend) -> ir.Table:
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    rt = xo.memtable(df).into_backend(target, "rt_tbl")
    return rt.filter(rt.a > 1)


def assert_all_closed_once(caches: list) -> None:
    assert caches and all(cache.close_count == 1 for cache in caches)


class _FakeCloseable:
    def __init__(self, events: list[str], label: str) -> None:
        self._events = events
        self._label = label

    def close(self) -> None:
        self._events.append(self._label)


def test_scope_close_is_idempotent() -> None:
    events: list[str] = []
    scope = RemoteTableScope()
    scope.adopt_cache(_FakeCloseable(events, "one"))
    scope.close()
    scope.close()
    assert scope.closed
    assert events == ["one"]


def test_scope_close_is_lifo_within_category() -> None:
    events: list[str] = []
    scope = RemoteTableScope()
    scope.adopt_reader(_FakeCloseable(events, "r1"))
    scope.adopt_reader(_FakeCloseable(events, "r2"))
    scope.adopt_cache(_FakeCloseable(events, "c1"))
    scope.adopt_cache(_FakeCloseable(events, "c2"))
    scope.close()
    # caches reversed, then readers reversed (tables -> caches -> readers)
    assert events == ["c2", "c1", "r2", "r1"]


def test_scope_close_tables_before_caches_before_readers() -> None:
    target = xo.duckdb.connect()
    events: list[str] = []
    scope = RemoteTableScope()
    scope.adopt_reader(_FakeCloseable(events, "reader"))
    scope.adopt_cache(_FakeCloseable(events, "cache"))
    schema = pa.schema([("a", pa.int64())])
    reader = pa.RecordBatchReader.from_batches(
        schema, iter([pa.RecordBatch.from_pydict({"a": [1]})])
    )
    target.read_record_batches(reader, table_name="ph")
    scope.adopt_table(target, "ph")
    scope.close()
    assert events[0] == "cache"
    assert events[1] == "reader"
    assert "ph" not in target.list_tables()


def test_scope_failing_cleanup_does_not_skip_others() -> None:
    events: list[str] = []
    scope = RemoteTableScope()

    class BoomCache:
        def close(self) -> None:
            events.append("boom")
            raise RuntimeError("cleanup failed")

    scope.adopt_reader(_FakeCloseable(events, "reader"))
    scope.adopt_cache(BoomCache())
    scope.adopt_cache(_FakeCloseable(events, "good_cache"))
    scope.close()
    # good_cache (LIFO), boom, then reader
    assert events == ["good_cache", "boom", "reader"]


class _FakeDrain:
    def __init__(self, *, join_error: BaseException | None = None) -> None:
        self.closed = False
        self.joined = False
        self._join_error = join_error

    def close(self) -> None:
        self.closed = True

    def join(self) -> None:
        self.joined = True
        if self._join_error is not None:
            raise self._join_error


def test_scope_close_raises_drain_errors_when_requested() -> None:
    events: list[str] = []
    scope = RemoteTableScope()
    drain = scope.adopt_drain(_FakeDrain(join_error=RuntimeError("drain boom")))
    scope.adopt_cache(_FakeCloseable(events, "cache"))
    with pytest.raises(RuntimeError, match="drain boom"):
        scope.close(raise_drain_errors=True)
    assert drain.closed and drain.joined
    # teardown still runs before the drain error is surfaced
    assert events == ["cache"]
    assert scope.closed


def test_scope_close_swallows_drain_errors_by_default() -> None:
    events: list[str] = []
    scope = RemoteTableScope()
    drain = scope.adopt_drain(_FakeDrain(join_error=RuntimeError("drain boom")))
    scope.adopt_cache(_FakeCloseable(events, "cache"))
    # default close() logs drain failures instead of raising (deferred path)
    scope.close()
    assert drain.closed and drain.joined
    assert events == ["cache"]
    assert scope.closed


def test_scope_context_manager_closes() -> None:
    events: list[str] = []
    with RemoteTableScope() as scope:
        scope.adopt_cache(_FakeCloseable(events, "one"))
    assert scope.closed
    assert events == ["one"]


def test_scope_close_drops_all_entries() -> None:
    events: list[str] = []
    scope = RemoteTableScope()
    scope.adopt_cache(_FakeCloseable(events, "cache"))
    scope.adopt_reader(_FakeCloseable(events, "reader"))
    scope.close()
    assert scope.closed
    # caches before readers in teardown order
    assert events == ["cache", "reader"]


def test_drop_placeholder_handles_views_and_missing_names() -> None:
    con = xo.duckdb.connect()
    table = pa.table({"a": [1]})
    reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches())
    # duckdb registers record batch readers as a VIEW
    con.read_record_batches(reader, table_name="ph")
    assert "ph" in con.list_tables()
    drop_placeholder(con, "ph")
    assert "ph" not in con.list_tables()
    # missing name: must not raise
    drop_placeholder(con, "ph")


def test_planning_failure_releases_resources(
    recording_caches: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = xo.duckdb.connect()
    expr = make_remote_expr(target)

    def boom(*args, **kwargs):
        raise RuntimeError("planning failed")

    monkeypatch.setattr(type(target), "to_pyarrow_batches", boom)
    with pytest.raises(RuntimeError, match="planning failed"):
        to_pyarrow_batches(expr)
    assert_all_closed_once(recording_caches)
    assert target.list_tables() == []


def test_natural_planning_failure_releases_resources(recording_caches: list) -> None:
    target = xo.duckdb.connect()
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    rt = xo.memtable(df).into_backend(target, "rt_tbl")
    expr = rt.mutate(c=rt.b.cast("int64"))
    with pytest.raises(Exception, match="(?i)convert"):
        expr.execute()
    assert_all_closed_once(recording_caches)
    assert target.list_tables() == []


def test_deferred_read_failure_releases_resources(recording_caches: list) -> None:
    target = xo.duckdb.connect()
    df = pd.DataFrame({"a": [1, 2, 3]})
    rt = xo.memtable(df).into_backend(target, "rt_tbl")
    missing = deferred_read_parquet(
        "/nonexistent/missing.parquet",
        con=target,
        schema=xo.schema({"a": "int64"}),
    )
    expr = rt.union(missing)
    with pytest.raises(ValueError, match="At least one path is required"):
        expr.execute()
    assert_all_closed_once(recording_caches)
    assert target.list_tables() == []


def test_failing_drop_does_not_skip_cache_close(
    recording_caches: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = xo.duckdb.connect()
    expr = make_remote_expr(target)
    reader = to_pyarrow_batches(expr)

    def boom(self, name, *args, **kwargs):
        raise RuntimeError("drop failed")

    monkeypatch.setattr(type(target), "drop_table", boom)
    monkeypatch.setattr(type(target), "drop_view", boom)
    reader.read_all()
    assert_all_closed_once(recording_caches)


def test_get_plans_drops_placeholders() -> None:
    con = xo.connect()
    df = pd.DataFrame({"a": [1, 2, 3]})
    expr = xo.memtable(df).into_backend(con, "rt_tbl")
    plans = get_plans(expr)
    assert plans
    assert con.list_tables() == []


def test_table_sql_failure_does_not_leak(recording_caches: list) -> None:
    target = xo.duckdb.connect()
    expr = make_remote_expr(target)
    with pytest.raises(Exception, match="rt_tbl does not exist"):
        expr.sql("SELECT * FROM rt_tbl")
    assert_all_closed_once(recording_caches)
    assert target.list_tables() == []


def test_prepare_create_table_returns_scope(recording_caches: list) -> None:
    target = xo.duckdb.connect()
    expr = make_remote_expr(target)
    (table, scope) = prepare_create_table_from_expr(target, expr)
    assert table is not None
    assert not scope.closed
    assert target.list_tables() != []
    scope.close()
    assert_all_closed_once(recording_caches)
    assert target.list_tables() == []


def test_stream_full_drain_closes_once(recording_caches: list) -> None:
    target = xo.duckdb.connect()
    expr = make_remote_expr(target)
    reader = to_pyarrow_batches(expr)
    table = reader.read_all()
    assert table.num_rows == 2
    (cache,) = recording_caches
    assert cache.close_count == 1
    assert target.list_tables() == []
    # releasing the drained reader is a no-op (idempotent close)
    del reader
    gc.collect()
    assert cache.close_count == 1


def test_stream_abandoned_reader_gc_closes(recording_caches: list) -> None:
    target = xo.duckdb.connect()
    expr = make_remote_expr(target)
    reader = to_pyarrow_batches(expr)
    (cache,) = recording_caches
    assert cache.close_count == 0
    # a statement beside the open stream: duckdb 2.0 refuses it, 1.5 runs it
    # (and may empty the stream, GH #1733, which this test never reads)
    if Version(duckdb.__version__) < Version("2"):
        assert target.list_tables() != []
    # never read a single batch: the weakref.finalize backstop must fire
    del reader
    gc.collect()
    assert cache.close_count == 1
    assert target.list_tables() == []


def test_stream_explicit_close_then_release(recording_caches: list) -> None:
    target = xo.duckdb.connect()
    expr = make_remote_expr(target)
    reader = to_pyarrow_batches(expr)
    # pyarrow does not finalize wrapped generators on close(); cleanup
    # fires when the last reference drops
    reader.close()
    del reader
    gc.collect()
    (cache,) = recording_caches
    assert cache.close_count == 1
    assert target.list_tables() == []


def test_stream_early_termination_then_close(recording_caches: list) -> None:
    target = xo.duckdb.connect()
    df = pd.DataFrame({"a": range(1000)})
    rt = xo.memtable(df).into_backend(target, "rt_tbl")
    reader = to_pyarrow_batches(rt.limit(1))
    batch = reader.read_next_batch()
    assert len(batch) == 1
    reader.close()
    del reader
    gc.collect()
    (cache,) = recording_caches
    assert cache.close_count == 1
    assert target.list_tables() == []


@pytest.mark.parametrize(
    "connect",
    [
        pytest.param(xo.duckdb.connect, id="duckdb"),
        pytest.param(xo.connect, id="xorq"),
        pytest.param(lambda: xo.datafusion.connect(), id="datafusion"),
    ],
)
def test_into_backend_executes_correctly(connect: Callable[[], BaseBackend]) -> None:
    target = connect()
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    rt = xo.memtable(df).into_backend(target, "rt_tbl")
    expr = rt.filter(rt.a > 1).select("a", "b")
    result = expr.execute().reset_index(drop=True)
    expected = df[df.a > 1].reset_index(drop=True)
    assert_frame_equal(result, expected)
    assert target.list_tables() == []


@pytest.mark.parametrize(
    "connect",
    [
        pytest.param(xo.duckdb.connect, id="duckdb"),
        pytest.param(xo.connect, id="xorq"),
        pytest.param(lambda: xo.datafusion.connect(), id="datafusion"),
    ],
)
def test_into_backend_fanout_executes_correctly(
    connect: Callable[[], BaseBackend],
) -> None:
    target = connect()
    df = pd.DataFrame({"id": [1, 2], "v": [10, 20]})
    rt = xo.memtable(df).into_backend(target, "rt_tbl")
    expr = rt.join(rt, "id")
    result = expr.execute()
    assert len(result) == 2
    assert target.list_tables() == []


def test_bind_closes_at_drain_not_gc() -> None:
    closed: list[str] = []
    scope = RemoteTableScope()
    scope.adopt_cache(_FakeCloseable(closed, "drain"))
    schema = pa.schema([("a", pa.int64())])
    inner = pa.RecordBatchReader.from_batches(
        schema, iter([pa.RecordBatch.from_pydict({"a": [1, 2]})])
    )
    bound = bind_scope_to_reader(scope, inner)
    bound.read_all()
    assert closed == ["drain"], "bind must close at exhaustion, not at reader GC"
    del bound


def test_scope_close_closes_adopted_readers() -> None:
    class StubReader:
        closed = False

        def close(self) -> None:
            self.closed = True

    scope = RemoteTableScope()
    stub = scope.adopt_reader(StubReader())
    scope.close()
    assert stub.closed


def test_replacer_adopts_reader_cache_and_table() -> None:
    target = xo.duckdb.connect()
    expr = make_remote_expr(target)
    scope = RemoteTableScope()
    apply_pass(REMOTE_PASS, expr.op().to_expr(), TransformCtx(scope=scope))
    try:
        assert scope.reader_count == 1
        assert scope.cache_count == 1
        assert scope.table_count == 1
        assert scope.table_names
    finally:
        scope.close()
    assert target.list_tables() == []


def test_remote_pass_skips_count_walk_when_no_boundary_remote_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The remote pass -- and its ``count_remote_table_readers`` pre-walk + SQL
    compile -- must not fire for an expr with no ``RemoteTable`` at this
    boundary. Guards the ``when=_has_boundary_remote_table`` short-circuit that
    keeps both the count walk and the transform walk off the common case."""
    calls: list = []
    real = remote_table_exec.count_remote_table_readers
    monkeypatch.setattr(
        remote_table_exec,
        "count_remote_table_readers",
        lambda expr: calls.append(expr) or real(expr),
    )

    plain = xo.memtable({"a": [1, 2, 3]}).filter(lambda t: t.a > 1)
    _, scope = _transform_expr(plain)
    scope.close()
    assert calls == [], "count must be skipped when no boundary RemoteTable exists"


def test_remote_pass_runs_count_when_boundary_remote_table_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a ``RemoteTable`` is reachable at this boundary the pass runs and the
    count pre-walk fires exactly once -- it is an intrinsic prerequisite
    (``StreamCache.max_readers`` is set at construction and needs the compiled
    scan counts), not a foldable extra walk."""
    calls: list = []
    real = remote_table_exec.count_remote_table_readers
    monkeypatch.setattr(
        remote_table_exec,
        "count_remote_table_readers",
        lambda expr: calls.append(expr) or real(expr),
    )

    target = xo.duckdb.connect()
    expr = make_remote_expr(target)
    _, scope = _transform_expr(expr)
    scope.close()
    assert len(calls) == 1, "count must run once when a boundary RemoteTable is present"


def test_remote_table_replace_event_fires_when_count_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``remote_table.replace`` span event must fire whenever the remote pass
    replaces a boundary ``RemoteTable``, even when ``count_remote_table_readers``
    returns ``{}`` -- which it legitimately does for a compiler-less backend or a
    failed SQL compile (see its docstring), while RemoteTables are still present
    and adopted. Regression guard for gh-2160: gating the event on
    ``len(reader_counts)`` silently dropped it in exactly that case, whereas the
    count of boundary RemoteTables (== the eventual ``scope.table_count``) does
    not. Fails if the event is gated on the reader-count again."""
    # force the documented empty-count return (compiler-less / compile-fail path)
    monkeypatch.setattr(
        remote_table_exec, "count_remote_table_readers", lambda expr: {}
    )

    events: list[tuple[str, dict]] = []

    class _RecordingSpan:
        def add_event(self, name: str, attributes: dict | None = None) -> None:
            events.append((name, dict(attributes or {})))

    monkeypatch.setattr(remote_table_exec, "get_current_span", lambda: _RecordingSpan())

    target = xo.duckdb.connect()
    expr = make_remote_expr(target)
    assert walk_nodes(RemoteTable, expr), "test needs a boundary RemoteTable present"

    scope = RemoteTableScope()
    apply_pass(REMOTE_PASS, expr, TransformCtx(scope=scope))
    try:
        assert scope.table_count == 1, "the RemoteTable is still replaced and adopted"
        replace_events = [
            attrs for name, attrs in events if name == "remote_table.replace"
        ]
        assert replace_events == [{"remote_table.count": 1}], (
            "remote_table.replace must fire with the boundary RemoteTable count "
            f"even when the reader-count is empty; got {events}"
        )
    finally:
        scope.close()


def test_tee_resources_released_when_remote_pass_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any failure during transform must release resources materialized by
    *earlier* passes, not just the failing one. The tee pass (4) registers a
    placeholder table + drain before the remote pass (5) runs; here pass 5 fails
    and both must still be torn down -- the table dropped and the drain thread
    closed+joined. Complements ``test_planning_failure_releases_resources``
    (remote-only) by exercising the tee+remote interaction.
    """
    con = xo.connect()  # datafusion: re-entrant, safe for the streaming tee
    t = con.register(
        xo.memtable({"a": [1, 2, 3], "b": ["x", "y", "z"]}), table_name="t0"
    )
    teed = t.tee(ParquetWriteThrough(path=tmp_path / "out.parquet"))
    # a RemoteTable sibling so the (outer) remote pass has real work to fail on;
    # the tee's own parent branch (t) has none, so the tee pass's internal
    # recursion through to_pyarrow_batches stays intact.
    rt = xo.memtable({"a": [4, 5], "b": ["p", "q"]}).into_backend(con, "rt_tbl")
    expr = teed.union(rt)

    # Capture what the tee pass adopts straight from the adoption boundary
    # (RemoteTableScope.adopt_*), decoupled from the pass's return shape. The
    # tee's parent (t) has no RemoteTable, so only the outer tee registers here.
    adopted_tables: list[tuple[BaseBackend, str]] = []
    adopted_drains: list[DrainingIterator] = []
    real_adopt_table = RemoteTableScope.adopt_table
    real_adopt_drain = RemoteTableScope.adopt_drain

    def spy_table(self, con_, name):
        adopted_tables.append((con_, name))
        return real_adopt_table(self, con_, name)

    def spy_drain(self, drain):
        adopted_drains.append(drain)
        return real_adopt_drain(self, drain)

    # Fail the remote pass only when a RemoteTable is actually present, so the
    # tee pass's recursion on its RemoteTable-free parent still succeeds and the
    # failure lands at the *outer* remote pass -- after the tee pass registered
    # its table. Inject at the builder the declarative driver invokes
    # (REMOTE_PASS.build -> _make_remote_replacer), so the failure rides the real
    # pipeline path.
    real_remote_replacer = remote_table_exec._make_remote_replacer

    def guarded_boom(inner_expr, scope, read_record_batches_kwargs):
        if walk_nodes(RemoteTable, inner_expr):
            raise RuntimeError("remote pass failed")
        return real_remote_replacer(inner_expr, scope, read_record_batches_kwargs)

    monkeypatch.setattr(RemoteTableScope, "adopt_table", spy_table)
    monkeypatch.setattr(RemoteTableScope, "adopt_drain", spy_drain)
    monkeypatch.setattr(remote_table_exec, "_make_remote_replacer", guarded_boom)

    with pytest.raises(RuntimeError, match="remote pass failed"):
        _transform_expr(expr)

    # the tee pass really did materialize a placeholder + drain (guards against a
    # vacuous assertion if tee handling changes)
    assert adopted_tables, "tee pass should have adopted a placeholder table"
    assert adopted_drains, "tee pass should have adopted a drain"
    leaked = [name for (con_, name) in adopted_tables if name in con_.list_tables()]
    assert not leaked, f"tee placeholder tables leaked after pass-5 failure: {leaked}"
    # scope.close() must close+join the drain (it feeds the placeholder), not
    # leave the drain thread running -- `exhausted` flips True only once it has.
    unjoined = [d for d in adopted_drains if not d.exhausted]
    assert not unjoined, f"tee drain threads leaked after pass-5 failure: {unjoined}"


def test_tee_adopts_upstream_reader_into_scope(tmp_path: Path) -> None:
    """The tee pass opens an upstream reader (``parent_expr.to_pyarrow_batches()``)
    that holds a live backend cursor; it must be adopted into the caller-owned
    scope so a later-pass failure closes it, exactly as the remote pass adopts
    its reader (see ``test_replacer_adopts_reader_cache_and_table``). Composes
    with ``test_scope_close_closes_adopted_readers``, which proves adopted
    readers are closed on ``scope.close()``.
    """
    con = xo.connect()  # datafusion: re-entrant, safe for the streaming tee
    t = con.register(xo.memtable({"a": [1, 2, 3]}), table_name="t0")
    teed = t.tee(ParquetWriteThrough(path=tmp_path / "out.parquet"))

    # thread an explicit scope into the pass, mirroring _transform_expr
    scope = RemoteTableScope()
    apply_pass(TEE_PASS, teed, TransformCtx(scope=scope))
    assert scope.reader_count >= 1, (
        "tee upstream reader must be adopted into the transform scope"
    )
    assert scope.table_count >= 1, "tee placeholder table must be adopted too"
    placeholders = list(scope.table_names)
    scope.close()
    # the placeholder(s) the tee pass registered are dropped (source tables t0 /
    # the memtable are not scope-owned and legitimately remain)
    remaining = [name for name in placeholders if name in con.list_tables()]
    assert not remaining, f"tee placeholder tables not dropped: {remaining}"


def test_partial_read_record_batches_failure_drops_placeholder(
    recording_caches: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    # register-then-raise inside read_record_batches: the pre-adopted
    # placeholder must still be dropped
    target = xo.duckdb.connect()
    expr = make_remote_expr(target)

    def register_then_boom(self, source, table_name=None, schema=None, **kwargs):
        self.con.register(table_name, source)
        raise RuntimeError("partial registration failure")

    monkeypatch.setattr(type(target), "read_record_batches", register_then_boom)
    with pytest.raises(RuntimeError, match="partial registration failure"):
        expr.execute()
    assert_all_closed_once(recording_caches)
    assert target.list_tables() == []


TEE_TARGETS = [
    pytest.param(xo.connect, id="xorq"),
    pytest.param(lambda: xo.datafusion.connect(), id="datafusion"),
]


@pytest.mark.parametrize("connect", TEE_TARGETS)
def test_tee_providers_closed_after_execute(connect, recording_tee_providers) -> None:
    make_remote_expr(connect()).execute()
    assert_all_providers_closed(recording_tee_providers)


@pytest.mark.parametrize("connect", TEE_TARGETS)
def test_tee_providers_closed_after_get_plans(connect, recording_tee_providers) -> None:
    assert get_plans(make_remote_expr(connect()))
    assert_all_providers_closed(recording_tee_providers)


@pytest.mark.parametrize("connect", TEE_TARGETS)
def test_tee_providers_closed_after_stream_drained(
    connect, recording_tee_providers
) -> None:
    to_pyarrow_batches(make_remote_expr(connect())).read_all()
    assert_all_providers_closed(recording_tee_providers)
