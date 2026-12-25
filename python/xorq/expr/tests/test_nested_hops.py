from __future__ import annotations

import contextvars
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace

import pytest

import xorq.api as xo
import xorq.expr.remote_table_exec as remote_table_exec
from xorq.vendor.ibis.backends import BaseBackend
from xorq.vendor.ibis.backends.sqlite import _library_is_serialized


needs_serialized_sqlite = pytest.mark.skipif(
    not _library_is_serialized(), reason="the sqlite library is not serialized"
)


def chain(hops: int, connect: Callable[[], BaseBackend] = xo.connect) -> xo.Table:
    t = xo.memtable({"shop": [1, 2], "price": [1.0, 2.0]}, name="prices")
    for i in range(hops):
        t = t.into_backend(connect(), name=f"hop_{i}").mutate(price=xo._.price + 1)
    return t


@pytest.fixture
def fresh_stack_threads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    # no room on any stack, so each hop is opened on a fresh thread
    monkeypatch.setattr(remote_table_exec, "FRESH_STACK_AFTER", 0)
    threads = []
    original = remote_table_exec.open_on_fresh_stack

    def recording(node):
        threads.append(threading.current_thread().name)
        return original(node)

    monkeypatch.setattr(remote_table_exec, "open_on_fresh_stack", recording)
    return threads


@pytest.mark.parametrize(
    "backend",
    (
        pytest.param(None, id="datafusion"),
        # named, not looked up here: an install without duckdb must still
        # collect this module
        pytest.param("duckdb", id="duckdb", marks=pytest.mark.duckdb),
        pytest.param(
            "sqlite",
            id="sqlite",
            marks=(pytest.mark.sqlite, needs_serialized_sqlite),
        ),
    ),
)
def test_hops_opened_on_fresh_stacks_give_the_same_rows(
    fresh_stack_threads: list[str], backend: str | None
) -> None:
    connect = xo.connect if backend is None else getattr(xo, backend).connect
    result = chain(3, connect).execute().sort_values("shop")

    assert result["price"].tolist() == [4.0, 5.0]
    # the first hop is opened by the caller, each later one by its parent hop
    assert fresh_stack_threads == ["MainThread"] + ["xorq-remote-hop"] * 2


def test_a_hop_is_opened_on_the_callers_thread_while_there_is_room(
    fresh_stack_threads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(remote_table_exec, "FRESH_STACK_AFTER", 1)

    assert chain(3).execute()["price"].tolist() == [4.0, 5.0]
    assert fresh_stack_threads == []


def test_no_hop_is_opened_once_the_waiting_caller_is_interrupted() -> None:
    interrupted = threading.Event()
    interrupted.set()
    token = remote_table_exec._INTERRUPTED.set(interrupted)
    try:
        with pytest.raises(KeyboardInterrupt, match="was interrupted"):
            chain(2).execute()
    finally:
        remote_table_exec._INTERRUPTED.reset(token)


def test_an_error_on_a_fresh_stack_reaches_the_caller(
    fresh_stack_threads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(self, *args, **kwargs):
        raise RuntimeError("inner hop failed")

    monkeypatch.setattr(xo.Table, "to_pyarrow_batches", failing)
    node = chain(1).op().find(remote_table_exec.RemoteTable)[0]

    with pytest.raises(RuntimeError, match="inner hop failed"):
        remote_table_exec.open_on_fresh_stack(node)


@needs_serialized_sqlite
def test_sqlite_connects_usable_from_another_thread() -> None:
    con = xo.sqlite.connect()
    tables = []
    thread = threading.Thread(target=lambda: tables.append(con.list_tables()))
    thread.start()
    thread.join()

    assert tables == [[]]


def test_frames_in_use_counts_this_stack() -> None:
    def nested(depth: int) -> int:
        return remote_table_exec._frames_in_use() if depth == 0 else nested(depth - 1)

    assert nested(10) - nested(0) == 10
    assert nested(0) < sys.getrecursionlimit()


def in_thread(fn: Callable[[], object]) -> list[object]:
    outcome = []

    def run() -> None:
        try:
            outcome.append(fn())
        except Exception as error:
            outcome.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    return outcome


@needs_serialized_sqlite
def test_sqlite_keeps_a_same_thread_check_the_caller_asks_for() -> None:
    con = xo.sqlite.connect(check_same_thread=True)

    (outcome,) = in_thread(con.list_tables)

    assert isinstance(outcome, sqlite3.ProgrammingError)


@pytest.mark.parametrize(
    ("in_use", "room"),
    (pytest.param(500, True, id="at-half"), pytest.param(501, False, id="past-half")),
)
def test_a_hop_has_room_while_half_the_limit_is_free(
    monkeypatch: pytest.MonkeyPatch, in_use: int, room: bool
) -> None:
    monkeypatch.setattr(remote_table_exec.sys, "getrecursionlimit", lambda: 1000)
    monkeypatch.setattr(remote_table_exec, "_frames_in_use", lambda: in_use)

    assert remote_table_exec.has_stack_room() is room


class Reader:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def hop(to_pyarrow_batches: Callable[..., object]) -> SimpleNamespace:
    """A stand-in RemoteTable whose stream ``to_pyarrow_batches`` opens."""
    return SimpleNamespace(
        remote_expr=SimpleNamespace(to_pyarrow_batches=to_pyarrow_batches)
    )


@pytest.fixture
def interrupt_once_started(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Interrupt the caller's first wait once the hop has ``started``; later
    waits are real."""
    started = threading.Event()
    real_wait = remote_table_exec.wait_for
    waits = []

    def wait_for(done: threading.Event) -> None:
        waits.append(done)
        if len(waits) == 1:
            assert started.wait(5)
            raise KeyboardInterrupt
        real_wait(done)

    monkeypatch.setattr(remote_table_exec, "wait_for", wait_for)
    return started


def test_an_interrupted_caller_stops_the_hop_and_waits_for_it(
    interrupt_once_started: threading.Event,
) -> None:
    stopped, ended = threading.Event(), threading.Event()

    def until_interrupted(**kwargs: object) -> None:
        interrupt_once_started.set()
        try:
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                remote_table_exec.raise_if_interrupted()  # the next hop's check
                time.sleep(0.01)
        except KeyboardInterrupt:
            stopped.set()
            raise
        finally:
            time.sleep(0.05)  # still cleaning up when the interrupt arrives
            ended.set()

    with pytest.raises(KeyboardInterrupt):
        remote_table_exec.open_on_fresh_stack(hop(until_interrupted))

    assert stopped.is_set()
    assert ended.is_set()


def test_an_interrupted_caller_closes_the_stream_the_hop_still_opened(
    interrupt_once_started: threading.Event,
) -> None:
    reader = Reader()

    def opens_anyway(**kwargs: object) -> Reader:
        interrupt_once_started.set()
        time.sleep(0.05)
        return reader

    with pytest.raises(KeyboardInterrupt):
        remote_table_exec.open_on_fresh_stack(hop(opens_anyway))

    assert reader.closed


def test_a_fresh_stack_joins_the_interrupt_of_the_chain_it_continues() -> None:
    interrupted = threading.Event()
    interrupted.set()
    token = remote_table_exec._INTERRUPTED.set(interrupted)
    try:
        with pytest.raises(KeyboardInterrupt, match="was interrupted"):
            remote_table_exec.open_on_fresh_stack(
                hop(lambda **kwargs: remote_table_exec.raise_if_interrupted())
            )
    finally:
        remote_table_exec._INTERRUPTED.reset(token)


caller_value = contextvars.ContextVar("caller_value", default=None)


def test_a_fresh_stack_runs_in_the_callers_context() -> None:
    token = caller_value.set("from the caller")
    try:
        seen = remote_table_exec.open_on_fresh_stack(
            hop(lambda **kwargs: caller_value.get())
        )
    finally:
        caller_value.reset(token)

    assert seen == "from the caller"
