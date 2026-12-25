from __future__ import annotations

import sys
import threading
from collections.abc import Callable

import pytest

import xorq.api as xo
import xorq.expr.remote_table_exec as remote_table_exec
from xorq.vendor.ibis.backends import BaseBackend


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
    "connect",
    (
        pytest.param(xo.connect, id="datafusion"),
        pytest.param(xo.duckdb.connect, id="duckdb"),
        pytest.param(xo.sqlite.connect, id="sqlite"),
    ),
)
def test_hops_opened_on_fresh_stacks_give_the_same_rows(
    fresh_stack_threads: list[str], connect: Callable[[], BaseBackend]
) -> None:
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


def test_no_hop_is_opened_once_the_waiting_caller_is_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
