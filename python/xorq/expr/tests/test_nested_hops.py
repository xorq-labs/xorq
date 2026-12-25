from __future__ import annotations

import sys
import threading

import pytest

import xorq.api as xo
import xorq.expr.remote_table_exec as remote_table_exec


def chain(hops: int) -> xo.Table:
    t = xo.memtable({"shop": [1, 2], "price": [1.0, 2.0]}, name="prices")
    for i in range(hops):
        t = t.into_backend(xo.connect(), name=f"hop_{i}").mutate(price=xo._.price + 1)
    return t


@pytest.fixture
def every_hop_on_a_fresh_stack(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    # leave no margin, so each hop is opened on a fresh thread
    monkeypatch.setattr(
        remote_table_exec, "FRESH_STACK_MARGIN", sys.getrecursionlimit() + 1
    )
    threads = []
    original = remote_table_exec._on_fresh_stack

    def recording(fn, /, *args, **kwargs):
        def run(*args, **kwargs):
            threads.append(threading.current_thread().name)
            return fn(*args, **kwargs)

        return original(run, *args, **kwargs)

    monkeypatch.setattr(remote_table_exec, "_on_fresh_stack", recording)
    return threads


def test_hops_opened_on_a_fresh_stack_give_the_same_rows(
    every_hop_on_a_fresh_stack: list[str],
) -> None:
    result = chain(3).execute().sort_values("shop")

    assert result["price"].tolist() == [4.0, 5.0]
    assert every_hop_on_a_fresh_stack == ["xorq-remote-hop"] * 3


def test_an_error_on_a_fresh_stack_reaches_the_caller() -> None:
    def failing() -> None:
        raise RuntimeError("inner hop failed")

    with pytest.raises(RuntimeError, match="inner hop failed"):
        remote_table_exec._on_fresh_stack(failing)


def test_sibling_hops_are_registered_one_at_a_time() -> None:
    # each sibling streams from one duckdb connection into sqlite, which reads
    # a stream whole on registering it; the second may open only after that
    duck = xo.duckdb.connect()
    lite = xo.sqlite.connect()
    s1 = xo.memtable({"k": [1, 2], "v": [10, 20]}, name="s1")
    s2 = xo.memtable({"k": [1, 2], "w": [5, 6]}, name="s2")
    a = s1.into_backend(duck, "i").mutate(v=xo._.v + 1).into_backend(lite, "a")
    b = s2.into_backend(duck, "j").mutate(w=xo._.w + 1).into_backend(lite, "b")
    expr = a.join(b, "k").into_backend(xo.connect(), "x")

    result = expr.execute().sort_values("k")

    assert result.to_dict("list") == {"k": [1, 2], "v": [11, 21], "w": [6, 7]}
