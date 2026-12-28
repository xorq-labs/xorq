import json
import logging
import logging.handlers
import os
import pathlib
import threading
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest
import structlog
from opentelemetry.trace import StatusCode
from structlog.testing import LogCapture

import xorq.api as xo
import xorq.config
from xorq.caching import CacheEvent, ParquetSnapshotCache, report_cache_event
from xorq.common.utils.logging_utils import (
    PARENT_RUN_ID_ENV,
    RUN_ID_ENV,
    RunLogger,
    _NullRunLogger,
    get_log_path,
    log_initial_state,
)


@pytest.fixture(name="log_output")
def fixture_log_output():
    return LogCapture()


@contextmanager
def _structlog_configured(**config):
    # structlog's configuration is process-wide: put it back, or every later
    # test in this worker logs into this test's LogCapture instead of stdlib
    # logging, and a `caplog` assertion elsewhere sees nothing
    saved = structlog.get_config()
    structlog.configure(**config)
    try:
        yield
    finally:
        structlog.configure(**saved)


@pytest.fixture(autouse=True)
def fixture_configure_structlog(log_output):
    with _structlog_configured(processors=[log_output]):
        yield


def test_structlog_configuration_is_put_back(log_output):
    before = structlog.get_config()
    with _structlog_configured(processors=[LogCapture()]):
        assert structlog.get_config()["processors"] != before["processors"]

    assert structlog.get_config()["processors"] == before["processors"]


def _has_event(events, event_name):
    return any(entry.get("event", "") == event_name for entry in events)


def test_logging_with_git(log_output):
    log_initial_state()

    assert _has_event(log_output.entries, "git state")
    assert not _has_event(log_output.entries, "xorq version")


def test_logging_without_git(log_output, tmp_path):
    log_initial_state(cwd=tmp_path)

    assert not _has_event(log_output.entries, "git state")
    assert _has_event(log_output.entries, "xorq version")


def test_temp_log_path():
    bad_log_path = "/nonexistantandunwritablepath/"
    log_path = pathlib.Path(get_log_path(bad_log_path))
    assert log_path.exists()
    with pytest.raises(ValueError):
        log_path.relative_to(bad_log_path)


def test_log_span_event_writes_to_both(tmp_path):
    run_dir = tmp_path / "test-run"
    run_dir.mkdir()
    rl = RunLogger(run_dir=run_dir)
    span = MagicMock()

    rl.log_span_event(span, "my.event", {"key": "val"})

    span.add_event.assert_called_once_with("my.event", {"key": "val"})
    events = [
        json.loads(line) for line in (run_dir / "run.jsonl").read_text().splitlines()
    ]
    assert len(events) == 1
    assert events[0]["event"] == "my.event"
    assert events[0]["key"] == "val"


def test_log_span_event_none_span(tmp_path):
    run_dir = tmp_path / "test-run"
    run_dir.mkdir()
    rl = RunLogger(run_dir=run_dir)

    rl.log_span_event(None, "my.event", {"k": 1})

    events = [
        json.loads(line) for line in (run_dir / "run.jsonl").read_text().splitlines()
    ]
    assert len(events) == 1
    assert events[0]["event"] == "my.event"


@pytest.mark.library
def test_log_span_event_drops_none_attributes_from_span(tmp_path):
    # Regression test for #1940: span.add_event must drop None attrs
    run_dir = tmp_path / "test-run"
    run_dir.mkdir()
    rl = RunLogger(run_dir=run_dir)
    span = MagicMock()

    rl.log_span_event(span, "my.event", {"good": "val", "limit": None, "ttl": None})

    span.add_event.assert_called_once_with("my.event", {"good": "val"})

    events = [
        json.loads(line) for line in (run_dir / "run.jsonl").read_text().splitlines()
    ]
    assert len(events) == 1
    assert events[0]["good"] == "val"
    assert events[0]["limit"] is None
    assert events[0]["ttl"] is None


def test_log_event_none_fields(tmp_path):
    run_dir = tmp_path / "test-run"
    run_dir.mkdir()
    rl = RunLogger(run_dir=run_dir)

    rl.log_event("bare.event")

    events = [
        json.loads(line) for line in (run_dir / "run.jsonl").read_text().splitlines()
    ]
    assert events[0]["event"] == "bare.event"


def test_from_expr_hash_sets_span_ok(tmp_path):
    span = MagicMock()
    span.get_span_context.return_value = None

    with RunLogger.from_expr_hash("hash1", runs_dir=tmp_path, span=span) as rl:
        rl.log_event("inside")

    span.set_status.assert_called_once_with(StatusCode.OK)
    span.record_exception.assert_not_called()


def test_from_expr_hash_sets_span_error(tmp_path):
    span = MagicMock()
    span.get_span_context.return_value = None

    with pytest.raises(RuntimeError, match="boom"):
        with RunLogger.from_expr_hash("hash2", runs_dir=tmp_path, span=span):
            raise RuntimeError("boom")

    span.set_status.assert_called_once_with(StatusCode.ERROR, "boom")
    span.record_exception.assert_called_once()


def test_from_expr_hash_no_span(tmp_path):
    with RunLogger.from_expr_hash("hash3", runs_dir=tmp_path) as rl:
        rl.log_event("no_span")

    meta = json.loads((rl.run_dir / "meta.json").read_text())
    assert meta["status"] == "ok"


def test_from_expr_hash_finalizes_with_span_context(tmp_path):
    span = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.trace_id = 0x1234567890ABCDEF1234567890ABCDEF
    mock_ctx.is_valid = True
    span.get_span_context.return_value = mock_ctx

    with RunLogger.from_expr_hash("hash4", runs_dir=tmp_path, span=span) as rl:
        pass

    meta = json.loads((rl.run_dir / "meta.json").read_text())
    assert meta["status"] == "ok"
    assert "otel_trace_id" in meta


def test_rotating_file_handler_rotates(tmp_path):
    log_file = tmp_path / "xorq.log"
    max_bytes = 1024

    handler = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=max_bytes, backupCount=3
    )
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            processors=[structlog.processors.JSONRenderer()],
        )
    )
    test_logger = logging.getLogger("test_rotation")
    test_logger.setLevel(logging.DEBUG)
    test_logger.addHandler(handler)

    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.make_filtering_bound_logger(logging.DEBUG),
    )

    logger = structlog.get_logger("test_rotation")
    for i in range(200):
        logger.info("padding", i=i, data="x" * 50)

    assert log_file.exists()
    assert (tmp_path / "xorq.log.1").exists()

    test_logger.removeHandler(handler)
    handler.close()


def test_null_run_logger_is_noop():
    nrl = _NullRunLogger()
    nrl.log_event("x", {"a": 1})
    nrl.log_span_event(MagicMock(), "x", {"a": 1})
    nrl.finalize(status="ok", span_context=None, error=None)


def test_record_lands_in_meta_and_a_later_value_replaces(tmp_path):
    with RunLogger.from_expr_hash("hash5", runs_dir=tmp_path) as rl:
        rl.record(catalog_path="/a", cache_hit=False)
        rl.record(cache_hit=True)

    meta = json.loads((rl.run_dir / "meta.json").read_text())
    assert meta["catalog_path"] == "/a"
    assert meta["cache_hit"] is True


def test_record_cache_events_logs_each_and_records_the_last_at_depth_zero(tmp_path):
    # a node materialized before the outermost one, then the outermost, then
    # a node reached while the outermost was being filled
    before = CacheEvent(key="inner-key", hit=True, path="/c/inner-key.parquet")
    outer = CacheEvent(key="outer-key", hit=False, path="/c/outer-key.parquet")
    during = CacheEvent(key="nested-key", hit=False, path="/c/n.parquet", depth=1)
    with RunLogger.from_expr_hash("hash6", runs_dir=tmp_path) as rl:
        with rl.record_cache_events():
            for event in (before, outer, during):
                report_cache_event(event)
        # outside the context nothing is listening
        report_cache_event(CacheEvent(key="unobserved-key", hit=True))

    events = [
        json.loads(line) for line in (rl.run_dir / "run.jsonl").read_text().splitlines()
    ]
    assert [(e["event"], e["key"], e["depth"]) for e in events] == [
        ("cache.hit", "inner-key", 0),
        ("cache.miss", "outer-key", 0),
        ("cache.miss", "nested-key", 1),
    ]
    meta = json.loads((rl.run_dir / "meta.json").read_text())
    assert (meta["cache_key"], meta["cache_hit"], meta["cache_path"]) == (
        "outer-key",
        False,
        "/c/outer-key.parquet",
    )


def test_a_cache_node_that_fails_to_fill_records_no_cache_key(tmp_path):
    # its parquet directory is a file, so writing the artifact fails
    (base := tmp_path / "parquet").write_text("")
    cache = ParquetSnapshotCache.from_kwargs(base_path=base)
    expr = xo.memtable({"a": [1, 2]}).cache(cache)
    with RunLogger.from_expr_hash("hash16", runs_dir=tmp_path) as rl:
        with rl.record_cache_events(), pytest.raises(NotADirectoryError):
            expr.execute()
        rl.record(probe=True)

    meta = _meta(rl)
    assert meta["probe"] is True
    assert not {"cache_key", "cache_hit", "cache_path"} & set(meta)


def test_a_run_without_cache_events_records_no_cache_key(tmp_path):
    with RunLogger.from_expr_hash("hash7", runs_dir=tmp_path) as rl:
        with rl.record_cache_events():
            pass

    meta = json.loads((rl.run_dir / "meta.json").read_text())
    assert not {"cache_key", "cache_hit", "cache_path"} & set(meta)


def _as_child_of(monkeypatch, parent_run_id="", run_id=""):
    """Run as a process re-invoked by *parent_run_id* and told to record under
    *run_id* (``""`` for neither): ``env_config`` is built from the
    environment at import."""
    monkeypatch.setattr(
        "xorq.config.env_config",
        xorq.config.env_config.clone(
            **{PARENT_RUN_ID_ENV: parent_run_id, RUN_ID_ENV: run_id}
        ),
    )
    # a new process has not taken its assigned ID yet
    monkeypatch.setattr(
        "xorq.common.utils.logging_utils._assigned_run_id_taken", threading.Event()
    )
    # taking pops these from os.environ: register them so they come back
    for name in (RUN_ID_ENV, PARENT_RUN_ID_ENV):
        monkeypatch.delenv(name, raising=False)


def _meta(rl):
    return json.loads((rl.run_dir / "meta.json").read_text())


def test_from_expr_hash_records_the_parent_run_id_on_the_first_run_only(
    tmp_path, monkeypatch
):
    _as_child_of(monkeypatch, parent_run_id="parent-id", run_id="assigned-id")
    with RunLogger.from_expr_hash("hash8", runs_dir=tmp_path) as first:
        pass
    # the parent re-invoked this process for one run
    with RunLogger.from_expr_hash("hash17", runs_dir=tmp_path) as second:
        pass

    assert _meta(first)["parent_run_id"] == "parent-id"
    assert "parent_run_id" not in _meta(second)


@pytest.mark.parametrize("second_hash", ["hash11", "hash13"])
def test_from_expr_hash_records_under_the_assigned_run_id_once(
    tmp_path, monkeypatch, second_hash
):
    _as_child_of(monkeypatch, run_id="assigned-id")
    with RunLogger.from_expr_hash("hash11", runs_dir=tmp_path) as first:
        pass
    # the ID was for one run: a second run in the same process gets its own,
    # under the same expression or another
    with RunLogger.from_expr_hash(second_hash, runs_dir=tmp_path) as second:
        pass

    assert first.run_id == "assigned-id"
    assert second.run_id != "assigned-id"
    assert _meta(first)["run_id"] == "assigned-id"
    assert _meta(second)["run_id"] == second.run_id


def test_a_taken_run_id_is_not_inherited(tmp_path, monkeypatch):
    _as_child_of(monkeypatch, parent_run_id="parent-id", run_id="assigned-id")
    monkeypatch.setenv(RUN_ID_ENV, "assigned-id")
    monkeypatch.setenv(PARENT_RUN_ID_ENV, "parent-id")
    with RunLogger.from_expr_hash("hash14", runs_dir=tmp_path) as rl:
        pass

    assert rl.run_id == "assigned-id"
    environ = os.environ  # xorq-style: disable=os-environ
    assert not {RUN_ID_ENV, PARENT_RUN_ID_ENV} & set(environ)


@pytest.mark.parametrize("run_id", ["a.b", "x" * 128])
def test_a_plain_name_is_taken(tmp_path, monkeypatch, run_id):
    _as_child_of(monkeypatch, run_id=run_id)
    with RunLogger.from_expr_hash("hash18", runs_dir=tmp_path) as rl:
        pass

    assert rl.run_id == run_id


@pytest.mark.parametrize(
    "run_id",
    [
        "../escaped",
        "a/b",
        "a\\b",
        ".",
        "..",
        ".hidden",
        "/abs/run",
        "x" * 129,
        "a b",
        "abc\n",
        "\u00e9",
        "",
    ],
)
def test_an_assigned_run_id_that_is_not_a_plain_name_is_never_taken(
    tmp_path, monkeypatch, run_id
):
    # "" stands for no assigned ID at all
    _as_child_of(monkeypatch, parent_run_id="parent-id", run_id=run_id)
    monkeypatch.setenv(RUN_ID_ENV, run_id)
    monkeypatch.setenv(PARENT_RUN_ID_ENV, "parent-id")
    with RunLogger.from_expr_hash("hash15", runs_dir=tmp_path / "runs") as rl:
        pass

    assert rl.run_dir.parent == tmp_path / "runs" / "hash15"
    assert rl.run_id != run_id
    assert sorted(p.name for p in tmp_path.iterdir()) == ["runs"]
    # the parent re-invoked no run of this process that it can find
    assert "parent_run_id" not in _meta(rl)
    # not taken, so left in place: valid IDs are popped once taken
    environ = os.environ  # xorq-style: disable=os-environ
    assert (environ[RUN_ID_ENV], environ[PARENT_RUN_ID_ENV]) == (run_id, "parent-id")


def test_child_env_hands_down_both_ids(tmp_path):
    with RunLogger.from_expr_hash("hash12", runs_dir=tmp_path) as rl:
        env = dict(rl.child_env("child-id"))

    assert env == {PARENT_RUN_ID_ENV: rl.run_id, RUN_ID_ENV: "child-id"}


def _record_child(monkeypatch, runs_dir, parent, child_run_id, **fields):
    _as_child_of(monkeypatch, parent_run_id=parent.run_id, run_id=child_run_id)
    with RunLogger.from_expr_hash("hash9", runs_dir=runs_dir) as child:
        child.record(**fields)
    _as_child_of(monkeypatch)
    return child


def test_adopt_child_takes_the_cache_fields_of_the_assigned_record(
    tmp_path, monkeypatch
):
    with RunLogger.from_expr_hash("hash9", runs_dir=tmp_path) as parent:
        # another run of the same expression naming this parent: not the one
        # assigned, so not read
        _record_child(monkeypatch, tmp_path, parent, "other-id", cache_key="other")
        child = _record_child(
            monkeypatch,
            tmp_path,
            parent,
            "child-id",
            cache_key="child-key",
            cache_hit=False,
            cache_path="/c/k",
        )
        parent.adopt_child("child-id")

    meta = _meta(parent)
    assert child.run_id == meta["child_run_id"] == "child-id"
    assert (meta["cache_key"], meta["cache_hit"], meta["cache_path"]) == (
        "child-key",
        False,
        "/c/k",
    )
    assert "parent_run_id" not in meta


def test_adopt_child_reads_only_the_assigned_record(tmp_path, monkeypatch):
    """A corrupt sibling is never opened, so it cannot fail the parent."""
    with RunLogger.from_expr_hash("hash13", runs_dir=tmp_path) as parent:
        sibling = tmp_path / "hash13" / "sibling-id"
        sibling.mkdir()
        (sibling / "meta.json").write_text('{"parent_run_id": ')
        _as_child_of(monkeypatch, parent_run_id=parent.run_id, run_id="child-id")
        with RunLogger.from_expr_hash("hash13", runs_dir=tmp_path) as child:
            child.record(cache_key="child-key")
        _as_child_of(monkeypatch)
        parent.adopt_child("child-id")

    assert _meta(parent)["cache_key"] == "child-key"


@pytest.mark.parametrize(
    "child_meta",
    (
        pytest.param(None, id="absent"),
        pytest.param('{"parent_run_id": ', id="truncated"),
        pytest.param(
            '{"parent_run_id": "someone-else", "cache_key": "k"}', id="other-parent"
        ),
        pytest.param('["not", "a", "record"]', id="not-a-record"),
    ),
)
def test_adopt_child_records_nothing_and_never_raises(tmp_path, child_meta):
    with RunLogger.from_expr_hash("hash10", runs_dir=tmp_path) as rl:
        if child_meta is not None:
            child_dir = tmp_path / "hash10" / "child-id"
            child_dir.mkdir()
            (child_dir / "meta.json").write_text(child_meta)
        rl.adopt_child("child-id")

    meta = _meta(rl)
    assert meta["status"] == "ok"
    assert not {"child_run_id", "cache_key"} & set(meta)


def test_null_run_logger_accepts_the_recording_calls():
    rl = _NullRunLogger()
    rl.record(cache_key="k")
    with rl.record_cache_events():
        pass
    assert rl.child_env("child-id") == ()
    rl.adopt_child("child-id")
