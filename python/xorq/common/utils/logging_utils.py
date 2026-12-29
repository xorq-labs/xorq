from __future__ import annotations

import datetime
import functools
import hashlib
import importlib.metadata
import json
import logging.handlers
import os
import pathlib
import re
import subprocess
import tempfile
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import structlog
from attr import field, frozen


if TYPE_CHECKING:
    from opentelemetry.trace import SpanContext

from attr.validators import instance_of

from xorq.common.enums import RunLogFile
from xorq.common.utils.env_utils import EnvConfigable, env_templates_dir


default_log_path = pathlib.Path("~/.config/xorq/xorq.log").expanduser()

_log_env_config = EnvConfigable.subclass_from_env_file(
    env_templates_dir.joinpath(".env.xorq.template"),
    prefix="XORQ_",
).from_env()


def _git_is_present(cwd=None):
    if cwd is None:
        cwd = pathlib.Path().absolute()

    return any(p for p in (cwd, *cwd.parents) if p.joinpath(".git").exists())


def get_git_state(hash_diffs):
    commit, diff, diff_cached = (
        subprocess.check_output(lst).decode().strip()
        for lst in (
            ["git", "rev-parse", "HEAD"],
            ["git", "diff"],
            ["git", "diff", "--cached"],
        )
    )
    git_state = {
        "commit": commit,
        "diff": diff,
        "diff_cached": diff_cached,
    }
    if hash_diffs:
        for key in ("diff", "diff_cached"):
            git_state[f"{key}_hash"] = hashlib.md5(
                git_state.pop(key).encode()
            ).hexdigest()
    return git_state


def log_initial_state(hash_diffs=False, cwd=None):
    logger = structlog.get_logger(__name__)
    logger.info("initial log level", log_level=log_level)
    try:
        if _git_is_present(cwd=cwd):
            git_state = get_git_state(hash_diffs=hash_diffs)
            logger.info(
                "git state",
                **git_state,
            )
        else:
            import xorq  # noqa: PLC0415

            logger.info("xorq version", version=xorq.__version__)
    except Exception:
        logger.exception("failed to log git repo info")


def get_log_path(log_path=default_log_path):
    try:
        log_path.parent.mkdir(exist_ok=True, parents=True)
    except Exception:
        _, log_path = tempfile.mkstemp(suffix=".log", prefix="xorq-")
    return log_path


def get_print_logger():
    logger = structlog.wrap_logger(
        structlog.PrintLogger(),
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
    )
    return logger


# https://betterstack.com/community/guides/logging/structlog/
_configured_log_path = pathlib.Path(_log_env_config.log_path).expanduser()
log_path = get_log_path(log_path=_configured_log_path)
_log_level_str = _log_env_config.log_level.upper()

if _log_level_str != "OFF":
    log_level = getattr(logging, _log_level_str)
    _xorq_logger = logging.getLogger("xorq")
    _xorq_logger.setLevel(log_level)
    _MAX_LOG_BYTES = 50 * 2**20
    try:
        _rfh = logging.handlers.RotatingFileHandler(
            log_path, maxBytes=_MAX_LOG_BYTES, backupCount=3
        )
        _rfh.setFormatter(
            structlog.stdlib.ProcessorFormatter(
                processors=[
                    structlog.processors.dict_tracebacks,
                    structlog.processors.JSONRenderer(),
                ],
            )
        )
        _xorq_logger.addHandler(_rfh)
    except Exception as e:
        import warnings  # noqa: PLC0415

        warnings.warn(f"xorq: file logging disabled: {e}", stacklevel=2)
else:
    log_level = logging.CRITICAL

structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
    ],
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.make_filtering_bound_logger(log_level),
)
get_logger = structlog.get_logger

if _log_level_str != "OFF":
    log_initial_state()


# ---------------------------------------------------------------------------
# Persistent run logging
# ---------------------------------------------------------------------------
# Each invocation of ``xorq run`` is assigned a unique run ID and its events
# are written to disk so they can be inspected later.
#
# Directory layout::
#
#     ~/.local/share/xorq/runs/
#       <expr_hash>/
#         <run_id>/            # e.g. 550e8400-e29b-41d4-a716-446655440000
#           run.jsonl          # append-only event log (one JSON object per line)
#           meta.json          # summary written on completion
#
# The run ID is a UUID4, unique across all runs.
#
# ``meta.json`` holds the run's parameters and what the run found out while it
# ran (`RunLogger.record`). A cached run records the cache node its result
# came from: ``cache_key``, ``cache_hit`` and ``cache_path``. A run that
# re-invokes itself in another environment chooses the child's run ID and
# hands both IDs down (`RunLogger.child_env`): the child records under the ID
# it was given, with ``parent_run_id``, and the parent reads that one record
# and adopts its findings (`RunLogger.adopt_child`).

PARENT_RUN_ID_ENV = "XORQ_PARENT_RUN_ID"
RUN_ID_ENV = "XORQ_RUN_ID"
# what a parent run takes from the child that executed for it
ADOPTED_FIELDS = ("cache_key", "cache_hit", "cache_path")


def get_xorq_runs_dir() -> Path:
    # NOTE: modifying env var XORQ_RUNS_LOGS_DIR won't have any impact after first import
    from xorq.config import env_config  # noqa: PLC0415

    if path := env_config.XORQ_RUNS_LOGS_DIR:
        return Path(path).expanduser()
    return Path("~/.local/share/xorq/runs").expanduser()


def get_parent_run_id() -> str | None:
    # read at first import, like XORQ_RUNS_LOGS_DIR: a re-invoked process has
    # it in its environment from the start
    from xorq.config import env_config  # noqa: PLC0415

    return env_config.XORQ_PARENT_RUN_ID or None


def new_run_id() -> str:
    """A fresh run ID: a UUID4."""
    return str(uuid.uuid4())


def get_assigned_run_id() -> str | None:
    # the run ID a re-invoking parent chose for this process, read at import
    from xorq.config import env_config  # noqa: PLC0415

    return env_config.XORQ_RUN_ID or None


_assigned_run_id_lock = threading.Lock()
_assigned_run_id_taken = threading.Event()
# a plain directory name: no separator, no leading dot (so
# neither "." nor ".."), and well under the 255-byte name limit of common
# filesystems
_assigned_run_id_pattern = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")


def take_assigned_run_ids() -> tuple[str | None, str | None]:
    """The run ID a re-invoking parent assigned this process
    (`get_assigned_run_id`) and that parent's own (`get_parent_run_id`), for
    this process's first run: they name one run. ``(None, None)`` for a later
    run, and when no ID was assigned or the assigned one is not a plain name
    (letters, digits, ``_``, ``-`` and ``.``, not leading; at most 128).

    Taking them removes ``XORQ_RUN_ID`` and ``XORQ_PARENT_RUN_ID`` from
    ``os.environ``, so a process started after that does not inherit them. A
    process started before it, and a value that was never taken, still do.
    """
    assigned = get_assigned_run_id()
    if assigned is None or not _assigned_run_id_pattern.fullmatch(assigned):
        return None, None
    with _assigned_run_id_lock:
        if _assigned_run_id_taken.is_set():
            return None, None
        _assigned_run_id_taken.set()
        for name in (RUN_ID_ENV, PARENT_RUN_ID_ENV):
            os.environ.pop(name, None)  # xorq-style: disable=os-environ
    return assigned, get_parent_run_id()


@functools.cache
def _get_xorq_version() -> str:
    try:
        return importlib.metadata.version("xorq")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


@frozen
class RunLogger:
    """Writes structured events to run.jsonl and a summary to meta.json."""

    run_dir: Path = field(validator=instance_of(Path))
    params_tuple = field(validator=instance_of(tuple), default=())
    _started_at = field(init=False)
    _fh = field(init=False)
    # what the run finds out while it runs; the one mutable member, written
    # only through `record` and read once, by `finalize`
    _recorded = field(init=False, factory=dict)

    def __attrs_post_init__(self):
        object.__setattr__(
            self,
            "_started_at",
            datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )
        object.__setattr__(self, "_fh", self._log_path.open("a", encoding="utf-8"))

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    @property
    def _log_path(self) -> Path:
        return self.run_dir / RunLogFile.LOG

    @property
    def _meta_path(self) -> Path:
        return self.run_dir / RunLogFile.META

    @property
    def _finalized(self) -> bool:
        return self._meta_path.exists()

    def log_event(self, event: str, fields: dict = None):
        record = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "event": event,
            **(fields or {}),
        }
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def log_span_event(self, span, event: str, fields: dict = None):
        """Log to both the run log and an OTel span."""
        self.log_event(event, fields)
        if span is not None:
            span.add_event(
                event,
                {k: v for k, v in (fields or {}).items() if v is not None},
            )

    def record(self, **fields):
        """Add *fields* to ``meta.json``; a later value replaces an earlier one."""
        self._recorded.update(fields)

    @contextmanager
    def record_cache_events(self):
        """Log every cache node materialized in this context, and record the
        outermost one as the run's, the node holding the run's result: the
        last event at depth 0 (`xorq.caching.observe_cache_events`).
        """
        from xorq.caching import observe_cache_events  # noqa: PLC0415

        def sink(event):
            self.log_event(
                "cache.hit" if event.hit else "cache.miss",
                {"key": event.key, "path": event.path, "depth": event.depth},
            )
            if event.depth == 0:
                self.record(
                    cache_key=event.key,
                    cache_hit=event.hit,
                    cache_path=event.path,
                )

        with observe_cache_events(sink):
            yield

    def child_env(self, child_run_id: str) -> tuple[tuple[str, str], ...]:
        """Environment overrides for a process this run re-invokes: this run's
        ID as its parent's, and *child_run_id* as its own."""
        return ((PARENT_RUN_ID_ENV, self.run_id), (RUN_ID_ENV, child_run_id))

    def adopt_child(self, child_run_id: str):
        """Record what the run this one re-invoked found, read from the one
        record it was told to write (`child_env`). Nothing is recorded, and
        nothing raised, when that record is absent (the child's xorq predates
        ``XORQ_RUN_ID``, or it died first), unreadable, or names another
        parent. Not caught: a record nested deeper than the JSON reader's
        recursion limit raises ``RecursionError``. The adopted fields are taken
        as the child wrote them, unchecked.
        """
        try:
            meta = Run(run_dir=self.run_dir.parent / child_run_id).read_meta()
        except (OSError, ValueError):
            return
        match meta:
            case {"parent_run_id": parent} if parent == self.run_id:
                self.record(
                    child_run_id=child_run_id,
                    **{k: meta[k] for k in ADOPTED_FIELDS if k in meta},
                )
            case _:
                return

    def finalize(
        self,
        status: str,
        span_context: SpanContext = None,
        error: str = None,
    ):
        """Write meta.json and close the log file. Idempotent."""
        if self._finalized:
            return

        meta = {
            "run_id": self.run_id,
            "xorq_version": _get_xorq_version(),
            "started_at": self._started_at,
            "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "status": status,
            **dict(self.params_tuple),
            **self._recorded,
            **(
                {"otel_trace_id": otel_trace_id}
                if (otel_trace_id := RunLogger._get_otel_trace_id(span_context))
                is not None
                else {}
            ),
            **({"error": error} if error is not None else {}),
        }
        try:
            self._fh.close()
            self._meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        except Exception:
            pass

    @staticmethod
    def _make_run_id() -> str:
        return new_run_id()

    @classmethod
    def _new_run_dir(cls, expr_dir: Path, assigned: str | None) -> Path:
        """Create this run's directory: under *assigned* (`take_assigned_run_ids`)
        when there is one and that directory is free, else under a fresh ID. A
        taken directory keeps the earlier run's record."""
        expr_dir.mkdir(parents=True, exist_ok=True)
        if assigned:
            try:
                (run_dir := expr_dir / assigned).mkdir()
                return run_dir
            except FileExistsError:
                pass
        (run_dir := expr_dir / cls._make_run_id()).mkdir()
        return run_dir

    @staticmethod
    def _compute_file_metrics(output_format, output_path) -> dict:
        metrics = {}
        if output_path and output_path != "-":
            output_file = Path(output_path)
            if output_file.is_file():
                metrics["bytes"] = output_file.stat().st_size
                if str(output_format) == "parquet":
                    try:
                        import pyarrow.parquet as pq  # noqa: PLC0415

                        metrics["rows"] = pq.read_metadata(output_file).num_rows
                    except ImportError:
                        pass
        return metrics

    @staticmethod
    def _get_otel_trace_id(span_ctx: SpanContext) -> str | None:
        otel_trace_id = (
            format(span_ctx.trace_id, "032x")
            if span_ctx and span_ctx.is_valid
            else None
        )
        return otel_trace_id

    @classmethod
    @contextmanager
    def from_expr_hash(
        cls, expr_hash: str, *, params_tuple: tuple = None, runs_dir=None, span=None
    ):
        """Context manager that creates a :class:`RunLogger` and finalizes it on exit.

        If the run store directory cannot be created (e.g. permission error), a
        no-op :class:`_NullRunLogger` is yielded so the actual run is not affected.

        When *span* is provided, sets its status on exit and records exceptions,
        so callers don't need a separate try/except for span bookkeeping.
        """
        try:
            runs_dir_path = (
                Path(runs_dir) if runs_dir is not None else get_xorq_runs_dir()
            )
            assigned, parent_run_id = take_assigned_run_ids()
            run_dir = cls._new_run_dir(runs_dir_path / expr_hash, assigned)
            rl = cls(
                run_dir=run_dir,
                params_tuple=params_tuple or (("expr_hash", expr_hash),),
            )
            if parent_run_id:
                rl.record(parent_run_id=parent_run_id)
        except IOError:
            rl = _NullRunLogger()

        error_msg = None
        try:
            yield rl
        except Exception as exc:
            error_msg = str(exc)
            if span is not None:
                from xorq.common.utils.otel_utils import set_span_error  # noqa: PLC0415

                set_span_error(span, exc)
            raise
        else:
            if span is not None:
                from xorq.common.utils.otel_utils import set_span_ok  # noqa: PLC0415

                set_span_ok(span)
        finally:
            span_context = span.get_span_context() if span is not None else None
            rl.finalize(
                status="error" if error_msg else "ok",
                error=error_msg,
                span_context=span_context,
            )


class _NullRunLogger:
    """No-op RunLogger used when the run store cannot be initialized."""

    run_id = None
    run_dir = None

    def log_event(self, event: str, fields: dict = None):
        pass

    def log_span_event(self, span, event: str, fields: dict = None):
        pass

    def record(self, **fields):
        pass

    @contextmanager
    def record_cache_events(self):
        yield

    def child_env(self, child_run_id: str) -> tuple[tuple[str, str], ...]:
        return ()

    def adopt_child(self, child_run_id: str):
        pass

    def finalize(self, **kwargs):
        pass


@frozen
class Run:
    """A single recorded run, readable from disk."""

    run_dir: Path = field(validator=instance_of(Path))

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    @property
    def _meta_path(self) -> Path:
        return self.run_dir / RunLogFile.META

    @property
    def _log_path(self) -> Path:
        return self.run_dir / RunLogFile.LOG

    def read_meta(self) -> dict | None:
        """Read ``meta.json`` for this run, or ``None`` if not yet written."""
        if not self._meta_path.exists():
            return None
        return json.loads(self._meta_path.read_text())

    def read_events(self) -> tuple[dict, ...]:
        """Read all events from ``run.jsonl`` for this run."""
        if not self._log_path.exists():
            return ()
        return tuple(
            json.loads(line)
            for line in self._log_path.read_text().splitlines()
            if line.strip()
        )


@frozen
class Runs:
    """Run store for a given expression directory."""

    expr_dir: Path = field(validator=instance_of(Path))

    @property
    def runs(self) -> tuple[Run, ...]:
        """Return Run objects most recent first."""
        return tuple(Run(run_dir=self.expr_dir / run_id) for run_id in self.list())

    def list(self) -> tuple[str, ...]:
        """Return run IDs most recent first (cheap: no Run objects created)."""
        if not self.expr_dir.exists():
            return ()
        return tuple(
            p.name
            for p in sorted(
                (p for p in self.expr_dir.iterdir() if p.is_dir()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        )
