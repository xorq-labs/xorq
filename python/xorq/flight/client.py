from __future__ import annotations

import contextlib
import itertools
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Queue
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from cloudpickle import dumps, loads
from pyarrow.flight import (
    FlightClient as _FlightClient,
)

from xorq.common.utils.logging_utils import get_logger
from xorq.common.utils.rbr_utils import (
    copy_rbr_batches,
)
from xorq.flight.enums import UPLOAD_ABORTED, UploadMode
from xorq.vendor import ibis


if TYPE_CHECKING:
    from xorq.flight.server import PutCommand


def submit(fn, *args):
    # one thread per task: an exchange's tasks block on each other and on
    # the exchanges nested inside it, so a shared bounded pool can deadlock
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xorq-flight")
    fut = executor.submit(fn, *args)
    executor.shutdown(wait=False)
    return fut


logger = get_logger(__name__)


def make_put_descriptor(
    table_name: str, mode: UploadMode | str | None, kwargs: dict[str, Any]
) -> pa.flight.FlightDescriptor:
    """Pickle a ``do_put`` command into a ``FlightDescriptor``.

    Parameters
    ----------
    table_name
        Name of the target table on the server.
    mode
        A ``UploadMode`` or its string value, or ``None`` for append-or-create.
    kwargs
        Forwarded to the server backend's write.

    Returns
    -------
    pyarrow.flight.FlightDescriptor
        A command descriptor carrying a ``PutCommand``.

    Raises
    ------
    ValueError
        If ``mode`` is not a ``UploadMode`` value (explicit, ``UploadMode(mode)``),
        before anything is sent.
    TypeError
        If a value in ``kwargs`` cannot be pickled, e.g. a generator (implicit,
        from ``cloudpickle.dumps``).
    """
    command: PutCommand = {
        "table_name": table_name,
        "kwargs": kwargs,
        "mode": None if mode is None else UploadMode(mode).value,
    }
    return pa.flight.FlightDescriptor.for_command(dumps(command))


def abandon_exchange(
    writer: pa.flight.FlightStreamWriter, reader: pa.flight.FlightStreamReader
) -> None:
    """End an exchange that failed part way, without waiting on it.

    Closing the writer alone would wait for the call to finish, but the server
    is still waiting for input that will never come, and a read of its output
    is still in progress: under load the two block each other for good. So
    the call is cancelled first, which ends both, and then the writer is
    closed; its close now reports the cancel, which is dropped so the caller
    sees the input's own error.

    Contract
    --------
    Silences
        - Any ``pyarrow.ArrowException`` from closing the cancelled writer:
          the cancel's own error, or the server's if the call had already
          failed. The caller re-raises the error that made it abandon the
          exchange.
    """
    reader.cancel()
    with contextlib.suppress(pa.ArrowException):
        # no test pins this close: without it the writer's destructor closes
        # it, printing "Close() failed: Cancelled"
        writer.close()


def write_unless_closed(
    write: Callable[..., None], *args: Any
) -> pa.ArrowInvalid | None:
    """Run ``write``; return the error if the server already ended the call.

    A server that stops reading early (an exchange over a ``limit``) ends the
    call while the client is still sending, and the next write fails with
    ``ArrowInvalid: Destination already closed``. The read side still carries
    the full result, so that one error is returned, not raised; every other
    error is raised.

    Returns
    -------
    pyarrow.ArrowInvalid or None
        The "Destination already closed" error, or ``None`` if the write
        succeeded.

    Contract
    --------
    Silences
        - Any ``ArrowInvalid`` whose message contains "Destination already
          closed" is returned instead of raised, whatever closed the call:
          the server finishing early, or the server failing. In the second
          case the failure still reaches the caller through the read side.
    """
    try:
        write(*args)
    except pa.ArrowInvalid as e:
        if "Destination already closed" not in str(e):
            raise
        return e
    return None


class FlightClient:
    def __init__(
        self,
        host="localhost",
        port=8815,
        username=None,
        password=None,
        cert_chain=None,
        private_key=None,
        tls_root_certs=None,
        healthcheck_n_tries=40,
        **kwargs,
    ):
        """
        Initialize the Ibis Backend Flight Client

        Args:
            host: Server host
            port: Server port
            username: User username
            password: User password
            tls_roots: TLS Root path
        """
        bytes_kwargs = {
            k: v
            for k, v in (
                ("cert_chain", cert_chain),
                ("private_key", private_key),
                ("tls_root_certs", tls_root_certs),
            )
            if v
        }
        scheme = "grpc+tls" if bytes_kwargs else "grpc"
        self._client = _FlightClient(
            f"{scheme}://{host}:{port}", **bytes_kwargs, **kwargs
        )
        self._wait_on_healthcheck(healthcheck_n_tries)

        if username and password:
            token_pair = self._client.authenticate_basic_token(
                username.encode(), password.encode()
            )
            self._options = pa.flight.FlightCallOptions(headers=[token_pair])
        else:
            self._options = None

    def _wait_on_healthcheck(self, n_tries=None, sleep_n=1):
        for attempt_i in itertools.islice(itertools.count(), n_tries):  # noqa: B007
            try:
                self.do_action(
                    "healthcheck",
                    options=pa.flight.FlightCallOptions(timeout=1),
                )
                logger.info("done healthcheck")
                return
            except pa.ArrowIOError as e:
                if "Deadline" in str(e):
                    logger.info("Server is not ready, waiting...")
                else:
                    raise e
            except pa.flight.FlightUnavailableError as e:
                matches = (
                    "Ssl handshake failed: SSL_ERROR_SSL: error:0A000086:SSL routines::certificate verify failed",
                    "Socket closed",
                )
                if any(to_match in str(e) for to_match in matches):
                    raise e
            except pa.flight.FlightUnauthenticatedError:
                return
            except Exception:
                pass
            logger.info(f"Flight server unavailable, sleeping {sleep_n} seconds")
            time.sleep(sleep_n)
        raise RuntimeError(f"failed to connect after {attempt_i + 1} attempts")

    # FIXME: rename to execute_table, add execute that return pd.DataFrame
    def execute(self, expr, **kwargs):
        """
        Execute Expr and return results as Arrow table

        Args:
            expr: xorq Expression

        Returns:
            pa.Table
        """

        batches = self.execute_batches(expr, **kwargs)
        return batches.read_all()

    def execute_batches(self, expr, **kwargs):
        # Get FlightInfo
        flight_info = self._client.get_flight_info(
            pa.flight.FlightDescriptor.for_command(
                dumps(
                    {
                        "expr": expr,
                        **kwargs,
                    }
                )
            ),
            options=self._options,
        )

        # Get the first endpoint
        endpoint = flight_info.endpoints[0]

        # Get the result
        reader = self._client.do_get(endpoint.ticket, options=self._options)

        return reader

    def upload(
        self,
        table_name: str,
        expr: Any,
        mode: UploadMode | str | None = None,
        **kwargs: Any,
    ) -> None:
        """Execute ``expr`` locally and upload its batches; see ``upload_table``."""
        return self.upload_batches(
            table_name, expr.to_pyarrow_batches(), mode=mode, **kwargs
        )

    def upload_table(
        self,
        table_name: str,
        data: pa.Table,
        mode: UploadMode | str | None = None,
        **kwargs: Any,
    ) -> None:
        """Upload a ``pa.Table`` to the server as ``table_name``.

        Parameters
        ----------
        table_name
            Name of the target table on the server.
        data
            The rows to upload.
        mode
            A ``UploadMode`` or its string value: ``create``, ``append`` or
            ``replace``. ``None`` appends when the table exists and creates it
            otherwise.
        **kwargs
            Passed to the server backend's ``create_table`` or ``insert``.

        Raises
        ------
        ValueError
            If ``mode`` is not a ``UploadMode`` value, before anything is sent.
        TypeError
            If a value in ``kwargs`` cannot be pickled (from
            ``make_put_descriptor``), before anything is sent.
        pyarrow.ArrowException
            If the server's write fails, e.g. ``create`` on an existing table:
            ``FlightServerError``, or ``ArrowInvalid`` when the backend raised
            ``ValueError``. It surfaces at ``writer.close()``, after all of
            ``data`` has been sent.
        pyarrow.flight.FlightUnavailableError
            If the server cannot be reached (external, from ``do_put``).

        Contract
        --------
        Preconditions
            - ``kwargs`` must suit the server backend's ``create_table`` or
              ``insert``; the client cannot check this, so a bad keyword fails
              on the server, after the upload.
        """
        writer, _ = self._client.do_put(
            make_put_descriptor(table_name, mode, kwargs),
            data.schema,
            options=self._options,
        )
        writer.write_table(data)
        writer.close()

    def upload_batches(
        self,
        table_name: str,
        reader: pa.RecordBatchReader,
        mode: UploadMode | str | None = None,
        **kwargs: Any,
    ) -> None:
        """Upload a ``pa.RecordBatchReader``; see ``upload_table``.

        Parameters, modes and errors are as for ``upload_table``. If
        ``reader`` raises, the upload is aborted, so the server writes
        nothing, and the reader's exception propagates.

        Contract
        --------
        Preconditions
            - ``reader`` is consumed, and a single-use reader cannot be
              replayed: after a failed upload, the caller needs a new reader
              to retry.
        """
        writer, _ = self._client.do_put(
            make_put_descriptor(table_name, mode, kwargs),
            reader.schema,
            options=self._options,
        )

        try:
            for batch in copy_rbr_batches(reader):
                writer.write_batch(batch)
        except BaseException:
            # closing ends the stream as if complete, so tell the server first
            with contextlib.suppress(pa.ArrowException):
                writer.write_metadata(UPLOAD_ABORTED)
            with contextlib.suppress(pa.ArrowException):
                writer.close()
            raise
        writer.done_writing()
        writer.close()

    def _do_action(
        self,
        action_type: str,
        action_body: Any = None,
        options: pa.flight.FlightCallOptions | None = None,
    ) -> Iterator[Any]:
        if action_body is None:
            action_body = {}

        action = pa.flight.Action(
            action_type,
            dumps(action_body),
        )
        logger.info(f"Running action {action_type}")
        return map(
            loads,
            (
                result.body.to_pybytes()
                for result in self._client.do_action(
                    action, options=options or self._options
                )
            ),
        )

    def do_action_one(self, action_type, action_body=None, options=None):
        return next(
            self._do_action(
                action_type, action_body=action_body, options=options or self._options
            )
        )

    def do_action(self, action_type, action_body=None, options=None):
        return tuple(
            self._do_action(
                action_type, action_body=action_body, options=options or self._options
            )
        )

    def do_exchange_batches(
        self, command: str, reader: pa.RecordBatchReader
    ) -> tuple[Future[dict[str, int | bool]], pa.RecordBatchReader]:
        """Stream ``reader`` through the exchanger ``command`` on the server.

        Parameters
        ----------
        command
            Name of a registered exchanger on the server.
        reader
            The input batches; consumed once, on a background thread.

        Returns
        -------
        tuple[concurrent.futures.Future, pyarrow.RecordBatchReader]
            A future for the write and read threads (``{"n_writes",
            "n_reads", "stopped_early"}`` on success) and the result stream
            with the exchanger's output schema.

        Raises
        ------
        ValueError
            If ``command`` is not a registered exchanger, or ``reader``'s
            schema does not satisfy its input condition (before the exchange
            opens).
        Exception
            Errors from opening the exchange, writing or reading are raised
            when the returned stream is read, not from this call.

        Contract
        --------
        Silences
            - When the server ends the call before all input is sent (an
              early-stopping exchanger such as ``limit``), the stream ends
              normally with the full result, the "Destination already closed"
              error is dropped, and the future reports ``stopped_early`` with
              ``n_writes`` counting only the batches the server took.
            - The result queue is unbounded: if the caller stops reading the
              returned stream, the read thread keeps buffering the server's
              output in memory until the exchange ends.
        """

        def do_writes(
            writer: pa.flight.FlightStreamWriter, reader: pa.RecordBatchReader
        ) -> tuple[int, pa.ArrowInvalid | None]:
            writer.begin(reader.schema)
            i = -1
            for i, batch in enumerate(reader, 1):  # noqa: B007
                if (
                    closed := write_unless_closed(writer.write_batch, batch)
                ) is not None:
                    # the refused batch never reached the server
                    return i - 1, closed
            return i, write_unless_closed(writer.done_writing)

        def do_reads(_reader, queue):
            i = -1
            for i, batch in enumerate(_reader, 1):  # noqa: B007
                queue.put(batch.data)
            return i

        def do_writes_reads(command, reader, queue):
            # The consumer blocks until it sees the sentinel, so every exit path
            # must put one -- including a failure to open the exchange, which is
            # why `do_exchange` is inside the `try`. Callers drop `fut`, so an
            # exception left there goes unseen; it goes on the queue instead.
            try:
                descriptor = pa.flight.FlightDescriptor.for_command(command)
                writer, _reader = self._client.do_exchange(descriptor, self._options)
                # the writer is opened and closed inside this future, so it
                # stays alive during the writes and reads it encloses
                try:
                    # reads start first: the server may not take more input
                    # until its output is drained
                    do_reads_fut = submit(do_reads, _reader, queue)
                    (n_writes, write_error) = do_writes(writer, reader)
                    n_reads = do_reads_fut.result()
                except BaseException:
                    # a close here would wait on a call nobody can finish
                    abandon_exchange(writer, _reader)
                    raise
                writer.close()
            except BaseException as e:
                queue.put(e)
                raise
            queue.put(None)
            # the caller has the whole result; a refused write only means the
            # server stopped reading early (a limit), which is a success
            return {
                "n_writes": n_writes,
                "n_reads": n_reads,
                "stopped_early": write_error is not None,
            }

        def queue_to_rbr(schema, queue):
            def queue_to_gen(queue):
                while (value := queue.get()) is not None:
                    # re-raise where the caller can see it: the pulling thread
                    if isinstance(value, BaseException):
                        raise value
                    yield value

            return pa.RecordBatchReader.from_batches(schema, queue_to_gen(queue))

        def get_output_schema(command, reader):
            (dct,) = self.do_action("query-exchange", command, options=self._options)
            if dct is None:
                raise ValueError(f"unknown exchange {command!r}")
            schema_in = ibis.schema(reader.schema)
            if not dct["schema-in-condition"](schema_in):
                raise ValueError(
                    f"exchange {command!r} rejects input schema {schema_in}; "
                    f"it requires {dct['schema-in-required']}"
                )
            return dct["calc-schema-out"](schema_in).to_pyarrow()

        queue = Queue()
        output_schema = get_output_schema(command, reader)
        fut = submit(do_writes_reads, command, reader, queue)
        rbr = queue_to_rbr(output_schema, queue)
        return fut, rbr

    def do_exchange(self, command, expr):
        return self.do_exchange_batches(command, expr.to_pyarrow_batches())
