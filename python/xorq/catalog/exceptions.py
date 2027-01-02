from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from xorq.catalog.enums import RebaseFailure
from xorq.common.exceptions import XorqError


if TYPE_CHECKING:
    from xorq.catalog.drift import LeafReport
    from xorq.catalog.inspection import BuildRecord


class ContentIntegrityError(XorqError):
    """Raised when content does not match the expected checksum."""


class ContentStoreError(XorqError):
    """Raised when an external content store operation fails."""


class ContentStoreCapabilityError(ContentStoreError):
    """Raised when a content-store operation is unsupported."""


class CredentialCommandError(ContentStoreError):
    """Raised when the credential command gave no catalog token: a hard failure."""


class CredentialCommandTimeoutError(CredentialCommandError):
    """Raised when the credential command outlived xorq's outer bound; its
    process group has been killed."""


class CredentialUnavailableError(CredentialCommandError):
    """Raised when there is no token to be had: uv could not fetch the tool,
    or nobody is signed in. A read may go on anonymously. A configured command
    that cannot be started raises the parent class instead."""


class CredentialToolUnavailableError(CredentialUnavailableError):
    """Raised when the credential tool could not be run at all: uv was not
    found, or it failed with no error object from the tool."""


class CatalogServiceHTTPError(ContentStoreError):
    """Raised when the hosted catalog service returns an HTTP error status.

    Every field lives in ``args``, as with ``RebaseError``: ``BaseException``
    pickles as ``cls(*args)``, so a field kept only as an attribute would make
    the error unpicklable across a process pool.
    """

    def __init__(
        self,
        message: str,
        status: int,
        error_code: str | None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message, status, error_code, retry_after)

    def __str__(self) -> str:
        return self.args[0]

    @property
    def status(self) -> int:
        return self.args[1]

    @property
    def error_code(self) -> str | None:
        return self.args[2]

    @property
    def retry_after(self) -> int | None:
        """Seconds the service asked the client to wait, if it said."""
        return self.args[3]


class CatalogPushError(RuntimeError):
    """Raised when ``catalog.push()`` cannot publish to a remote."""


class CatalogConfigurationError(RuntimeError):
    """Raised when the catalog's underlying repo violates a supported configuration.

    Fires on a sync-side operation (``push`` / ``pull`` / ``fetch`` /
    ``sync``) when the catalog finds more than one git remote (the catalog
    supports at most one, per ADR-0011), or when a hosted catalog's remote
    fails its binding check.
    """


class WheelCollisionError(ValueError):
    """Raised when two entries carry same-named wheels that differ."""


class RollbackError(XorqError):
    """A write failed, and undoing it failed too: the message names what may be
    left in the local catalog. Raised from the write's own error."""


class PythonMinorWarning(UserWarning):
    """A rebase ran under another Python minor than its entry was built on, or
    one the entry does not record, because ``--ignore-venv-mismatch`` said to:
    its cloudpickled UDFs may not load."""


class RenameWarning(UserWarning):
    """A ``rebase --rename`` reads from a live column its source had recorded
    too: from the schemas alone, a mistyped NEW can't be told apart from a
    column dropped and replaced by the renamed one."""


class RebaseOptionsError(ValueError):
    """Rebase options that contradict each other, or one that would do nothing.

    The CLI reports it as a usage error, before resolving the entry.
    """


class RebaseError(XorqError):
    """A rebase refused; ``failure`` says how, and its exit code is the CLI's.

    One raised before the dump has written nothing. One raised after the sweep
    carries the sweep's ``record`` and ``reports``, so it reports the drift a
    conflict would; one raised once the new hash is derived carries it as
    ``new_hash``. One raised after a sync's pull leaves what the pull merged in
    place."""

    def __init__(
        self,
        message: str,
        failure: RebaseFailure,
        record: BuildRecord | None = None,
        reports: Iterable[LeafReport] = (),
        new_hash: str | None = None,
    ) -> None:
        # `FAILED` is any error that is not a refusal; a refusal names which.
        if failure not in (RebaseFailure.REFUSED, RebaseFailure.UNREACHABLE):
            raise ValueError(f"a rebase refuses or is unreachable, not {failure}")
        super().__init__(
            message, RebaseFailure(failure), record, tuple(reports), new_hash
        )

    def __str__(self) -> str:
        return self.args[0]

    @property
    def failure(self) -> RebaseFailure:
        return self.args[1]

    @property
    def record(self) -> BuildRecord | None:
        return self.args[2]

    @property
    def reports(self) -> tuple[LeafReport, ...]:
        return self.args[3]

    @property
    def new_hash(self) -> str | None:
        return self.args[4]

    @property
    def exit_code(self) -> int:
        return self.failure.exit_code

    def carrying(self, **fields: object) -> RebaseError:
        """This refusal, with ``fields`` (``record``, ``reports``, ``new_hash``)
        replaced by what it came after."""
        kept = {
            "record": self.record,
            "reports": self.reports,
            "new_hash": self.new_hash,
        }
        return type(self)(str(self), self.failure, **(kept | fields))
