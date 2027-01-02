"""Catalog tokens from the xorq-catalog-auth credential tool.

xorq never mints a catalog token itself: it runs the tool, by default through
its own uv, and reads the tool's answer as docs/contract-v1.md in
xorq-labs/xorq-catalog-auth specifies. The floor and the ``uv tool run``
arguments live here, so that every caller (this module, the git helper line)
names one version.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import threading
import time

import uv
from attr import field, frozen

from xorq.catalog.exceptions import (
    CredentialCommandError,
    CredentialCommandTimeoutError,
    CredentialToolUnavailableError,
    CredentialUnavailableError,
)


TOOL_NAME = "xorq-catalog-auth"
# The oldest tool release that speaks contract version 1. A placeholder until
# xorq-catalog-auth's first release. Every `uv tool run` of xorq-catalog-auth
# carries this requirement: a blob token read with no credential command
# configured (default_command), the sign-in check before an HTTP(S) clone and
# at a hosted remote's set_remote (both skipped while XORQ_CATALOG_TOKEN is
# set), the helper git gets through its environment for that clone, and
# every git helper xorq stores. The blob token read is on main already, so
# main carries the requirement too: no xorq release may carry it before that
# package is released (and its name held) on the index.
TOOL_FLOOR = "0.1.0"
TOOL_REQUIREMENT = f"{TOOL_NAME}>={TOOL_FLOOR}"
# The argv after the uv binary; git's helper line runs the same arguments.
TOOL_RUN_ARGS: tuple[str, ...] = ("tool", "run", "--from", TOOL_REQUIREMENT, TOOL_NAME)
CREDENTIAL_COMMAND_ENV = "XORQ_CATALOG_CREDENTIAL_COMMAND"
# Above the tool's own 260 s bound, with room for uv's first fetch.
OUTER_BOUND_SECONDS = 360

_CONTRACT_VERSION = 1
_STDERR_MAX_CHARS = 4000
# How long to collect stderr after the kill; a descendant that left the group
# could otherwise hold the pipes open indefinitely.
_DRAIN_SECONDS = 5
_MAX_TOKEN_CHARS = 16 * 1024

_cache_lock = threading.Lock()
_token_cache: dict[tuple[tuple[str, ...], str, str, str], _CachedToken] = {}


@frozen
class _CachedToken:
    token: str = field(repr=False)
    expires_at: int


@frozen
class _Completed:
    returncode: int
    # a successful answer's stdout carries the token
    stdout: bytes = field(repr=False)
    stderr: bytes


def default_command() -> tuple[str, ...]:
    """xorq's own uv running the tool at or above the floor."""
    return (uv.find_uv_bin(), *TOOL_RUN_ARGS)


def command_configured() -> bool:
    """Whether XORQ_CATALOG_CREDENTIAL_COMMAND is set to something.

    Empty or only whitespace counts as unset, as CI templating that exports
    an empty value would otherwise outrank a valid XORQ_CATALOG_TOKEN.
    """
    raw = os.environ.get(CREDENTIAL_COMMAND_ENV, "")  # xorq-style: disable=os-environ
    return bool(raw.strip())


def configured_command() -> tuple[str, ...] | None:
    """The command in XORQ_CATALOG_CREDENTIAL_COMMAND, or None when it is unset."""
    if not command_configured():
        return None
    raw = os.environ[CREDENTIAL_COMMAND_ENV]  # xorq-style: disable=os-environ
    try:
        return tuple(shlex.split(raw))
    except ValueError as exc:
        raise CredentialCommandError(
            f"{CREDENTIAL_COMMAND_ENV} could not be parsed: {exc}"
        ) from None


def resolve_command() -> tuple[str, ...]:
    """The configured command, or the default one."""
    configured = configured_command()
    if configured is not None:
        return configured
    try:
        return default_command()
    except FileNotFoundError as exc:
        raise CredentialToolUnavailableError(
            f"the credential tool is unavailable: xorq's uv was not found ({exc})"
        ) from None


def clear_token_cache() -> None:
    with _cache_lock:
        _token_cache.clear()


def catalog_token(
    command: tuple[str, ...],
    *,
    service_url: str,
    catalog_id: str,
    scope: str,
    fresh: bool = False,
) -> str:
    """A catalog token for `catalog_id` at `service_url`, from `command`.

    Tokens are cached in memory until the tool's ``expires_at``, which the
    tool has already reduced by its margin. `fresh` bypasses the cache and
    asks the tool to mint anew (``--fresh``), as after a 401.
    """
    key = (command, service_url, catalog_id, scope)
    with _cache_lock:
        seen = _token_cache.get(key)
    if not fresh and seen is not None and time.time() < seen.expires_at:
        return seen.token
    argv = (
        *command,
        "token",
        "--service-url",
        service_url,
        "--catalog-id",
        catalog_id,
        "--scope",
        scope,
        *(("--fresh",) if fresh else ()),
    )
    completed = run_tool(argv)
    minted = _read_token(completed, service_url=service_url, catalog_id=catalog_id)
    with _cache_lock:
        # A --fresh mint that finished while this call ran replaced the token
        # this call may have been asked to renew: never put the older back.
        if fresh or _token_cache.get(key) is seen:
            _token_cache[key] = minted
    return minted.token


def run_tool(argv: tuple[str, ...]) -> _Completed:
    """Run *argv* with no stdin, in its own process group, under the outer bound.

    Raises CredentialCommandError when it cannot be started, and
    CredentialCommandTimeoutError, its group killed, when it outlives the bound.
    """
    try:
        process = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            # Its own process group, so the outer bound kills uv and the tool
            # it started together; killing uv alone would leave the tool
            # holding the pipes open. The cost: a signal that terminates xorq
            # (SIGTERM from timeout, a CI cancel, a supervisor) never reaches
            # the command, which runs on until the tool's own bound. A library
            # installs no signal handler to close that; only Ctrl-C and other
            # exceptions raised in this frame kill the group (below).
            start_new_session=True,
        )
    except OSError as exc:
        # uv's own failures exit with no error object; a command that cannot
        # start at all is misconfigured, so a read must not hide it.
        raise CredentialCommandError(
            f"the credential command {argv[0]!r} could not be started: {exc}"
        ) from None
    try:
        stdout, stderr = process.communicate(timeout=OUTER_BOUND_SECONDS)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        try:
            _stdout, stderr = process.communicate(timeout=_DRAIN_SECONDS)
        except subprocess.TimeoutExpired as drain:
            # a descendant that left the group still holds the pipes: keep
            # what was read before it (the partial output accumulates)
            stderr = drain.stderr or b""
        raise CredentialCommandTimeoutError(
            f"the credential command did not finish within {OUTER_BOUND_SECONDS} s"
            + _stderr_suffix(stderr)
        ) from None
    except BaseException:
        # Ctrl-C included: its own session means the terminal's SIGINT never
        # reached the command, which would otherwise keep the sign-in lock.
        _kill_group(process)
        raise
    return _Completed(process.returncode, stdout, stderr)


def _kill_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _stderr_suffix(stderr: bytes) -> str:
    text = stderr.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    if len(text) > _STDERR_MAX_CHARS:
        text = "..." + text[-_STDERR_MAX_CHARS:]
    return f"; its stderr:\n{text}"


def _parse(stdout: bytes) -> object:
    try:
        return json.loads(stdout)
    except (UnicodeDecodeError, ValueError, RecursionError):
        # RecursionError: nesting deeper than the interpreter's limit
        return None


def _is_contract_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_http_token(value: object) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= _MAX_TOKEN_CHARS
        and all(0x21 <= ord(character) <= 0x7E for character in value)
    )


def _login_hint(service_url: str) -> str:
    login = shlex.join(("uv", *TOOL_RUN_ARGS, "login", "--service-url", service_url))
    return f"sign in with `{login}`"


def _read_token(
    completed: _Completed, *, service_url: str, catalog_id: str
) -> _CachedToken:
    payload = _parse(completed.stdout)
    stderr = _stderr_suffix(completed.stderr)
    if completed.returncode == 0:
        if (
            isinstance(payload, dict)
            and payload.get("version") == _CONTRACT_VERSION
            and _is_contract_int(payload.get("version"))
            and _is_http_token(payload.get("token"))
            and _is_contract_int(payload.get("expires_at"))
        ):
            return _CachedToken(payload["token"], payload["expires_at"])
        raise CredentialCommandError(
            "the credential command exited 0 with malformed output" + stderr
        )
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        # Only the tool prints the error object; a failure without one came
        # from uv (or whatever the configured command runs), not the tool.
        raise CredentialToolUnavailableError(
            f"the credential tool is unavailable (exit {completed.returncode})" + stderr
        )
    if not (
        payload.get("version") == _CONTRACT_VERSION
        and _is_contract_int(payload.get("version"))
    ):
        raise CredentialCommandError(
            "the credential command printed an error object of an unknown "
            f"version (exit {completed.returncode})" + stderr
        )
    code = error.get("code")
    match completed.returncode:
        case 2:
            raise CredentialCommandError(
                "the credential tool is too old for this xorq, which needs "
                f"{TOOL_REQUIREMENT}" + stderr
            )
        case 3 if code == "identity_registration_required":
            raise CredentialUnavailableError(
                f"signed in, but the account must first be registered with {service_url}"
            )
        case 3 if code == "sign_in_changed":
            raise CredentialUnavailableError(
                "the sign-in changed while the credential tool ran; retry"
            )
        case 3:
            raise CredentialUnavailableError(
                f"not signed in to {service_url}: {_login_hint(service_url)}"
            )
        case 4:
            raise CredentialCommandError(
                f"the service refused a token for catalog {catalog_id} (forbidden)"
            )
        case 5:
            raise CredentialCommandError(
                "the catalog service or the identity provider could not be "
                "reached or is unavailable; retry later" + stderr
            )
        case 6:
            raise CredentialCommandError(
                f"catalog {catalog_id} was not found at {service_url}: it does "
                "not exist, was deleted, is not ready yet, or the ID is wrong"
            )
        case 7:
            raise CredentialCommandError(
                "another xorq-catalog-auth process held the sign-in lock too "
                "long; retry"
            )
        case _:
            raise CredentialCommandError(
                f"the credential command failed (exit {completed.returncode}"
                + (f", {code}" if isinstance(code, str) else "")
                + ")"
                + stderr
            )
