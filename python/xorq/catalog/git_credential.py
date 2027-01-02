"""Git's credential helper for hosted catalogs, and the git processes xorq starts.

Git authenticates to a hosted catalog service through xorq-catalog-auth's
``git-credential`` command, run by the ``uv`` on git's ``PATH``
(docs/contract-v1.md in xorq-labs/xorq-catalog-auth, "How the tool is run" and
"git-credential"). This module writes that helper into a catalog's git config,
asks the tool at registration time whether anyone is signed in, and gives
every git process xorq starts a ``PATH`` that holds xorq's own uv.
"""

from __future__ import annotations

import json
import os
import shlex
import warnings
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from attr import frozen
from git import Repo
from git.exc import GitCommandError
from uv import find_uv_bin

from xorq.catalog import credential_tool
from xorq.catalog.credential_tool import TOOL_FLOOR, TOOL_RUN_ARGS
from xorq.catalog.exceptions import (
    CredentialCommandError,
    CredentialCommandTimeoutError,
)


CATALOG_TOKEN_ENV = "XORQ_CATALOG_TOKEN"


class CatalogSignInWarning(UserWarning):
    """Git may be unable to authenticate to a hosted catalog's service."""


def helper_command() -> str:
    """The value of git's ``credential.<service>.helper`` for the tool."""
    return "!uv " + shlex.join((*TOOL_RUN_ARGS, "git-credential"))


def _uv_bin() -> str:
    return find_uv_bin()


def git_environment() -> dict[str, str]:
    """Environment overrides for a git process xorq starts.

    Puts the directory of xorq's own uv first on ``PATH``, so the helper's
    ``uv`` resolves however xorq itself was started (no activated venv, an IDE,
    a notebook kernel).
    """
    try:
        uv_bin = _uv_bin()
    except FileNotFoundError:  # uv raises its UvNotFound, a subclass
        # Nothing to add; git's own PATH stays, and a helper run says why.
        return {}
    path = os.environ.get("PATH", os.defpath)  # xorq-style: disable=os-environ
    return {"PATH": os.pathsep.join((str(Path(uv_bin).parent), path))}


def helper_registration_skipped() -> bool:
    """True while ``XORQ_CATALOG_TOKEN`` is set: xorq then registers no helper.

    The token is then the credential, and an empty ``helper`` entry would
    clear the user's own helpers, which may be what gives it to git.
    """
    return CATALOG_TOKEN_ENV in os.environ  # xorq-style: disable=os-environ


def register_helper(repo: Repo, service_url: str) -> bool:
    """Write the tool as git's credential helper for *service_url* into *repo*.

    Writes, in the repository's own config, an empty ``helper`` (clearing
    inherited helpers for the service), the tool's helper line, and
    ``useHttpPath``. Re-registering replaces the earlier entries. Returns
    False, writing nothing, while ``XORQ_CATALOG_TOKEN`` is set.
    """
    if helper_registration_skipped():
        return False
    entries = _helper_entries(service_url)
    for key in dict(entries):
        try:
            repo.git.config("--local", "--unset-all", key)
        except GitCommandError as exc:
            # 5: the key was not set, which is the usual case.
            if exc.status != 5:
                raise
    for key, value in entries:
        repo.git.config("--local", "--add", key, value)
    return True


def _is_http(url: str) -> bool:
    """Git asks a credential helper only for HTTP(S) remotes."""
    return urlsplit(url).scheme in ("http", "https")


def _without_userinfo(url: str) -> str:
    """*url* with any ``user:password@`` removed.

    The tool matches a URL on scheme, host, port and path only
    (docs/contract-v1.md, "Matching a URL to a service"), so this changes no
    answer; it keeps a password out of the tool's argv and xorq's warnings.
    """
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    host = parts.netloc.rpartition("@")[2]
    return urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))


def _helper_entries(service_url: str) -> tuple[tuple[str, str], ...]:
    section = f"credential.{service_url}"
    return (
        (f"{section}.helper", ""),
        (f"{section}.helper", helper_command()),
        (f"{section}.useHttpPath", "true"),
    )


def _login_hint(service_url: str) -> str:
    login = shlex.join(("uv", *TOOL_RUN_ARGS, "login", "--service-url", service_url))
    return f"sign in with `{login}`"


def _error_code(stdout: str) -> str | None:
    """The code of the tool's error object on *stdout*, if that is what it is."""
    try:
        payload = json.loads(stdout)
    except (ValueError, RecursionError):
        # RecursionError: nesting deeper than the interpreter's limit
        return None
    if not isinstance(payload, dict) or payload.get("version") != 1:
        return None
    error = payload.get("error")
    if not isinstance(error, dict) or not isinstance(error.get("code"), str):
        return None
    return error["code"]


def _stderr_tail(stderr: str) -> str:
    lines = stderr.strip().splitlines()
    return f" ({lines[-1]})" if lines else ""


@frozen
class SignInCheck:
    """The tool's answer to ``status --json --url <git_url>``.

    ``failure`` names why the tool could not answer; ``service_url`` and
    ``signed_in`` are its answer otherwise.
    """

    git_url: str
    service_url: str | None = None
    signed_in: bool = False
    failure: str | None = None

    def warning(self, service_url: str) -> str | None:
        """What to warn about *service_url*'s helper, or None if git can use it."""
        if self.failure is not None:
            return (
                f"could not check the sign-in for {self.git_url}: {self.failure}; "
                "the git credential helper is registered anyway"
            )
        if self.signed_in:
            return None
        return (
            f"nobody is signed in to {service_url}, so git cannot authenticate "
            f"to {self.git_url}; {_login_hint(service_url)}"
        )


def check_sign_in(git_url: str) -> SignInCheck:
    """Ask the tool whether anyone is signed in for *git_url*.

    Runs the tool as a token read does (credential_tool's runner: no stdin,
    its own process group, killed whole at the outer bound). Never raises for
    the tool's failures, uv's, or the outer bound: each becomes the check's
    ``failure``. Some *git_url* values raise before the tool runs:
    ``ValueError`` for one ``urlsplit`` refuses (``https://[bad/x.git``), or
    with a NUL; ``UnicodeEncodeError`` for a surrogate outside U+DC80..U+DCFF
    (the range ``os.fsencode`` maps back to bytes). Userinfo in *git_url* is neither sent to the tool nor named in
    the check.
    """
    git_url = _without_userinfo(git_url)
    try:
        args = (_uv_bin(), *TOOL_RUN_ARGS, "status", "--json", "--url", git_url)
        completed = credential_tool.run_tool(args)
    except CredentialCommandTimeoutError:
        return SignInCheck(
            git_url,
            failure=(
                "xorq-catalog-auth did not answer within "
                f"{credential_tool.OUTER_BOUND_SECONDS} s"
            ),
        )
    except OSError as exc:
        # uv was not found
        return SignInCheck(git_url, failure=f"xorq-catalog-auth is unavailable ({exc})")
    except CredentialCommandError as exc:
        # uv could not be started
        return SignInCheck(git_url, failure=f"xorq-catalog-auth is unavailable ({exc})")
    # uv's or the tool's bytes need not be UTF-8
    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    if completed.returncode != 0:
        match _error_code(stdout):
            case None:
                # No error object: uv failed, not the tool.
                failure = "xorq-catalog-auth is unavailable" + _stderr_tail(stderr)
            case "usage":
                failure = (
                    "xorq-catalog-auth is too old; this xorq needs "
                    f"xorq-catalog-auth>={TOOL_FLOOR}"
                )
            case code:
                failure = (
                    f"xorq-catalog-auth status failed with exit "
                    f"{completed.returncode} ({code})" + _stderr_tail(stderr)
                )
        return SignInCheck(git_url, failure=failure)
    try:
        payload = json.loads(stdout)
    except (ValueError, RecursionError):
        payload = None
    if (
        not isinstance(payload, dict)
        or payload.get("version") != 1
        or not isinstance(payload.get("signed_in"), bool)
        or not isinstance(payload.get("service_url"), str | None)
    ):
        return SignInCheck(
            git_url,
            failure="xorq-catalog-auth status printed malformed output"
            + _stderr_tail(stderr),
        )
    return SignInCheck(
        git_url, service_url=payload["service_url"], signed_in=payload["signed_in"]
    )


def clone_environment(url: str) -> tuple[dict[str, str], SignInCheck | None]:
    """Environment overrides for the ``git clone`` of *url*, and the check made.

    content_store.yaml, which names a hosted catalog's service, can only be
    read once the clone is done, so before an HTTP(S) clone xorq asks the tool
    which signed-in service *url* lies under. If one does, the clone, and only
    the clone, gets the helper for that service through git's environment; the
    helper written into the repository comes from content_store.yaml after.
    No check is made, and no helper given, while ``XORQ_CATALOG_TOKEN`` is set.
    """
    environment = git_environment()
    if helper_registration_skipped() or not _is_http(url):
        return environment, None
    check = check_sign_in(url)
    if check.service_url is None:
        return environment, check
    # GIT_CONFIG_COUNT entries act like `git -c`; add after any already set.
    environ = os.environ  # xorq-style: disable=os-environ
    count = _config_count(environ.get("GIT_CONFIG_COUNT", ""))
    entries = _helper_entries(check.service_url)
    for index, (key, value) in enumerate(entries, start=count):
        environment[f"GIT_CONFIG_KEY_{index}"] = key
        environment[f"GIT_CONFIG_VALUE_{index}"] = value
    environment["GIT_CONFIG_COUNT"] = str(count + len(entries))
    return environment, check


def _config_count(raw: str) -> int:
    """*raw* as ``int()`` reads it, or 0 where ``int()`` refuses it or it is negative.

    This is not git's reading. Git reads an empty value as 0 and accepts a
    sign and leading blanks as ``int()`` does, but refuses a trailing blank,
    an underscore or a non-ASCII digit, which ``int()`` accepts ("bogus count
    in GIT_CONFIG_COUNT"). It reads ``-N`` as 2**64 - N (git 2.55.0, 64-bit)
    and refuses the result above 2**31 - 1 ("too many entries in
    GIT_CONFIG_COUNT"), which covers -1. A negative value that wraps to a
    count git accepts, such as -18446744073709551615 (read as 1), is read
    here as 0, so the entries added then replace git's first ones. Where git
    refuses the count it refuses to run at all, so the entries added after it
    are never read either way.
    """
    try:
        count = int(raw)
    except ValueError:
        return 0
    return max(count, 0)


def register_and_check(
    repo: Repo, git_url: str, service_url: str, check: SignInCheck | None = None
) -> None:
    """Register the helper for *service_url*, then warn if git cannot use it.

    The helper is registered whatever the sign-in state; the check only warns.
    *check* is an answer already obtained for *git_url* (at clone time), else
    the tool is asked now. Neither happens while ``XORQ_CATALOG_TOKEN`` is set,
    nor for a remote that is not HTTP(S).
    """
    if not _is_http(git_url) or not register_helper(repo, service_url):
        return
    if check is None:
        check = check_sign_in(git_url)
    if (warning := check.warning(service_url)) is not None:
        warnings.warn(warning, CatalogSignInWarning, stacklevel=3)
