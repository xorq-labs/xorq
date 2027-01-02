from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import xorq.catalog.credential_tool as credential_tool
from xorq.catalog.credential_tool import (
    TOOL_FLOOR,
    TOOL_REQUIREMENT,
    TOOL_RUN_ARGS,
    catalog_token,
    configured_command,
    resolve_command,
)
from xorq.catalog.exceptions import (
    CredentialCommandError,
    CredentialToolUnavailableError,
    CredentialUnavailableError,
)
from xorq.catalog.tests.conftest import StubCredentialTool


SERVICE_URL = "https://catalog.example/"
CATALOG_ID = "11111111-1111-4111-8111-111111111111"


def _token(stub: StubCredentialTool, scope: str = "read", fresh: bool = False) -> str:
    return catalog_token(
        tuple(shlex.split(stub.command)),
        service_url=SERVICE_URL,
        catalog_id=CATALOG_ID,
        scope=scope,
        fresh=fresh,
    )


def _error(exit_code: int, code: str, version: int = 1) -> dict:
    return {
        "exit": exit_code,
        "stdout": json.dumps({"version": version, "error": {"code": code}}),
        "stderr": f"tool says {code}",
    }


def test_default_command_runs_the_floor_through_xorqs_own_uv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()  # the autouse fixture stubs default_command out
    monkeypatch.delenv(credential_tool.CREDENTIAL_COMMAND_ENV, raising=False)
    monkeypatch.setattr(credential_tool.uv, "find_uv_bin", lambda: "/env/bin/uv")

    assert resolve_command() == (
        "/env/bin/uv",
        "tool",
        "run",
        "--from",
        f"xorq-catalog-auth>={TOOL_FLOOR}",
        "xorq-catalog-auth",
    )
    # git's helper line (the contract's form) is built from the same arguments
    assert shlex.join(("uv", *TOOL_RUN_ARGS, "git-credential")) == (
        f"uv tool run --from '{TOOL_REQUIREMENT}' xorq-catalog-auth git-credential"
    )


def test_a_missing_uv_reads_as_tool_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()
    monkeypatch.delenv(credential_tool.CREDENTIAL_COMMAND_ENV, raising=False)

    def missing() -> str:
        raise FileNotFoundError("uv")

    monkeypatch.setattr(credential_tool.uv, "find_uv_bin", missing)

    with pytest.raises(CredentialUnavailableError, match="uv was not found"):
        resolve_command()


def test_a_configured_command_beats_the_default(
    stub_credential_tool: StubCredentialTool,
) -> None:
    assert resolve_command() == tuple(shlex.split(stub_credential_tool.command))


def test_an_unparsable_configured_command_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(credential_tool.CREDENTIAL_COMMAND_ENV, "'unclosed")

    with pytest.raises(CredentialCommandError, match="could not be parsed"):
        configured_command()


@pytest.mark.parametrize(
    "value", (pytest.param("", id="empty"), pytest.param("  ", id="blank"))
)
def test_an_empty_configured_command_is_unset(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(credential_tool.CREDENTIAL_COMMAND_ENV, value)

    assert not credential_tool.command_configured()
    assert configured_command() is None
    # the default command applies (stubbed out by the autouse fixture)
    with pytest.raises(CredentialToolUnavailableError, match="uv was not found"):
        resolve_command()


def test_token_passes_the_contract_arguments_and_caches_until_expiry(
    stub_credential_tool: StubCredentialTool,
) -> None:
    stub_credential_tool.answer_token("first", "second")

    assert _token(stub_credential_tool) == "first"
    assert _token(stub_credential_tool) == "first"
    assert stub_credential_tool.calls() == [
        [
            "token",
            "--service-url",
            SERVICE_URL,
            "--catalog-id",
            CATALOG_ID,
            "--scope",
            "read",
        ]
    ]


def test_each_scope_is_cached_apart(stub_credential_tool: StubCredentialTool) -> None:
    stub_credential_tool.answer_token("read-token", "write-token")

    assert _token(stub_credential_tool, "read") == "read-token"
    assert _token(stub_credential_tool, "write") == "write-token"
    assert [call[-1] for call in stub_credential_tool.calls()] == ["read", "write"]


@pytest.mark.parametrize(
    "differs",
    (
        pytest.param("command", id="command"),
        pytest.param("service", id="service"),
        pytest.param("catalog", id="catalog"),
    ),
)
def test_each_cache_key_component_is_cached_apart(
    stub_credential_tool: StubCredentialTool, differs: str
) -> None:
    # sending one service's or catalog's token to another would be a leak
    stub_credential_tool.answer_token("first", "second")
    command = tuple(shlex.split(stub_credential_tool.command))
    base = {"service_url": SERVICE_URL, "catalog_id": CATALOG_ID}
    other = (
        base
        | {
            "service": {"service_url": "https://other.example/"},
            "catalog": {"catalog_id": "22222222-2222-4222-8222-222222222222"},
            "command": {},
        }[differs]
    )
    # the same stub, run with a python flag that changes nothing
    other_command = (
        (command[0], "-B", *command[1:]) if differs == "command" else command
    )

    assert catalog_token(command, scope="read", **base) == "first"
    assert catalog_token(other_command, scope="read", **other) == "second"
    assert len(stub_credential_tool.calls()) == 2


def test_a_token_at_its_expiry_is_asked_for_again(
    stub_credential_tool: StubCredentialTool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_credential_tool.answer_token("expiring", "renewed", expires_at=1000)
    monkeypatch.setattr(credential_tool, "time", SimpleNamespace(time=lambda: 1000))

    assert _token(stub_credential_tool) == "expiring"
    assert _token(stub_credential_tool) == "renewed"


def test_an_expired_token_is_asked_for_again(
    stub_credential_tool: StubCredentialTool,
) -> None:
    stub_credential_tool.answer_token("stale", "renewed", expires_at=int(time.time()))

    assert _token(stub_credential_tool) == "stale"
    assert _token(stub_credential_tool) == "renewed"
    assert len(stub_credential_tool.calls()) == 2


def test_fresh_bypasses_the_cache_and_replaces_it(
    stub_credential_tool: StubCredentialTool,
) -> None:
    stub_credential_tool.answer_token("refused", "fresh")

    assert _token(stub_credential_tool) == "refused"
    assert _token(stub_credential_tool, fresh=True) == "fresh"
    assert _token(stub_credential_tool) == "fresh"
    calls = stub_credential_tool.calls()
    assert len(calls) == 2
    assert calls[1][-1] == "--fresh"


@pytest.mark.parametrize(
    ("answer", "error", "message"),
    (
        # failures with no error object came from uv, whatever the exit
        pytest.param(
            {"exit": 1, "stderr": "network disabled"},
            CredentialToolUnavailableError,
            "network disabled",
            id="uv-exit-1",
        ),
        pytest.param(
            {"exit": 2, "stderr": "index unreachable"},
            CredentialToolUnavailableError,
            "unavailable",
            id="uv-exit-2",
        ),
        pytest.param(
            _error(3, "not_signed_in"),
            CredentialUnavailableError,
            "not signed in to https://catalog.example/: sign in with `uv tool run",
            id="not-signed-in",
        ),
        pytest.param(
            _error(3, "identity_registration_required"),
            CredentialUnavailableError,
            "must first be registered",
            id="registration",
        ),
        pytest.param(
            _error(3, "sign_in_changed"),
            CredentialUnavailableError,
            "changed while",
            id="sign-in-changed",
        ),
        pytest.param(
            _error(3, "a_future_code"),
            CredentialUnavailableError,
            "not signed in",
            id="future-exit-3-code",
        ),
        pytest.param(
            _error(2, "usage"),
            CredentialCommandError,
            f"too old.*{TOOL_REQUIREMENT}",
            id="too-old",
        ),
        pytest.param(
            _error(4, "forbidden"),
            CredentialCommandError,
            "refused a token",
            id="forbidden",
        ),
        pytest.param(
            _error(5, "unavailable"),
            CredentialCommandError,
            "retry later",
            id="unreachable",
        ),
        pytest.param(
            _error(6, "catalog_not_found"),
            CredentialCommandError,
            "was not found",
            id="catalog-not-found",
        ),
        pytest.param(
            _error(7, "timed_out"),
            CredentialCommandError,
            "sign-in lock",
            id="lock-timed-out",
        ),
        pytest.param(
            _error(1, "internal"),
            CredentialCommandError,
            "(?s)exit 1, internal.*tool says internal",
            id="internal",
        ),
        pytest.param(
            _error(9, "internal"), CredentialCommandError, "exit 9", id="undefined-exit"
        ),
        pytest.param(
            _error(3, "not_signed_in", version=2),
            CredentialCommandError,
            "unknown version",
            id="error-object-version-2",
        ),
        pytest.param(
            {"exit": 0, "stdout": "", "stderr": "oops"},
            CredentialCommandError,
            "(?s)malformed.*oops",
            id="empty-stdout",
        ),
        pytest.param(
            {
                "exit": 0,
                "stdout": json.dumps({"version": 2, "token": "t", "expires_at": 1}),
            },
            CredentialCommandError,
            "malformed",
            id="version-2",
        ),
        pytest.param(
            {
                "exit": 0,
                "stdout": json.dumps({"version": True, "token": "t", "expires_at": 1}),
            },
            CredentialCommandError,
            "malformed",
            id="version-true",
        ),
        pytest.param(
            {
                "exit": 0,
                "stdout": json.dumps({"version": 1, "token": "a b", "expires_at": 1}),
            },
            CredentialCommandError,
            "malformed",
            id="token-not-http",
        ),
        pytest.param(
            {
                "exit": 0,
                "stdout": json.dumps({"version": 1, "token": "t", "expires_at": "1"}),
            },
            CredentialCommandError,
            "malformed",
            id="expires-at-string",
        ),
        pytest.param(
            {
                "exit": 0,
                "stdout": json.dumps({"version": 1, "token": "", "expires_at": 1}),
            },
            CredentialCommandError,
            "malformed",
            id="token-empty",
        ),
        pytest.param(
            {
                "exit": 0,
                "stdout": json.dumps(
                    {"version": 1, "token": "t" * (16 * 1024 + 1), "expires_at": 1}
                ),
            },
            CredentialCommandError,
            "malformed",
            id="token-too-long",
        ),
        pytest.param(
            {
                "exit": 0,
                "stdout": json.dumps({"version": 1, "token": "t\x7f", "expires_at": 1}),
            },
            CredentialCommandError,
            "malformed",
            id="token-del-character",
        ),
        pytest.param(
            {
                "exit": 0,
                "stdout": json.dumps(
                    {"version": 1, "token": "t\u00e9", "expires_at": 1}
                ),
            },
            CredentialCommandError,
            "malformed",
            id="token-non-ascii",
        ),
        pytest.param(
            {"exit": 0, "stdout": "[" * 100_000 + "]" * 100_000},
            CredentialCommandError,
            "malformed",
            id="nested-past-the-recursion-limit",
        ),
        pytest.param(
            {
                "exit": 3,
                "stdout": json.dumps(
                    {"version": True, "error": {"code": "not_signed_in"}}
                ),
            },
            CredentialCommandError,
            "unknown version",
            id="error-object-version-true",
        ),
    ),
)
def test_outcomes_are_read_per_the_contract(
    stub_credential_tool: StubCredentialTool,
    answer: dict,
    error: type[Exception],
    message: str,
) -> None:
    stub_credential_tool.answer(answer)

    with pytest.raises(error, match=message) as raised:
        _token(stub_credential_tool)

    # a hard failure is never mistaken for the soft one reads may go past
    assert type(raised.value) is error


def test_a_token_at_the_length_limit_is_accepted(
    stub_credential_tool: StubCredentialTool,
) -> None:
    stub_credential_tool.answer_token("t" * (16 * 1024))

    assert _token(stub_credential_tool) == "t" * (16 * 1024)


def test_a_long_stderr_keeps_its_end(stub_credential_tool: StubCredentialTool) -> None:
    stub_credential_tool.answer(
        {"exit": 0, "stdout": "", "stderr": "HEAD" + "x" * 3996 + "TAIL"}
    )

    with pytest.raises(CredentialCommandError) as raised:
        _token(stub_credential_tool)

    assert str(raised.value).endswith("\n..." + "x" * 3996 + "TAIL")


def test_reprs_do_not_carry_the_token() -> None:
    cached = credential_tool._CachedToken("secret-token", 1)
    completed = credential_tool._Completed(0, b'{"token": "secret-token"}', b"")

    assert "secret-token" not in repr(cached)
    assert "secret-token" not in repr(completed)


def test_unknown_fields_are_ignored(stub_credential_tool: StubCredentialTool) -> None:
    stub_credential_tool.answer(
        {
            "stdout": json.dumps(
                {"version": 1, "token": "t", "expires_at": 4102444800, "new": 1}
            )
        }
    )

    assert _token(stub_credential_tool) == "t"


def test_a_command_that_cannot_start_is_a_hard_failure(
    tmp_path: Path,
) -> None:
    # misconfigured, not unavailable: a read must not go anonymous past it
    with pytest.raises(CredentialCommandError, match="could not be started") as raised:
        catalog_token(
            (str(tmp_path / "no-such-tool"),),
            service_url=SERVICE_URL,
            catalog_id=CATALOG_ID,
            scope="read",
        )
    assert not isinstance(raised.value, CredentialUnavailableError)


# without /proc every pid would read as gone and the test could not fail
@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_the_outer_bound_kills_the_command_and_its_children(
    stub_credential_tool: StubCredentialTool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(credential_tool, "OUTER_BOUND_SECONDS", 1)
    stub_credential_tool.answer(
        {"sleep": 60, "grandchild": True, "stderr": "waiting on the lock"}
    )
    pid_file = stub_credential_tool.directory / "grandchild.pid"
    try:
        with pytest.raises(
            CredentialCommandError, match="within 1 s; its stderr:\nwaiting on the lock"
        ) as raised:
            _token(stub_credential_tool)

        # a hang is a hard failure: a read must not go anonymous after it
        assert not isinstance(raised.value, CredentialUnavailableError)
        # the stderr match passes without the kill too (the drain timeout keeps
        # what was read), so the kill is pinned on the grandchild alone.
        # Known limit, accepted: the 1 s bound is under test, so it cannot wait
        # for the pid file; a stub that has not written it by then (a starved
        # worker) fails here with FileNotFoundError, not a kill assertion.
        grandchild = int(pid_file.read_text())
        deadline = time.monotonic() + 10
        while not _gone(grandchild) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert _gone(grandchild)
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize(
    ("stderr", "message"),
    (
        pytest.param(
            "waiting on the lock",
            "within 1 s; its stderr:\nwaiting on the lock",
            id="stderr-read",
        ),
        # nothing read: the drain's timeout carries None, not b""
        pytest.param("", "within 1 s$", id="no-stderr"),
    ),
)
def test_the_drain_timeout_keeps_the_stderr_already_read(
    stub_credential_tool: StubCredentialTool,
    monkeypatch: pytest.MonkeyPatch,
    stderr: str,
    message: str,
) -> None:
    monkeypatch.setattr(credential_tool, "OUTER_BOUND_SECONDS", 1)
    monkeypatch.setattr(credential_tool, "_DRAIN_SECONDS", 1)
    # the grandchild leaves the group: the kill spares it, and it holds the
    # pipes past the drain
    stub_credential_tool.answer(
        {"sleep": 60, "grandchild": "own-session", "stderr": stderr}
    )
    try:
        with pytest.raises(CredentialCommandError, match=message):
            _token(stub_credential_tool)
    finally:
        pid_file = stub_credential_tool.directory / "grandchild.pid"
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_killing_a_group_already_gone_is_quiet() -> None:
    process = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    process.wait()

    credential_tool._kill_group(process)


def test_the_command_gets_no_stdin(
    stub_credential_tool: StubCredentialTool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the tool must never wait on, or read, the terminal xorq runs in
    seen = []
    popen = subprocess.Popen

    def spy(*args: object, **kwargs: object) -> subprocess.Popen:
        seen.append(kwargs.get("stdin"))
        return popen(*args, **kwargs)

    monkeypatch.setattr(credential_tool.subprocess, "Popen", spy)
    stub_credential_tool.answer_token("t")

    assert _token(stub_credential_tool) == "t"
    assert seen == [subprocess.DEVNULL]


def _gone(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        # ProcessLookupError: the process exited between the open and the read
        return True
    return state == "Z"


def test_a_process_that_exits_mid_read_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def vanished(self: Path, *args: object, **kwargs: object) -> str:
        raise ProcessLookupError(3, "No such process")

    monkeypatch.setattr(Path, "read_text", vanished)

    assert _gone(os.getpid())


# the kill tests assert _gone: a helper that read every pid as gone would let
# them pass without the kill
@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_a_live_process_is_not_gone() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert not _gone(child.pid)
    finally:
        child.kill()
        child.wait()


# without /proc every pid would read as gone and the test could not fail
@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_an_interrupt_kills_the_command_and_its_children(
    stub_credential_tool: StubCredentialTool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_credential_tool.answer({"sleep": 60, "grandchild": True})
    pid_file = stub_credential_tool.directory / "grandchild.pid"

    def interrupted(self: subprocess.Popen, *args: object, **kwargs: object) -> None:
        deadline = time.monotonic() + 30
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)

    with pytest.raises(KeyboardInterrupt):
        _token(stub_credential_tool)

    grandchild = int(pid_file.read_text())
    deadline = time.monotonic() + 10
    while not _gone(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _gone(grandchild)


def test_a_late_ordinary_answer_does_not_replace_a_fresh_token(
    stub_credential_tool: StubCredentialTool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Call A (not fresh) runs the tool; while it runs, call B mints with
    # --fresh, as after a 401, and caches that. A's answer must not replace it.
    stub_credential_tool.answer_token("fresh", "late")
    run = credential_tool._run

    def run_with_a_fresh_mint_meanwhile(argv: tuple[str, ...]) -> object:
        monkeypatch.setattr(credential_tool, "_run", run)
        assert _token(stub_credential_tool, fresh=True) == "fresh"
        return run(argv)

    monkeypatch.setattr(credential_tool, "_run", run_with_a_fresh_mint_meanwhile)

    assert _token(stub_credential_tool) == "late"
    assert _token(stub_credential_tool) == "fresh"


def test_a_fresh_token_replaces_one_cached_while_it_was_minted(
    stub_credential_tool: StubCredentialTool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # after a 401 the fresh mint wins, whatever another call cached meanwhile
    stub_credential_tool.answer_token("old", "fresh")
    assert _token(stub_credential_tool) == "old"
    run = credential_tool._run
    key = (
        tuple(shlex.split(stub_credential_tool.command)),
        SERVICE_URL,
        CATALOG_ID,
        "read",
    )

    def run_with_another_token_cached_meanwhile(argv: tuple[str, ...]) -> object:
        credential_tool._token_cache[key] = credential_tool._CachedToken(
            "meanwhile", 4102444800
        )
        return run(argv)

    monkeypatch.setattr(
        credential_tool, "_run", run_with_another_token_cached_meanwhile
    )

    assert _token(stub_credential_tool, fresh=True) == "fresh"
    assert _token(stub_credential_tool) == "fresh"
