from __future__ import annotations

import json
import shlex
import subprocess
import time
from pathlib import Path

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
from xorq.catalog.exceptions import CredentialCommandError, CredentialUnavailableError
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


@pytest.mark.parametrize(
    ("value", "message"),
    (
        pytest.param("", "set but empty", id="empty"),
        pytest.param("'unclosed", "could not be parsed", id="unparsable"),
    ),
)
def test_an_unusable_configured_command_is_refused(
    monkeypatch: pytest.MonkeyPatch, value: str, message: str
) -> None:
    monkeypatch.setenv(credential_tool.CREDENTIAL_COMMAND_ENV, value)

    with pytest.raises(CredentialCommandError, match=message):
        configured_command()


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
            CredentialUnavailableError,
            "network disabled",
            id="uv-exit-1",
        ),
        pytest.param(
            {"exit": 2, "stderr": "index unreachable"},
            CredentialUnavailableError,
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
    assert (type(raised.value) is CredentialUnavailableError) == (
        error is CredentialUnavailableError
    )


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


def test_the_outer_bound_kills_the_command_and_its_children(
    stub_credential_tool: StubCredentialTool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(credential_tool, "OUTER_BOUND_SECONDS", 1)
    stub_credential_tool.answer(
        {"sleep": 60, "grandchild": True, "stderr": "waiting on the lock"}
    )
    with pytest.raises(
        CredentialCommandError, match="within 1 s; its stderr:\nwaiting on the lock"
    ) as raised:
        _token(stub_credential_tool)

    # a hang is a hard failure: a read must not go anonymous after it
    assert not isinstance(raised.value, CredentialUnavailableError)
    # the grandchild holds the pipes too: the stderr is read back only once
    # the whole group is killed, so the match above fails without that kill


def _gone(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return True
    return state == "Z"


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
