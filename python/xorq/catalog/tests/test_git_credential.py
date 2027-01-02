from __future__ import annotations

import base64
import json
import os
import shutil
import signal
import subprocess
import threading
import time
import warnings
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from git import Repo
from git.exc import GitCommandError
from uv import find_uv_bin

import xorq.catalog.credential_tool as credential_tool
import xorq.catalog.git_credential as git_credential
from xorq.catalog.catalog import Catalog
from xorq.catalog.content_store import PresignedContentStoreConfig
from xorq.catalog.credential_tool import TOOL_FLOOR
from xorq.catalog.git_credential import (
    CatalogSignInWarning,
    git_environment,
    helper_command,
)
from xorq.catalog.tests.conftest import (
    CatalogAuthStub,
    StubCredentialTool,
    process_gone,
)


CATALOG_ID = "11111111-1111-4111-8111-111111111111"
SERVICE_URL = "https://catalog.example/"
REMOTE_URL = f"{SERVICE_URL}alice/demo.git"
HELPER_KEY = f"credential.{SERVICE_URL}.helper"
TOOL_PREFIX = [
    "tool",
    "run",
    "--from",
    f"xorq-catalog-auth>={TOOL_FLOOR}",
    "xorq-catalog-auth",
]


@pytest.fixture
def isolated_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A global git config of the test's own, holding a decoy credential helper.

    The decoy answers every `get` with a password of its own, so a test sees
    whether the registered helper cleared it.
    """
    decoy = tmp_path / "decoy-helper"
    decoy.write_text("#!/bin/sh\necho username=decoy\necho password=decoy\n")
    decoy.chmod(0o755)
    global_config = tmp_path / "gitconfig"
    global_config.write_text(
        "[user]\n\tname = test\n\temail = test@example.invalid\n"
        f"[credential]\n\thelper = !{decoy}\n"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    return global_config


def _hosted_config(service_url: str = SERVICE_URL) -> PresignedContentStoreConfig:
    return PresignedContentStoreConfig(catalog_id=CATALOG_ID, service_url=service_url)


def _hosted_catalog(path: Path, service_url: str = SERVICE_URL) -> Catalog:
    return Catalog.from_repo_path(
        path, init=True, content_store_config=_hosted_config(service_url)
    )


def _local_config(repo: Repo, key: str) -> list[str]:
    result = subprocess.run(
        ["git", "config", "--local", "--get-all", key],
        cwd=repo.working_dir,
        capture_output=True,
        text=True,
    )
    return result.stdout.splitlines() if result.returncode == 0 else []


def _credential_fill(repo: Repo, url: str) -> dict[str, str]:
    """Run real `git credential fill` in *repo*, as xorq's git would."""
    result = subprocess.run(
        ["git", "credential", "fill"],
        cwd=repo.working_dir,
        input=f"url={url}\n\n",
        capture_output=True,
        text=True,
        env=os.environ | git_environment(),  # xorq-style: disable=os-environ
    )
    assert result.returncode == 0, result.stderr
    return dict(line.split("=", 1) for line in result.stdout.splitlines())


def _status_answer(
    monkeypatch: pytest.MonkeyPatch, service_url: str | None, signed_in: bool
) -> None:
    monkeypatch.setenv(
        "XORQ_TEST_STATUS_STDOUT",
        json.dumps(
            {
                "version": 1,
                "url": REMOTE_URL,
                "service_url": service_url,
                "signed_in": signed_in,
            }
        ),
    )


def _signed_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _status_answer(monkeypatch, None, False)


def test_helper_line_is_the_contract_line():
    assert helper_command() == (
        f"!uv tool run --from 'xorq-catalog-auth>={TOOL_FLOOR}' "
        "xorq-catalog-auth git-credential"
    )


def test_set_remote_registers_the_helper_for_the_committed_service(
    tmp_path: Path, isolated_git: Path, catalog_auth_stub: CatalogAuthStub
):
    catalog = _hosted_catalog(tmp_path / "hosted")

    with warnings.catch_warnings():
        warnings.simplefilter("error", CatalogSignInWarning)
        catalog.set_remote("origin", REMOTE_URL)

    assert _local_config(catalog.repo, HELPER_KEY) == ["", helper_command()]
    assert _local_config(catalog.repo, f"credential.{SERVICE_URL}.useHttpPath") == [
        "true"
    ]
    (status,) = catalog_auth_stub.calls()
    assert status["argv"] == [*TOOL_PREFIX, "status", "--json", "--url", REMOTE_URL]
    config_text = (catalog.repo_path / ".git" / "config").read_text()
    assert str(catalog_auth_stub.uv_bin) not in config_text


def test_registered_helper_answers_git_and_clears_inherited_helpers(
    tmp_path: Path, isolated_git: Path, catalog_auth_stub: CatalogAuthStub
):
    catalog = _hosted_catalog(tmp_path / "hosted")
    catalog.set_remote("origin", REMOTE_URL)

    answer = _credential_fill(catalog.repo, REMOTE_URL)

    assert answer["password"] == "stub-token"
    get = catalog_auth_stub.calls()[-1]
    assert get["argv"] == [*TOOL_PREFIX, "git-credential", "get"]
    assert "path=alice/demo.git" in get["stdin"].splitlines()
    # outside the service the user's own helper still answers
    other = _credential_fill(catalog.repo, "https://elsewhere.example/a/b.git")
    assert other["password"] == "decoy"


def test_service_with_a_path_prefix_matches_its_catalogs(
    tmp_path: Path, isolated_git: Path, catalog_auth_stub: CatalogAuthStub
):
    service_url = "https://host.example/catalogs"
    remote_url = f"{service_url}/alice/demo.git"
    catalog = _hosted_catalog(tmp_path / "hosted", service_url)
    catalog.set_remote("origin", remote_url)

    assert _credential_fill(catalog.repo, remote_url)["password"] == "stub-token"
    outside = _credential_fill(catalog.repo, "https://host.example/other/a/b.git")
    assert outside["password"] == "decoy"


def test_set_remote_again_does_not_duplicate_the_helper(
    tmp_path: Path, isolated_git: Path
):
    catalog = _hosted_catalog(tmp_path / "hosted")
    catalog.set_remote("origin", REMOTE_URL)
    catalog.set_remote("origin", REMOTE_URL, force=True)

    assert _local_config(catalog.repo, HELPER_KEY) == ["", helper_command()]


def test_helper_is_registered_when_nobody_is_signed_in_and_warns(
    tmp_path: Path, isolated_git: Path, monkeypatch: pytest.MonkeyPatch
):
    _signed_out(monkeypatch)
    catalog = _hosted_catalog(tmp_path / "hosted")

    with pytest.warns(CatalogSignInWarning, match="nobody is signed in to") as record:
        catalog.set_remote("origin", REMOTE_URL)

    assert _local_config(catalog.repo, HELPER_KEY) == ["", helper_command()]
    assert (
        f"`uv tool run --from 'xorq-catalog-auth>={TOOL_FLOOR}' xorq-catalog-auth "
        f"login --service-url {SERVICE_URL}`"
    ) in str(record[0].message)


@pytest.mark.parametrize(
    ("stdout", "exit_code", "match"),
    [
        pytest.param(
            json.dumps({"version": 1, "error": {"code": "usage"}}),
            2,
            f"too old; this xorq needs xorq-catalog-auth>={TOOL_FLOOR}",
            id="usage-means-too-old",
        ),
        pytest.param("", 2, "xorq-catalog-auth is unavailable", id="uv-exit-2"),
        pytest.param("", 1, "xorq-catalog-auth is unavailable", id="uv-exit-1"),
        pytest.param(
            json.dumps({"version": 1, "error": {"code": "internal"}}),
            1,
            r"failed with exit 1 \(internal\)",
            id="internal",
        ),
        pytest.param("not json", 0, "malformed output", id="malformed"),
        pytest.param(
            json.dumps({"version": 2, "signed_in": True}),
            0,
            "malformed output",
            id="unknown-version",
        ),
        pytest.param("[" * 100_000, 0, "malformed output", id="nested-too-deep"),
        # uv's or the tool's stdout need not be UTF-8
        pytest.param(
            os.fsdecode(b"\xff not json"), 0, "malformed output", id="stdout-not-utf8"
        ),
        pytest.param(
            os.fsdecode(b"\xff failed"),
            1,
            "xorq-catalog-auth is unavailable",
            id="stdout-not-utf8-on-failure",
        ),
        pytest.param(
            "[" * 100_000,
            1,
            "xorq-catalog-auth is unavailable",
            id="nested-too-deep-on-failure",
        ),
        pytest.param(
            json.dumps({"version": 1, "error": {"code": 5}}),
            1,
            "xorq-catalog-auth is unavailable",
            id="error-code-not-a-string",
        ),
        pytest.param(
            json.dumps({"version": 1, "service_url": None, "signed_in": "yes"}),
            0,
            "malformed output",
            id="signed-in-not-a-bool",
        ),
        pytest.param(
            json.dumps({"version": 1, "service_url": 5, "signed_in": True}),
            0,
            "malformed output",
            id="service-url-not-a-string",
        ),
    ],
)
def test_a_failed_check_warns_and_still_registers(
    tmp_path: Path,
    isolated_git: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdout: str,
    exit_code: int,
    match: str,
):
    monkeypatch.setenv("XORQ_TEST_STATUS_STDOUT", stdout)
    monkeypatch.setenv("XORQ_TEST_STATUS_EXIT", str(exit_code))
    catalog = _hosted_catalog(tmp_path / "hosted")

    with pytest.warns(CatalogSignInWarning, match=match) as record:
        catalog.set_remote("origin", REMOTE_URL)

    assert str(record[0].message).startswith(
        f"could not check the sign-in for {REMOTE_URL}"
    )
    assert _local_config(catalog.repo, HELPER_KEY) == ["", helper_command()]


def test_the_outer_bound_on_status_only_warns(
    tmp_path: Path, isolated_git: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(credential_tool, "OUTER_BOUND_SECONDS", 0.5)
    monkeypatch.setenv("XORQ_TEST_STATUS_SLEEP", "30")
    catalog = _hosted_catalog(tmp_path / "hosted")

    with pytest.warns(CatalogSignInWarning, match="did not answer within 0.5 s"):
        catalog.set_remote("origin", REMOTE_URL)

    assert _local_config(catalog.repo, HELPER_KEY) == ["", helper_command()]


# without /proc every pid would read as gone and the test could not fail
@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_the_outer_bound_on_status_kills_the_tool_under_uv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # killing uv alone would leave the tool it started running, holding the pipes
    monkeypatch.setattr(credential_tool, "OUTER_BOUND_SECONDS", 1)
    monkeypatch.setattr(credential_tool, "_DRAIN_SECONDS", 1)
    pid_file = tmp_path / "grandchild.pid"
    monkeypatch.setenv("XORQ_TEST_STATUS_GRANDCHILD_PID", str(pid_file))
    monkeypatch.setenv("XORQ_TEST_STATUS_SLEEP", "30")
    try:
        check = git_credential.check_sign_in(REMOTE_URL)

        assert check.failure == "xorq-catalog-auth did not answer within 1 s"
        grandchild = int(pid_file.read_text())
        deadline = time.monotonic() + 10
        while not process_gone(grandchild) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert process_gone(grandchild)
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_the_status_check_gets_no_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    # the tool must never wait on, or read, the terminal xorq runs in
    seen = []
    popen = subprocess.Popen

    def spy(*args: object, **kwargs: object) -> subprocess.Popen:
        seen.append(kwargs.get("stdin"))
        return popen(*args, **kwargs)

    monkeypatch.setattr(credential_tool.subprocess, "Popen", spy)

    check = git_credential.check_sign_in(REMOTE_URL)

    assert check.failure is None
    assert seen == [subprocess.DEVNULL]


@pytest.mark.parametrize(
    ("count", "start"),
    [
        pytest.param(None, 0, id="unset"),
        pytest.param("", 0, id="empty"),
        pytest.param("abc", 0, id="not-a-number"),
        pytest.param("-1", 0, id="negative"),
        pytest.param("2", 2, id="two-already-set"),
        pytest.param("+2", 2, id="signed"),
    ],
)
def test_the_clone_only_helper_follows_entries_already_set(
    monkeypatch: pytest.MonkeyPatch, count: str | None, start: int
) -> None:
    _status_answer(monkeypatch, SERVICE_URL, True)
    if count is None:
        monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    else:
        monkeypatch.setenv("GIT_CONFIG_COUNT", count)

    environment, _check = git_credential.clone_environment(REMOTE_URL)

    added = {
        key: value for key, value in environment.items() if key.startswith("GIT_CONFIG")
    }
    assert added == {
        f"GIT_CONFIG_KEY_{start}": HELPER_KEY,
        f"GIT_CONFIG_VALUE_{start}": "",
        f"GIT_CONFIG_KEY_{start + 1}": HELPER_KEY,
        f"GIT_CONFIG_VALUE_{start + 1}": helper_command(),
        f"GIT_CONFIG_KEY_{start + 2}": f"credential.{SERVICE_URL}.useHttpPath",
        f"GIT_CONFIG_VALUE_{start + 2}": "true",
        "GIT_CONFIG_COUNT": str(start + 3),
    }


def test_no_tool_at_all_warns_and_still_registers(
    tmp_path: Path, isolated_git: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(git_credential, "_uv_bin", lambda: str(tmp_path / "no-uv"))
    catalog = _hosted_catalog(tmp_path / "hosted")

    with pytest.warns(CatalogSignInWarning, match="xorq-catalog-auth is unavailable"):
        catalog.set_remote("origin", REMOTE_URL)

    assert _local_config(catalog.repo, HELPER_KEY) == ["", helper_command()]


def test_uv_not_found_is_a_check_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_uv() -> str:
        raise FileNotFoundError("no uv")

    monkeypatch.setattr(git_credential, "_uv_bin", no_uv)

    check = git_credential.check_sign_in(REMOTE_URL)

    assert check.failure == "xorq-catalog-auth is unavailable (no uv)"


def test_a_url_with_a_nul_raises_out_of_the_check() -> None:
    with pytest.raises(ValueError, match="embedded null byte"):
        git_credential.check_sign_in(f"{REMOTE_URL}\x00")


def test_a_failed_check_names_uvs_last_stderr_line(
    tmp_path: Path, isolated_git: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("XORQ_TEST_STATUS_STDOUT", "")
    monkeypatch.setenv("XORQ_TEST_STATUS_EXIT", "1")
    monkeypatch.setenv("XORQ_TEST_STATUS_STDERR", "resolving\nno such package\n")
    catalog = _hosted_catalog(tmp_path / "hosted")

    with pytest.warns(
        CatalogSignInWarning, match=r"unavailable \(no such package\); the git"
    ):
        catalog.set_remote("origin", REMOTE_URL)


def test_output_that_is_not_utf8_only_warns(
    tmp_path: Path, isolated_git: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("XORQ_TEST_STATUS_STDOUT", "")
    monkeypatch.setenv("XORQ_TEST_STATUS_EXIT", "1")
    monkeypatch.setenv("XORQ_TEST_STATUS_STDERR", os.fsdecode(b"error: \xe9t\xe9 \xff"))
    catalog = _hosted_catalog(tmp_path / "hosted")

    with pytest.warns(CatalogSignInWarning, match="xorq-catalog-auth is unavailable"):
        catalog.set_remote("origin", REMOTE_URL)

    assert _local_config(catalog.repo, HELPER_KEY) == ["", helper_command()]


def test_userinfo_in_the_url_is_neither_sent_nor_named(
    monkeypatch: pytest.MonkeyPatch, catalog_auth_stub: CatalogAuthStub
):
    monkeypatch.setenv("XORQ_TEST_STATUS_STDOUT", "")
    monkeypatch.setenv("XORQ_TEST_STATUS_EXIT", "1")

    check = git_credential.check_sign_in(
        REMOTE_URL.replace("https://", "https://bob:s3cret@")
    )

    (status,) = catalog_auth_stub.calls()
    assert status["argv"] == [*TOOL_PREFIX, "status", "--json", "--url", REMOTE_URL]
    assert "s3cret" not in check.warning(SERVICE_URL)


def test_git_environment_without_uv_adds_nothing(monkeypatch: pytest.MonkeyPatch):
    def no_uv() -> str:
        raise FileNotFoundError("no uv")

    monkeypatch.setattr(git_credential, "_uv_bin", no_uv)

    assert git_environment() == {}


def test_a_config_failure_other_than_unset_stops_registration():
    added = []

    class FailingGit:
        def config(self, *args: str) -> None:
            if "--unset-all" in args:
                # 3: an invalid config file, unlike 5 (the key was not set)
                raise GitCommandError(["git", "config", *args], 3)
            added.append(args)

    repo = SimpleNamespace(git=FailingGit())

    with pytest.raises(GitCommandError):
        git_credential.register_helper(repo, SERVICE_URL)
    assert added == []


def test_no_helper_while_the_catalog_token_is_set(
    tmp_path: Path,
    isolated_git: Path,
    monkeypatch: pytest.MonkeyPatch,
    catalog_auth_stub: CatalogAuthStub,
):
    monkeypatch.setenv("XORQ_CATALOG_TOKEN", "ci-token")
    catalog = _hosted_catalog(tmp_path / "hosted")

    catalog.set_remote("origin", REMOTE_URL)

    assert _local_config(catalog.repo, HELPER_KEY) == []
    assert catalog_auth_stub.calls() == ()
    # the user's own helpers, which may be what gives the token to git, stay
    assert _credential_fill(catalog.repo, REMOTE_URL)["password"] == "decoy"


def test_a_configured_credential_command_leaves_the_helper_line_alone(
    tmp_path: Path,
    isolated_git: Path,
    catalog_auth_stub: CatalogAuthStub,
    stub_credential_tool: StubCredentialTool,
):
    # contract v1 fixes git's helper line; XORQ_CATALOG_CREDENTIAL_COMMAND
    # chooses only where xorq's own blob tokens come from
    catalog = _hosted_catalog(tmp_path / "hosted")

    catalog.set_remote("origin", REMOTE_URL)

    assert _local_config(catalog.repo, HELPER_KEY) == [
        "",
        f"!uv tool run --from 'xorq-catalog-auth>={TOOL_FLOOR}' "
        "xorq-catalog-auth git-credential",
    ]
    assert catalog_auth_stub.commands() == ("status",)
    assert stub_credential_tool.calls() == []


def test_no_helper_under_the_catalog_token_even_with_a_credential_command(
    tmp_path: Path,
    isolated_git: Path,
    monkeypatch: pytest.MonkeyPatch,
    catalog_auth_stub: CatalogAuthStub,
    stub_credential_tool: StubCredentialTool,
):
    # the command outranks the token for blob tokens (content_store), but
    # contract v1 registers no helper while the token is set, command or not
    monkeypatch.setenv("XORQ_CATALOG_TOKEN", "ci-token")
    catalog = _hosted_catalog(tmp_path / "hosted")

    catalog.set_remote("origin", REMOTE_URL)

    assert _local_config(catalog.repo, HELPER_KEY) == []
    assert catalog_auth_stub.calls() == ()
    assert stub_credential_tool.calls() == []


def test_no_helper_for_a_catalog_that_is_not_hosted(
    tmp_path: Path, isolated_git: Path, catalog_auth_stub: CatalogAuthStub
):
    catalog = Catalog.from_repo_path(tmp_path / "plain", init=True)

    catalog.set_remote("origin", REMOTE_URL)

    assert not any(
        line.startswith("credential.")
        for line in catalog.repo.git.config("--local", "--list").splitlines()
    )
    assert catalog_auth_stub.calls() == ()


@pytest.fixture
def hosted_origin(tmp_path: Path, isolated_git: Path) -> Path:
    """A bare hosted catalog that REMOTE_URL reaches through insteadOf."""
    source = _hosted_catalog(tmp_path / "source")
    bare = tmp_path / "origin.git"
    Repo.clone_from(source.repo_path, bare, bare=True)
    with isolated_git.open("a") as config:
        config.write(f'[url "file://{bare}"]\n\tinsteadOf = {REMOTE_URL}\n')
    return bare


def test_clone_registers_the_helper_from_content_store_yaml(
    tmp_path: Path, hosted_origin: Path, catalog_auth_stub: CatalogAuthStub
):
    catalog = Catalog.clone_from(REMOTE_URL, tmp_path / "clone")

    assert catalog.repo.remote().url == REMOTE_URL
    assert _local_config(catalog.repo, HELPER_KEY) == ["", helper_command()]
    # asked once, before the clone; the answer is reused for the warning
    (status,) = catalog_auth_stub.calls()
    assert status["argv"] == [*TOOL_PREFIX, "status", "--json", "--url", REMOTE_URL]


def test_the_clone_only_helper_is_not_written_into_the_clone(
    tmp_path: Path, hosted_origin: Path, monkeypatch: pytest.MonkeyPatch
):
    # the tool names the service without the trailing slash content_store.yaml has
    _status_answer(monkeypatch, SERVICE_URL.rstrip("/"), True)

    catalog = Catalog.clone_from(REMOTE_URL, tmp_path / "clone")

    helper_keys = {
        line.split("=", 1)[0]
        for line in catalog.repo.git.config("--local", "--list").splitlines()
        if line.startswith("credential.")
    }
    assert helper_keys == {HELPER_KEY.lower(), f"credential.{SERVICE_URL}.usehttppath"}


def test_the_clone_only_helper_does_not_outlive_the_clone(
    tmp_path: Path, hosted_origin: Path, monkeypatch: pytest.MonkeyPatch
):
    _status_answer(monkeypatch, SERVICE_URL, True)

    catalog = Catalog.clone_from(REMOTE_URL, tmp_path / "clone")

    assert not any(
        key.startswith("GIT_CONFIG_") for key in catalog.repo.git.environment()
    )


def test_a_clone_from_a_path_asks_nothing(
    tmp_path: Path, hosted_origin: Path, catalog_auth_stub: CatalogAuthStub
):
    catalog = Catalog.clone_from(f"file://{hosted_origin}", tmp_path / "clone")

    assert catalog_auth_stub.calls() == ()
    assert _local_config(catalog.repo, HELPER_KEY) == []


def test_clone_with_the_catalog_token_set_registers_nothing(
    tmp_path: Path,
    hosted_origin: Path,
    monkeypatch: pytest.MonkeyPatch,
    catalog_auth_stub: CatalogAuthStub,
):
    monkeypatch.setenv("XORQ_CATALOG_TOKEN", "ci-token")

    catalog = Catalog.clone_from(REMOTE_URL, tmp_path / "clone")

    assert _local_config(catalog.repo, HELPER_KEY) == []
    assert catalog_auth_stub.calls() == ()


def test_clone_warns_when_nobody_is_signed_in(
    tmp_path: Path, hosted_origin: Path, monkeypatch: pytest.MonkeyPatch
):
    _signed_out(monkeypatch)

    with pytest.warns(CatalogSignInWarning, match="nobody is signed in"):
        catalog = Catalog.clone_from(REMOTE_URL, tmp_path / "clone")

    assert _local_config(catalog.repo, HELPER_KEY) == ["", helper_command()]


def test_set_remote_force_gives_a_plain_git_clone_the_helper(
    tmp_path: Path, hosted_origin: Path
) -> None:
    # the how-to's remedy for a catalog cloned with plain `git clone`
    Repo.clone_from(REMOTE_URL, tmp_path / "plain")
    catalog = Catalog.from_repo_path(tmp_path / "plain")
    assert _local_config(catalog.repo, HELPER_KEY) == []

    catalog.set_remote("origin", REMOTE_URL, force=True)

    assert _local_config(catalog.repo, HELPER_KEY) == ["", helper_command()]
    assert _credential_fill(catalog.repo, REMOTE_URL)["password"] == "stub-token"


def test_git_environment_puts_xorqs_own_uv_first(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.undo()  # the real find_uv_bin, not the autouse stub
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    path = git_environment()["PATH"]

    assert path.split(os.pathsep) == [
        str(Path(find_uv_bin()).parent),
        "/usr/bin",
        "/bin",
    ]


class _AlwaysUnauthorized(BaseHTTPRequestHandler):
    authorizations: list[str]

    def do_GET(self) -> None:
        self.authorizations.append(self.headers.get("Authorization", ""))
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="catalog"')
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def unauthorized_service() -> Iterator[tuple[str, list[str]]]:
    """A loopback git service that demands credentials for every request."""
    authorizations: list[str] = []
    handler = type(
        "Handler", (_AlwaysUnauthorized,), {"authorizations": authorizations}
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/", authorizations
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_runs_the_helper_with_no_uv_on_path(
    tmp_path: Path,
    isolated_git: Path,
    monkeypatch: pytest.MonkeyPatch,
    catalog_auth_stub: CatalogAuthStub,
    unauthorized_service: tuple[str, list[str]],
):
    service_url, authorizations = unauthorized_service
    remote_url = f"{service_url}alice/demo.git"
    # git and nothing else on PATH, as for xorq started from an IDE or a kernel
    bare_path = tmp_path / "bare-path"
    bare_path.mkdir()
    (bare_path / "git").symlink_to(shutil.which("git"))
    monkeypatch.setenv("PATH", str(bare_path))
    assert shutil.which("uv") is None
    catalog = _hosted_catalog(tmp_path / "hosted", service_url)
    catalog.set_remote("origin", remote_url)

    with pytest.raises(GitCommandError):
        catalog.fetch()

    assert "git-credential" in catalog_auth_stub.commands()
    expected = base64.b64encode(b"x-access-token:stub-token").decode()
    assert f"Basic {expected}" in authorizations


def test_clone_runs_the_helper_with_no_uv_on_path(
    tmp_path: Path,
    isolated_git: Path,
    monkeypatch: pytest.MonkeyPatch,
    catalog_auth_stub: CatalogAuthStub,
    unauthorized_service: tuple[str, list[str]],
):
    service_url, authorizations = unauthorized_service
    remote_url = f"{service_url}alice/demo.git"
    _status_answer(monkeypatch, service_url, True)
    bare_path = tmp_path / "bare-path"
    bare_path.mkdir()
    (bare_path / "git").symlink_to(shutil.which("git"))
    monkeypatch.setenv("PATH", str(bare_path))

    with pytest.raises(GitCommandError):
        Catalog.clone_from(remote_url, tmp_path / "clone")

    assert "git-credential" in catalog_auth_stub.commands()
    expected = base64.b64encode(b"x-access-token:stub-token").decode()
    assert f"Basic {expected}" in authorizations


def test_a_clone_under_no_signed_in_service_keeps_the_users_helpers(
    tmp_path: Path,
    isolated_git: Path,
    monkeypatch: pytest.MonkeyPatch,
    catalog_auth_stub: CatalogAuthStub,
    unauthorized_service: tuple[str, list[str]],
):
    service_url, authorizations = unauthorized_service
    _signed_out(monkeypatch)

    with pytest.raises(GitCommandError):
        Catalog.clone_from(f"{service_url}someone/else.git", tmp_path / "clone")

    assert catalog_auth_stub.commands() == ("status",)
    expected = base64.b64encode(b"decoy:decoy").decode()
    assert f"Basic {expected}" in authorizations
