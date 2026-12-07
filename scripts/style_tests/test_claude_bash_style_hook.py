"""Tests for scripts/claude-bash-style-hook.sh, the Bash-side Claude Code style hook.

Each test drives the hook the way Claude Code does, with hook JSON on stdin,
against a throwaway git repository, and reads its verdict: exit 2 with findings,
or exit 0 with one line on stderr saying why nothing was reported.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK = REPO_ROOT / "scripts" / "claude-bash-style-hook.sh"
SETTINGS = REPO_ROOT / ".claude" / "settings.json"

UNTYPED = "def f(a, b):\n    return a + b\n"
# Clean under every rule, so a clean verdict means nothing was flagged rather
# than that the checker was not asked.
TYPED = "from __future__ import annotations\n\n\ndef g(a: int) -> int:\n    return a\n"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *args,
        ],
        cwd=repo,
        capture_output=True,
        check=True,
    )


def _hook(
    repo: Path,
    mode: str,
    *,
    cwd: Path | None = None,
    path: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the hook as Claude Code would after one tool call."""
    payload = {
        "session_id": "test-session",
        "cwd": str(cwd or repo),
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": ":"},
    }
    env = ["env", f"TMPDIR={repo.parent / 'state'}"]
    if path is not None:
        env.append(f"PATH={path}")
    return subprocess.run(
        [*env, shutil.which("bash") or "bash", str(HOOK), mode],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with one committed, clean module."""
    root = tmp_path / "repo"
    (root / "python" / "pkg").mkdir(parents=True)
    (root / "python" / "pkg" / "base.py").write_text(TYPED)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    return root


@pytest.fixture
def seeded(repo: Path) -> Path:
    """The repository after the session's first tool call has seeded a snapshot."""
    first = _hook(repo, "check")
    assert first.returncode == 0, first.stderr
    assert "seeded" in first.stderr
    return repo


def _reported_lines(proc: subprocess.CompletedProcess[str], path: str) -> set[int]:
    return {
        int(line.split(":")[1])
        for line in proc.stderr.splitlines()
        if line.startswith(f"{path}:")
    }


def test_first_call_seeds_and_checks_nothing(repo: Path) -> None:
    (repo / "python" / "pkg" / "early.py").write_text(UNTYPED)

    proc = _hook(repo, "check")

    assert proc.returncode == 0, proc.stderr
    assert "seeded" in proc.stderr


def test_reports_an_untracked_new_file(seeded: Path) -> None:
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    proc = _hook(seeded, "check")

    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/new.py:1: [type-annotations]" in proc.stderr


def test_reports_only_the_lines_the_call_changed(seeded: Path) -> None:
    """Old findings in a touched file stay out of the report."""
    legacy = seeded / "python" / "pkg" / "legacy.py"
    legacy.write_text(UNTYPED)
    assert _hook(seeded, "check").returncode == 2
    with legacy.open("a") as f:
        f.write("\n\ndef h(c):\n    return c\n")

    proc = _hook(seeded, "check")

    assert proc.returncode == 2, proc.stderr
    assert _reported_lines(proc, "python/pkg/legacy.py") == {5}


def test_clean_change_passes(seeded: Path) -> None:
    (seeded / "python" / "pkg" / "typed.py").write_text(TYPED)

    proc = _hook(seeded, "check")

    assert proc.returncode == 0, proc.stderr
    assert "clean" in proc.stderr


def test_findings_are_reported_once(seeded: Path) -> None:
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)
    assert _hook(seeded, "check").returncode == 2

    proc = _hook(seeded, "check")

    assert proc.returncode == 0, proc.stderr
    assert "no Python changes" in proc.stderr


def test_absorb_moves_the_snapshot_without_checking(seeded: Path) -> None:
    """Lines an Edit or Write call wrote are the Edit|Write hook's to report."""
    (seeded / "python" / "pkg" / "edited.py").write_text(UNTYPED)

    absorbed = _hook(seeded, "absorb")
    proc = _hook(seeded, "check")

    assert absorbed.returncode == 0, absorbed.stderr
    assert proc.returncode == 0, proc.stderr


def test_checks_from_a_subdirectory(seeded: Path) -> None:
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    proc = _hook(seeded, "check", cwd=seeded / "python" / "pkg")

    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/new.py:1: [type-annotations]" in proc.stderr


@pytest.mark.parametrize(
    ("move", "expected"),
    [
        pytest.param("commit", 2, id="one-commit-still-checks"),
        pytest.param("branch", 0, id="checkout-reseeds"),
    ],
)
def test_head_moves(seeded: Path, move: str, expected: int) -> None:
    """A commit keeps the check; any other HEAD move reseeds instead.

    A checkout brings in lines nobody wrote in this session, so reporting them
    would blame the call for someone else's code.
    """
    if move == "commit":
        (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)
        _git(seeded, "add", "-A")
        _git(seeded, "commit", "-qm", "add new")
    else:
        _git(seeded, "checkout", "-q", "-b", "other")
        (seeded / "python" / "pkg" / "theirs.py").write_text(UNTYPED)
        _git(seeded, "add", "-A")
        _git(seeded, "commit", "-qm", "theirs")
        _git(seeded, "checkout", "-q", "main")
        _git(seeded, "merge", "-q", "--no-ff", "-m", "merge theirs", "other")

    proc = _hook(seeded, "check")

    assert proc.returncode == expected, proc.stderr


def test_merge_in_progress_is_not_checked(seeded: Path) -> None:
    notes = seeded / "notes.txt"
    notes.write_text("main\n")
    _git(seeded, "add", "-A")
    _git(seeded, "commit", "-qm", "notes on main")
    _git(seeded, "checkout", "-q", "-b", "other", "HEAD~1")
    notes.write_text("other\n")
    (seeded / "python" / "pkg" / "theirs.py").write_text(UNTYPED)
    _git(seeded, "add", "-A")
    _git(seeded, "commit", "-qm", "notes on other")
    _git(seeded, "checkout", "-q", "main")
    assert _hook(seeded, "check").returncode == 0
    merge = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "merge", "other"],
        cwd=seeded,
        capture_output=True,
        check=False,
    )
    assert merge.returncode != 0, "the merge was meant to conflict"

    proc = _hook(seeded, "check")

    assert proc.returncode == 0, proc.stderr
    assert "MERGE_HEAD present" in proc.stderr


def test_missing_checker_skips_quietly(seeded: Path, tmp_path: Path) -> None:
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    proc = _hook(seeded, "check", path=str(empty))

    assert proc.returncode == 0, proc.stderr
    assert "xorq-check-style not on PATH, skipped" in proc.stderr


def test_outside_a_git_repository_skips_quietly(tmp_path: Path) -> None:
    loose = tmp_path / "loose"
    loose.mkdir()

    proc = _hook(loose, "check")

    assert proc.returncode == 0, proc.stderr
    assert "not in a git work tree" in proc.stderr


@pytest.mark.parametrize(
    ("event", "matcher", "mode"),
    [
        pytest.param("PostToolUse", "Bash", "check", id="bash-success"),
        pytest.param("PostToolUseFailure", "Bash", "check", id="bash-failure"),
        pytest.param("PostToolUse", "Edit|Write", "absorb", id="edit-write"),
    ],
)
def test_settings_wire_the_hook(event: str, matcher: str, mode: str) -> None:
    """A Bash call that exits non-zero fires only PostToolUseFailure.

    Wiring PostToolUse alone would leave `python write.py && pytest` unchecked
    whenever the tests fail.
    """
    entries = json.loads(SETTINGS.read_text())["hooks"].get(event, [])
    commands = [
        hook["command"]
        for entry in entries
        if entry.get("matcher") == matcher
        for hook in entry["hooks"]
    ]
    assert any(f'claude-bash-style-hook.sh" {mode}' in c for c in commands), commands
