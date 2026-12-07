"""Tests for scripts/claude_bash_style_hook.py, the Bash-side Claude Code style hook.

Each test drives the hook the way Claude Code does, with hook JSON on stdin,
against a throwaway git repository, and reads its verdict: exit 2 with findings,
or exit 0 with one line on stderr saying why nothing was reported.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK = REPO_ROOT / "scripts" / "claude_bash_style_hook.py"
SETTINGS = REPO_ROOT / ".claude" / "settings.json"

UNTYPED = "def f(a, b):\n    return a + b\n"
# Clean under every rule, so a clean verdict means nothing was flagged rather
# than that the checker was not asked.
TYPED = "from __future__ import annotations\n\n\ndef g(a: int) -> int:\n    return a\n"
LEGACY = "python/pkg/legacy.py"


def _git(
    repo: Path, *args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Git with an identity and no hooks, as on a bare CI runner."""
    return subprocess.run(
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
        text=True,
        check=check,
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
    # tempfile.gettempdir() ignores a TMPDIR that does not exist, which would
    # put every test's snapshots in one shared directory.
    state = repo.parent / "state"
    state.mkdir(exist_ok=True)
    env = ["env", f"TMPDIR={state}"]
    if path is not None:
        env.append(f"PATH={path}")
    return subprocess.run(
        [*env, sys.executable, str(HOOK), mode],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
    )


def _commit(repo: Path, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with a clean module and an untyped one, both committed."""
    root = tmp_path / "repo"
    (root / "python" / "pkg").mkdir(parents=True)
    (root / "python" / "pkg" / "base.py").write_text(TYPED)
    (root / LEGACY).write_text(UNTYPED)
    _git(root, "init", "-q", "-b", "main")
    _commit(root, "base")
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
    """The committed untyped function at line 1 stays out of the report."""
    with (seeded / LEGACY).open("a") as f:
        f.write("\n\ndef h(c):\n    return c\n")

    proc = _hook(seeded, "check")

    assert proc.returncode == 2, proc.stderr
    assert _reported_lines(proc, LEGACY) == {5}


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
    assert "no new uncommitted Python lines" in proc.stderr


def test_absorb_moves_the_snapshot_without_checking(seeded: Path) -> None:
    """Lines an Edit or Write call wrote are the Edit|Write hook's to report."""
    (seeded / "python" / "pkg" / "edited.py").write_text(UNTYPED)

    absorbed = _hook(seeded, "absorb")
    proc = _hook(seeded, "check")

    assert absorbed.returncode == 0, absorbed.stderr
    assert proc.returncode == 0, proc.stderr
    assert "no new uncommitted Python lines" in proc.stderr


def test_checks_from_a_subdirectory(seeded: Path) -> None:
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    proc = _hook(seeded, "check", cwd=seeded / "python" / "pkg")

    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/new.py:1: [type-annotations]" in proc.stderr


def test_reports_a_file_whose_name_git_quotes(seeded: Path) -> None:
    (seeded / "python" / "pkg" / 'odd"name.py').write_text(UNTYPED)

    proc = _hook(seeded, "check")

    assert proc.returncode == 2, proc.stderr
    assert 'python/pkg/odd"name.py:1: [type-annotations]' in proc.stderr


def _branch_with_theirs(repo: Path) -> None:
    """One commit on `other` adding someone else's untyped module."""
    _git(repo, "checkout", "-q", "-b", "other")
    (repo / "python" / "pkg" / "theirs.py").write_text(UNTYPED)
    _commit(repo, "theirs")
    _git(repo, "checkout", "-q", "main")


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param("stash", id="stash"),
        pytest.param("restore", id="restore"),
        pytest.param("mv", id="git-mv"),
        pytest.param("fast-forward", id="fast-forward"),
        pytest.param("cherry-pick", id="cherry-pick"),
        pytest.param("merge", id="merge-commit"),
    ],
)
def test_lines_git_brings_in_are_not_reported(repo: Path, operation: str) -> None:
    """A call that only moves existing code around answers for none of it.

    Each operation puts the committed untyped function in legacy.py, or someone
    else's in theirs.py, onto the new side of the snapshot diff.
    """
    if operation in ("stash", "restore"):
        # An Edit fixed legacy.py and absorb took the fix into the snapshot.
        assert _hook(repo, "check").returncode == 0
        (repo / LEGACY).write_text(TYPED)
        assert _hook(repo, "absorb").returncode == 0
    elif operation in ("fast-forward", "cherry-pick", "merge"):
        _branch_with_theirs(repo)
        assert _hook(repo, "check").returncode == 0
    else:
        assert _hook(repo, "check").returncode == 0

    if operation == "stash":
        _git(repo, "stash", "-q")
    elif operation == "restore":
        _git(repo, "checkout", "--", LEGACY)
    elif operation == "mv":
        _git(repo, "mv", LEGACY, "python/pkg/moved.py")
    elif operation == "fast-forward":
        _git(repo, "merge", "-q", "--ff-only", "other")
    elif operation == "cherry-pick":
        _git(repo, "cherry-pick", "other")
    else:
        _git(repo, "merge", "-q", "--no-ff", "-m", "merge theirs", "other")

    proc = _hook(repo, "check")

    assert proc.returncode == 0, proc.stderr
    assert "no new uncommitted Python lines" in proc.stderr


def test_lines_written_and_committed_in_one_call_are_not_checked(seeded: Path) -> None:
    """The accepted cost of not blaming a call for commits it did not write.

    A line committed in the call that wrote it looks like a line a pull brought
    in. The pre-commit gate still sees it, with the ratchet applied.
    """
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)
    _commit(seeded, "write and commit")

    proc = _hook(seeded, "check")

    assert proc.returncode == 0, proc.stderr
    assert "no new uncommitted Python lines" in proc.stderr


def test_merge_in_progress_is_not_checked(repo: Path) -> None:
    notes = repo / "notes.txt"
    notes.write_text("main\n")
    _commit(repo, "notes on main")
    _git(repo, "checkout", "-q", "-b", "other", "HEAD~1")
    notes.write_text("other\n")
    (repo / "python" / "pkg" / "theirs.py").write_text(UNTYPED)
    _commit(repo, "notes on other")
    _git(repo, "checkout", "-q", "main")
    assert _hook(repo, "check").returncode == 0
    _git(repo, "merge", "other", check=False)
    assert (repo / ".git" / "MERGE_HEAD").exists(), "the merge was meant to conflict"

    proc = _hook(repo, "check")

    assert proc.returncode == 0, proc.stderr
    assert "MERGE_HEAD present" in proc.stderr


def test_a_conflict_at_seed_time_does_not_disable_the_hook(repo: Path) -> None:
    """A stash pop conflict leaves unmerged entries and no MERGE_HEAD."""
    notes = repo / "notes.txt"
    notes.write_text("base\n")
    _commit(repo, "notes")
    notes.write_text("stashed\n")
    _git(repo, "stash", "-q")
    notes.write_text("committed\n")
    _commit(repo, "notes again")
    _git(repo, "stash", "pop", check=False)
    assert "UU notes.txt" in _git(repo, "status", "--short").stdout

    seeded = _hook(repo, "check")
    notes.write_text("resolved\n")
    _git(repo, "add", "notes.txt")
    (repo / "python" / "pkg" / "new.py").write_text(UNTYPED)
    proc = _hook(repo, "check")

    assert seeded.returncode == 0, seeded.stderr
    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/new.py:1: [type-annotations]" in proc.stderr


def test_split_index_writes_nothing_into_the_repository(repo: Path) -> None:
    _git(repo, "config", "core.splitIndex", "true")
    _git(repo, "update-index", "--split-index")
    before = sorted(p.name for p in (repo / ".git").iterdir())

    # Enough calls for git to want a new shared index were the private index split.
    for i in range(25):
        (repo / "python" / "pkg" / f"new{i}.py").write_text(TYPED)
        proc = _hook(repo, "check")
        assert proc.returncode == 0, proc.stderr
        assert "skipped" not in proc.stderr, proc.stderr

    assert sorted(p.name for p in (repo / ".git").iterdir()) == before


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
    assert any(f'claude_bash_style_hook.py" {mode}' in c for c in commands), commands
