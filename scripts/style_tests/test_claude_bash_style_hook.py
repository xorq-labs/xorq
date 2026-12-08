"""Tests for scripts/claude_bash_style_hook.py, the Bash-side Claude Code style hook.

Each test drives the hook the way Claude Code does, with hook JSON on stdin,
against a throwaway git repository, and reads its verdict: exit 2 with findings,
or exit 0 with one line on stderr saying why nothing was reported.
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
import os
import shutil
import stat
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
    command: str = ":",
    file_path: Path | None = None,
    session: str = "test-session",
) -> subprocess.CompletedProcess[str]:
    """Run the hook as Claude Code would after one tool call.

    `absorb` follows an Edit or Write naming `file_path`; `check` follows a Bash
    call running `command`.
    """
    tool_input = (
        {"file_path": str(file_path)} if mode == "absorb" else {"command": command}
    )
    payload = {
        "session_id": session,
        "cwd": str(cwd or repo),
        "hook_event_name": "PostToolUse",
        "tool_name": "Write" if mode == "absorb" else "Bash",
        "tool_input": tool_input,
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
    assert "snapshot seeded, nothing checked" in first.stderr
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
    assert "snapshot seeded, nothing checked" in proc.stderr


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
    edited = seeded / "python" / "pkg" / "edited.py"
    edited.write_text(UNTYPED)

    absorbed = _hook(seeded, "absorb", file_path=edited)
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
        assert _hook(repo, "absorb", file_path=repo / LEGACY).returncode == 0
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


def _hook_base(repo: Path) -> Path:
    """The hook's per-user directory under the test's TMPDIR."""
    return repo.parent / "state" / f"xorq-style-hook-{os.getuid()}"


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(
            "git checkout other -- python/pkg/theirs.py", id="checkout-ref-path"
        ),
        pytest.param("git merge --squash other", id="merge-squash"),
        pytest.param("git cherry-pick -n other", id="cherry-pick-no-commit"),
    ],
)
def test_a_call_running_a_tree_writing_git_command_is_not_checked(
    repo: Path, command: str
) -> None:
    """These leave another branch's lines uncommitted, with no marker behind."""
    _branch_with_theirs(repo)
    assert _hook(repo, "check").returncode == 0
    _git(repo, *command.split()[1:])

    proc = _hook(repo, "check", command=command)

    assert proc.returncode == 0, proc.stderr
    assert f"command runs `git {command.split()[1]}`" in proc.stderr


def test_lines_a_git_command_brings_in_would_otherwise_be_reported(repo: Path) -> None:
    """Why the command is read: by content alone, the call wrote theirs.py."""
    _branch_with_theirs(repo)
    assert _hook(repo, "check").returncode == 0
    _git(repo, "checkout", "other", "--", "python/pkg/theirs.py")

    proc = _hook(repo, "check", command=":")

    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/theirs.py:1:" in proc.stderr


def test_a_call_adding_many_files_is_not_checked(seeded: Path) -> None:
    """An unpacked dependency is not code to fix line by line."""
    deps = seeded / "deps"
    deps.mkdir()
    for i in range(51):
        (deps / f"mod{i}.py").write_text(UNTYPED)

    proc = _hook(seeded, "check")

    assert proc.returncode == 0, proc.stderr
    assert "51 files changed in one call, not checked" in proc.stderr


def test_snapshots_are_private_to_the_user(repo: Path) -> None:
    """Private under the usual umask 022, not only under a strict one."""
    state = repo.parent / "state"
    state.mkdir()
    proc = subprocess.run(
        ["sh", "-c", 'umask 022 && exec "$@"', "sh", "env", f"TMPDIR={state}"]
        + [sys.executable, str(HOOK), "check"],
        input=json.dumps({"session_id": "test-session", "cwd": str(repo)}),
        capture_output=True,
        text=True,
        check=False,
    )

    assert "snapshot seeded, nothing checked" in proc.stderr, proc.stderr
    assert stat.S_IMODE(_hook_base(repo).stat().st_mode) == 0o700


def test_refuses_a_base_directory_others_can_write(repo: Path) -> None:
    """A directory another user made or can write could plant or read snapshots."""
    base = _hook_base(repo)
    base.parent.mkdir()
    base.mkdir()
    base.chmod(0o777)

    proc = _hook(repo, "check")

    assert proc.returncode == 0, proc.stderr
    assert "is not a private directory of this user, skipped" in proc.stderr


def test_absorb_leaves_other_files_for_the_next_check(seeded: Path) -> None:
    """A background write followed by an Edit is still checked at the next Bash call."""
    background = seeded / "python" / "pkg" / "background.py"
    background.write_text(UNTYPED)
    edited = seeded / "python" / "pkg" / "edited.py"
    edited.write_text(UNTYPED)
    assert _hook(seeded, "absorb", file_path=edited).returncode == 0

    proc = _hook(seeded, "check")

    assert proc.returncode == 2, proc.stderr
    assert _reported_lines(proc, "python/pkg/background.py") == {1}
    assert not _reported_lines(proc, "python/pkg/edited.py")


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("café.py", id="non-ascii"),
        pytest.param('café"x.py', id="non-ascii-and-quote"),
    ],
)
def test_reports_a_non_ascii_file_name(seeded: Path, name: str) -> None:
    """git quotes these as octal bytes, which must decode back to the name."""
    (seeded / "python" / "pkg" / name).write_text(UNTYPED)

    proc = _hook(seeded, "check")

    assert proc.returncode == 2, proc.stderr
    assert f"python/pkg/{name}:1: [type-annotations]" in proc.stderr


def test_lines_survive_a_checker_failure(seeded: Path, tmp_path: Path) -> None:
    """A failed check leaves the snapshot where it was, so nothing is lost."""
    fake = tmp_path / "fake-bin"
    fake.mkdir()
    checker = fake / "xorq-check-style"
    checker.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    checker.chmod(0o755)
    tools = {Path(shutil.which(tool) or tool).parent for tool in ("git", "env")}
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    failed = _hook(seeded, "check", path=":".join(map(str, [fake, *tools])))
    proc = _hook(seeded, "check")

    assert failed.returncode == 0, failed.stderr
    assert "checker failed: boom" in failed.stderr
    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/new.py:1: [type-annotations]" in proc.stderr


def test_a_corrupt_private_index_is_rebuilt(seeded: Path) -> None:
    """Rebuilt from HEAD once, rather than skipping every later call."""
    (index,) = _hook_base(seeded).glob("*/*/index")
    index.write_bytes(b"not an index")
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    proc = _hook(seeded, "check")

    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/new.py:1: [type-annotations]" in proc.stderr


def test_a_repository_recreated_at_the_same_path_reseeds(seeded: Path) -> None:
    """The old snapshot names blobs the new repository does not have."""
    shutil.rmtree(seeded / ".git")
    (seeded / LEGACY).write_text(TYPED)
    _git(seeded, "init", "-q", "-b", "main")
    _commit(seeded, "again")

    proc = _hook(seeded, "check")
    after = _hook(seeded, "check")

    assert proc.returncode == 0, proc.stderr
    assert "previous snapshot unreadable: reseeded" in proc.stderr
    assert after.returncode == 0, after.stderr
    assert "no new uncommitted Python lines" in after.stderr


def test_parallel_calls_report_a_finding_once(seeded: Path) -> None:
    """Claude Code runs the hooks of parallel tool calls concurrently."""
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: _hook(seeded, "check"), range(8)))

    assert sorted(r.returncode for r in results) == [0] * 7 + [2], [
        r.stderr for r in results
    ]
    assert not [r.stderr for r in results if "skipped" in r.stderr]


def test_a_system_without_fcntl_skips_quietly(seeded: Path) -> None:
    """Windows has no fcntl; an ImportError there would fail every tool call."""
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)
    without_fcntl = (
        "import runpy, sys; sys.modules['fcntl'] = None; "
        f"sys.argv = ['hook', 'check']; runpy.run_path({str(HOOK)!r}, run_name='__main__')"
    )

    proc = subprocess.run(
        [sys.executable, "-c", without_fcntl],
        input=json.dumps({"session_id": "test-session", "cwd": str(seeded)}),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert "not a POSIX system, skipped" in proc.stderr


def test_hook_parses_on_python_3_7() -> None:
    """A syntax error is a loud failure on every tool call, before any guard runs."""
    ast.parse(HOOK.read_text(), feature_version=(3, 7))


def test_hook_uses_no_git_2_31_flags() -> None:
    """`--path-format` needs git 2.31; older git would leave the hook dead."""
    assert '"--path-format' not in HOOK.read_text()


def test_an_edit_in_another_work_tree_is_absorbed_there(
    seeded: Path, tmp_path: Path
) -> None:
    """A session in one checkout edits a file in another: no later Bash call there
    should answer for it."""
    other = tmp_path / "other"
    (other / "pkg").mkdir(parents=True)
    (other / "pkg" / "base.py").write_text(TYPED)
    _git(other, "init", "-q", "-b", "main")
    _commit(other, "base")
    assert _hook(other, "check").returncode == 0
    edited = other / "pkg" / "edited.py"
    edited.write_text(UNTYPED)

    absorbed = _hook(seeded, "absorb", file_path=edited)
    proc = _hook(other, "check", command="ls")

    assert absorbed.returncode == 0, absorbed.stderr
    assert proc.returncode == 0, proc.stderr
    assert "no new uncommitted Python lines" in proc.stderr


def test_a_non_utf8_file_does_not_disable_the_hook(seeded: Path) -> None:
    """It is held, not reported, and the next file is still checked."""
    (seeded / "python" / "pkg" / "latin.py").write_bytes(b'X = "\xe9"\n')

    first = _hook(seeded, "check")
    (seeded / "python" / "pkg" / "later.py").write_text(UNTYPED)
    proc = _hook(seeded, "check")

    assert first.returncode == 0, first.stderr
    assert "held until they parse: python/pkg/latin.py" in first.stderr
    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/later.py:1: [type-annotations]" in proc.stderr


def test_a_declared_non_utf8_file_is_held(seeded: Path) -> None:
    """Valid Python by its coding line, but the checker reads UTF-8 only."""
    (seeded / "python" / "pkg" / "latin.py").write_bytes(
        b'# -*- coding: latin-1 -*-\nX = "\xe9t\xe9"\n\n\ndef h(z):\n    return z\n'
    )

    proc = _hook(seeded, "check")

    assert proc.returncode == 0, proc.stderr
    assert "held until they parse: python/pkg/latin.py" in proc.stderr


def test_a_file_written_across_two_calls_is_checked_once_it_parses(
    seeded: Path,
) -> None:
    """The first call leaves it half-written; its lines wait, not block.

    The checker passes a file it cannot parse, so recording it as clean would
    lose the lines; reporting it would blame a write still in progress.
    """
    module = seeded / "python" / "pkg" / "partial.py"
    module.write_text("def f(a):\n")

    first = _hook(seeded, "check")
    with module.open("a") as f:
        f.write("    return a\n")
    second = _hook(seeded, "check")

    assert first.returncode == 0, first.stderr
    assert "held until they parse: python/pkg/partial.py" in first.stderr
    assert second.returncode == 2, second.stderr
    assert _reported_lines(second, "python/pkg/partial.py") == {1}


def test_a_parse_error_the_call_did_not_write_is_not_blamed(seeded: Path) -> None:
    """An Edit left the file broken; a Bash call adds one valid line to it."""
    base = seeded / "python" / "pkg" / "base.py"
    base.write_text(TYPED + "VALUES = [\n    1,\n")
    assert _hook(seeded, "absorb", file_path=base).returncode == 0
    with base.open("a") as f:
        f.write("    2,\n")

    proc = _hook(seeded, "check")

    assert proc.returncode == 0, proc.stderr
    assert "held until they parse: python/pkg/base.py" in proc.stderr


def test_absorbing_a_gitignored_file_keeps_pending_lines(seeded: Path) -> None:
    """Adding an ignored path fails; that must not fall back to absorbing all."""
    (seeded / ".gitignore").write_text("ignored/\n")
    (seeded / "ignored").mkdir()
    ignored = seeded / "ignored" / "x.py"
    ignored.write_text(UNTYPED)
    (seeded / "python" / "pkg" / "pending.py").write_text(UNTYPED)

    absorbed = _hook(seeded, "absorb", file_path=ignored)
    proc = _hook(seeded, "check")

    assert absorbed.returncode == 0, absorbed.stderr
    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/pending.py:1: [type-annotations]" in proc.stderr


def test_an_active_session_is_not_pruned(seeded: Path) -> None:
    """Age is the session directory's, which every call refreshes."""
    session = next(p for p in _hook_base(seeded).iterdir() if p.is_dir())
    week_ago = session.stat().st_mtime - 8 * 24 * 3600
    os.utime(session, (week_ago, week_ago))
    assert _hook(seeded, "check").returncode == 0

    proc = _hook(seeded, "check", session="another-session")

    assert "snapshot seeded, nothing checked" in proc.stderr, proc.stderr
    assert session.is_dir()


def test_a_session_idle_for_a_week_is_pruned(seeded: Path) -> None:
    session = next(p for p in _hook_base(seeded).iterdir() if p.is_dir())
    week_ago = session.stat().st_mtime - 8 * 24 * 3600
    os.utime(session, (week_ago, week_ago))

    _hook(seeded, "check", session="another-session")

    assert not session.exists()


def test_form_feeds_do_not_shift_line_numbers(seeded: Path) -> None:
    """splitlines() would split there; a diff line ends only at a newline."""
    (seeded / "python" / "pkg" / "ff.py").write_text(
        "import os  # \x0c tail\ndef h(z):\n    return z\n"
    )

    proc = _hook(seeded, "check")

    assert proc.returncode == 2, proc.stderr
    assert _reported_lines(proc, "python/pkg/ff.py") == {1, 2}


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(
            "cat > python/pkg/new.py <<'EOF'\nimport subprocess\n"
            'subprocess.run(["git", "stash"])\nEOF',
            id="git-in-written-source",
        ),
        pytest.param("git commit -qam wip", id="git-commit"),
        pytest.param("git log -- scripts/apply.sh", id="git-log-path"),
        pytest.param("legit checkout x", id="word-ending-in-git"),
        pytest.param("./my-git stash", id="hyphenated-name-ending-in-git"),
        pytest.param("tool.git checkout x", id="dotted-name-ending-in-git"),
    ],
)
def test_a_command_merely_mentioning_git_words_is_checked(
    seeded: Path, command: str
) -> None:
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    proc = _hook(seeded, "check", command=command)

    assert proc.returncode == 2, proc.stderr


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(
            'for f in a.py; do git checkout main -- "$f"; done', id="for-loop"
        ),
        pytest.param("if git stash pop; then echo ok; fi", id="if-condition"),
        pytest.param("timeout 60 git checkout x -- y.py", id="after-timeout"),
        pytest.param("bash -c 'git stash pop'", id="inside-bash-c"),
        pytest.param('git -C "/a b" stash pop', id="quoted-path-option"),
        pytest.param("git --git-dir .git checkout x", id="long-option-value"),
        pytest.param("/usr/bin/git restore y.py", id="absolute-path"),
        pytest.param("git -P stash pop", id="short-option"),
    ],
)
def test_a_tree_writing_git_command_in_any_shell_form_is_not_checked(
    seeded: Path, command: str
) -> None:
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    proc = _hook(seeded, "check", command=command)

    assert proc.returncode == 0, proc.stderr
    assert "command runs `git " in proc.stderr


def test_absorbing_into_a_tree_without_a_snapshot_does_not_seed_it(
    seeded: Path, tmp_path: Path
) -> None:
    """Else the next Bash call there answers for everything since the edit."""
    other = tmp_path / "other"
    (other / "pkg").mkdir(parents=True)
    (other / "pkg" / "base.py").write_text(TYPED)
    _git(other, "init", "-q", "-b", "main")
    _commit(other, "base")
    edited = other / "pkg" / "edited.py"
    edited.write_text(TYPED)
    assert _hook(seeded, "absorb", file_path=edited).returncode == 0
    (other / "pkg" / "theirs.py").write_text(UNTYPED)

    proc = _hook(other, "check", command="ls")

    assert proc.returncode == 0, proc.stderr
    assert "snapshot seeded, nothing checked" in proc.stderr


def test_a_continued_git_command_is_recognized(seeded: Path) -> None:
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    proc = _hook(seeded, "check", command="git -C . \\\n  checkout other -- x.py")

    assert proc.returncode == 0, proc.stderr
    assert "command runs `git checkout`" in proc.stderr


def test_a_repository_without_python_files_checks_the_first_one(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README").write_text("no python here\n")
    _git(root, "init", "-q", "-b", "main")
    _commit(root, "base")
    seed = _hook(root, "check")
    (root / "first.py").write_text(UNTYPED)

    proc = _hook(root, "check")

    assert "snapshot seeded, nothing checked" in seed.stderr, seed.stderr
    assert proc.returncode == 2, proc.stderr
    assert "first.py:1: [type-annotations]" in proc.stderr


def test_a_file_the_checker_fails_on_costs_only_its_own_lines(
    seeded: Path, tmp_path: Path
) -> None:
    fake = tmp_path / "fake-bin"
    fake.mkdir()
    real = shutil.which("xorq-check-style")
    assert real is not None
    checker = fake / "xorq-check-style"
    checker.write_text(
        "#!/bin/sh\ninput=$(cat)\n"
        'case "$input" in *bad.py*) echo choked >&2; exit 3;; esac\n'
        f'printf "%s\\n" "$input" | exec {real} "$@"\n'
    )
    checker.chmod(0o755)
    tools = {Path(shutil.which(tool) or tool).parent for tool in ("git", "env")}
    (seeded / "python" / "pkg" / "bad.py").write_text(UNTYPED)
    (seeded / "python" / "pkg" / "good.py").write_text(UNTYPED)

    proc = _hook(seeded, "check", path=":".join(map(str, [fake, *tools])))

    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/good.py:1: [type-annotations]" in proc.stderr
    assert "could not check: python/pkg/bad.py" in proc.stderr


def test_a_held_file_releases_only_lines_written_since_it_was_held(
    repo: Path,
) -> None:
    """Uncommitted work already there at the seed is not this session's."""
    base = repo / "python" / "pkg" / "base.py"
    with base.open("a") as f:
        f.write("\n\ndef old_wip(p, q):\n    return p\n")
    assert "snapshot seeded" in _hook(repo, "check").stderr
    with base.open("a") as f:
        f.write("\n\ndef k(a):\n")
    held = _hook(repo, "check")
    with base.open("a") as f:
        f.write("    return a\n")

    proc = _hook(repo, "check")

    assert "held until they parse: python/pkg/base.py" in held.stderr
    assert proc.returncode == 2, proc.stderr
    assert "missing type annotations: a, return" in proc.stderr
    assert "p, q" not in proc.stderr


def test_a_held_file_does_not_report_its_findings_again(seeded: Path) -> None:
    module = seeded / "python" / "pkg" / "n.py"
    module.write_text(UNTYPED)
    assert _hook(seeded, "check").returncode == 2
    with module.open("a") as f:
        f.write("\n\nVALUES = [\n")
    held = _hook(seeded, "check")
    with module.open("a") as f:
        f.write("]\n")

    proc = _hook(seeded, "check")

    assert "held until they parse: python/pkg/n.py" in held.stderr
    assert proc.returncode == 0, proc.stderr
    assert "clean (" in proc.stderr


def test_an_edit_to_a_held_file_answers_for_its_lines(seeded: Path) -> None:
    """The Edit|Write hook checked the file; a later Bash call did not write it."""
    module = seeded / "python" / "pkg" / "e.py"
    module.write_text(UNTYPED + "VALUES = [\n    1,\n")
    assert _hook(seeded, "absorb", file_path=module).returncode == 0
    with module.open("a") as f:
        f.write("    2,\n")
    assert "held until they parse" in _hook(seeded, "check").stderr
    with module.open("a") as f:
        f.write("]\n")
    assert _hook(seeded, "absorb", file_path=module).returncode == 0

    proc = _hook(seeded, "check", command="ls")

    assert proc.returncode == 0, proc.stderr
    assert "clean (" in proc.stderr


def test_a_skipped_git_call_answers_for_a_held_file(repo: Path) -> None:
    """The lines git checks out into a held file are another branch's."""
    _git(repo, "checkout", "-qb", "other")
    (repo / "python" / "pkg" / "x.py").write_text(UNTYPED)
    _commit(repo, "theirs")
    _git(repo, "checkout", "-q", "main")
    assert _hook(repo, "check").returncode == 0
    (repo / "python" / "pkg" / "x.py").write_text("def broken(:\n")
    assert "held until they parse" in _hook(repo, "check").stderr
    command = "git checkout other -- python/pkg/x.py"
    _git(repo, *command.split()[1:])
    assert "not checked" in _hook(repo, "check", command=command).stderr

    proc = _hook(repo, "check", command="ls")

    assert proc.returncode == 0, proc.stderr
    assert "clean (" in proc.stderr


def test_a_held_file_deleted_then_written_by_an_edit_is_not_blamed(
    seeded: Path,
) -> None:
    module = seeded / "python" / "pkg" / "d.py"
    module.write_text("def broken(:\n")
    assert "held until they parse" in _hook(seeded, "check").stderr
    module.unlink()
    assert _hook(seeded, "check").returncode == 0
    module.write_text(UNTYPED)
    assert _hook(seeded, "absorb", file_path=module).returncode == 0

    proc = _hook(seeded, "check", command="ls")

    assert proc.returncode == 0, proc.stderr
    assert "clean (" in proc.stderr


def test_a_file_the_parser_overflows_on_is_held(seeded: Path) -> None:
    """Not an internal error that skips every other file in the call."""
    (seeded / "python" / "pkg" / "deep.py").write_text("x = " + "-" * 200000 + "1\n")
    (seeded / "python" / "pkg" / "other.py").write_text(UNTYPED)

    proc = _hook(seeded, "check")

    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/other.py:1: [type-annotations]" in proc.stderr
    assert "held until they parse: python/pkg/deep.py" in proc.stderr


def test_a_file_the_parser_recurses_too_deep_on_is_held(seeded: Path) -> None:
    """A long operator chain raises RecursionError, not the parser's MemoryError."""
    (seeded / "python" / "pkg" / "chain.py").write_text(
        "x = 1" + " + 1" * 200000 + "\n"
    )
    (seeded / "python" / "pkg" / "other.py").write_text(UNTYPED)

    proc = _hook(seeded, "check")

    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/other.py:1: [type-annotations]" in proc.stderr
    assert "held until they parse: python/pkg/chain.py" in proc.stderr


def test_a_held_file_with_a_space_in_its_name_is_checked_once_it_parses(
    seeded: Path,
) -> None:
    """git ends a `+++` header for such a path with a tab."""
    module = seeded / "python" / "pkg" / "sp ace.py"
    module.write_text("def f(a):\n")
    held = _hook(seeded, "check")
    with module.open("a") as f:
        f.write("    return a\n")

    proc = _hook(seeded, "check")

    assert "held until they parse: python/pkg/sp ace.py" in held.stderr
    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/sp ace.py:1: [type-annotations]" in proc.stderr


def test_the_clean_count_leaves_out_held_lines(seeded: Path) -> None:
    (seeded / "python" / "pkg" / "partial.py").write_text("def f(a):\n")
    (seeded / "python" / "pkg" / "ok.py").write_text(TYPED)

    proc = _hook(seeded, "check")

    assert proc.returncode == 0, proc.stderr
    assert f"clean ({len(TYPED.splitlines())} new lines)" in proc.stderr


def test_a_long_checker_error_is_marked_as_cut(seeded: Path, tmp_path: Path) -> None:
    fake = tmp_path / "fake-bin"
    fake.mkdir()
    checker = fake / "xorq-check-style"
    checker.write_text(f"#!/bin/sh\necho {'E' * 400} >&2\nexit 3\n")
    checker.chmod(0o755)
    tools = {Path(shutil.which(tool) or tool).parent for tool in ("git", "env")}
    (seeded / "python" / "pkg" / "new.py").write_text(UNTYPED)

    proc = _hook(seeded, "check", path=":".join(map(str, [fake, *tools])))

    assert proc.returncode == 0, proc.stderr
    assert f"checker failed: {'E' * 300}..., skipped" in proc.stderr


def test_an_absorb_after_a_checker_failure_keeps_a_held_files_lines(
    seeded: Path, tmp_path: Path
) -> None:
    """A check that exits without saving must not let an absorb save its index."""
    fake = tmp_path / "fake-bin"
    fake.mkdir()
    checker = fake / "xorq-check-style"
    checker.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    checker.chmod(0o755)
    tools = {Path(shutil.which(tool) or tool).parent for tool in ("git", "env")}
    module = seeded / "python" / "pkg" / "h.py"
    module.write_text("def f(a):\n")
    assert "held until they parse: python/pkg/h.py" in _hook(seeded, "check").stderr
    (seeded / "python" / "pkg" / "new.py").write_text(TYPED)
    failed = _hook(seeded, "check", path=":".join(map(str, [fake, *tools])))
    other = seeded / "python" / "pkg" / "o.py"
    other.write_text(TYPED)
    assert _hook(seeded, "absorb", file_path=other).returncode == 0
    with module.open("a") as f:
        f.write("    return a\n")

    proc = _hook(seeded, "check")

    assert "checker failed: boom" in failed.stderr
    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/h.py:1: [type-annotations]" in proc.stderr


def test_a_new_unparsed_file_is_held_in_a_sha256_repository(tmp_path: Path) -> None:
    """The null id that removes a held file's entry is 64 hex digits there."""
    root = tmp_path / "repo"
    (root / "python" / "pkg").mkdir(parents=True)
    (root / "python" / "pkg" / "base.py").write_text(TYPED)
    _git(root, "init", "-q", "--object-format=sha256", "-b", "main")
    _commit(root, "base")
    assert "snapshot seeded" in _hook(root, "check").stderr
    module = root / "python" / "pkg" / "a.py"
    module.write_text("def f(a):\n")
    held = _hook(root, "check")
    with module.open("a") as f:
        f.write("    return a\n")

    proc = _hook(root, "check")

    assert "held until they parse: python/pkg/a.py" in held.stderr
    assert proc.returncode == 2, proc.stderr
    assert "python/pkg/a.py:1: [type-annotations]" in proc.stderr


def test_an_unborn_sha256_repository_is_checked(tmp_path: Path) -> None:
    """Before the first commit, lines compare with SHA-256's own empty tree."""
    root = tmp_path / "repo"
    (root / "python").mkdir(parents=True)
    _git(root, "init", "-q", "--object-format=sha256", "-b", "main")
    (root / "python" / "a.py").write_text(TYPED)
    assert "snapshot seeded" in _hook(root, "check").stderr
    (root / "python" / "b.py").write_text(UNTYPED)

    proc = _hook(root, "check")

    assert proc.returncode == 2, proc.stderr
    assert "python/b.py:1: [type-annotations]" in proc.stderr
