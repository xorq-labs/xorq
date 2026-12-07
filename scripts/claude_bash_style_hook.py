"""Claude Code hook: style-check the Python lines a Bash tool call wrote.

Kind: hook (see scripts/README.md). Invoked by .claude/settings.json with the
hook's JSON on stdin:

    python3 scripts/claude_bash_style_hook.py check    after a Bash call
    python3 scripts/claude_bash_style_hook.py absorb   after an Edit or Write call

The Edit|Write hook in .claude/settings.json sees only what those two tools
write. A file written by a heredoc, sed or a generator script never reaches it,
and the changed-lines gate (check-style-diff.sh) ratchets away the rules that
only that hook enforces on new code. This hook covers the Bash path.

After every tool call it snapshots the work tree's .py files as a git tree, built
in a private index and object store under the temp directory so the repository's
own index and objects are never written. `check` reports a line only if it is
both new since the previous snapshot and uncommitted relative to HEAD (renames
detected). The first excludes lines an earlier call already answered for; the
second excludes lines that came from git rather than from the call: a stash, a
restore, a move, a pull or a cherry-pick. `absorb` moves the snapshot forward
unchecked, because the Edit|Write hook has checked those lines.

Wire `check` to both PostToolUse and PostToolUseFailure: a Bash call that exits
non-zero fires only the latter. Claude Code records an exit-0 hook's stderr in
the transcript without showing it to the model; exit 2 blocks and is shown.

It never fails loudly. Findings exit 2 and are reported once; every other
outcome, an internal error included, exits 0 with one line on stderr.

Limits:
- The first call of a session in a work tree seeds the snapshot and checks
  nothing.
- Lines a call writes and commits in the same call are committed, so they are
  not checked here.
- A run_in_background call fires the hook at launch; its writes are checked at
  the next call.
- Changes made between two calls by anything else (another session, a person,
  a stash pop of uncommitted work) count as the second call's.
- Only the work tree containing the hook input's cwd is snapshotted.
- A merge, rebase, cherry-pick or revert in progress is not checked.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NoReturn


PATHSPEC = ":(glob)**/*.py"
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
IN_PROGRESS = (
    "MERGE_HEAD",
    "CHERRY_PICK_HEAD",
    "REVERT_HEAD",
    "rebase-merge",
    "rebase-apply",
)
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]+$")
HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
MAX_SHOWN = 30
STALE_SECONDS = 7 * 24 * 3600
LOCK_SECONDS = 10


def _note(mode: str, message: str) -> NoReturn:
    sys.stderr.write(f"xorq style hook (bash {mode}): {message}\n")
    raise SystemExit(0)


def _git(
    args: list[str], *, cwd: Path, private: Path | None = None, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run git; with `private`, against the snapshot's own index and object store.

    The variables go through `env` so this process's environment is left alone.
    """
    prefix: list[str] = []
    if private is not None:
        prefix = [
            "env",
            f"GIT_INDEX_FILE={private / 'index'}",
            f"GIT_OBJECT_DIRECTORY={private / 'objects'}",
        ]
    return subprocess.run(
        [
            *prefix,
            "git",
            "-c",
            "core.splitIndex=false",
            "-c",
            "core.quotepath=false",
            *args,
        ],
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )


def _unquote(path: str) -> str:
    """Undo git's C-style quoting of a path with unusual characters."""
    if not (path.startswith('"') and path.endswith('"')):
        return path
    raw = path[1:-1].encode("latin-1", "backslashreplace").decode("unicode_escape")
    return raw.encode("latin-1").decode("utf-8", "replace")


def _added_lines(diff: str) -> dict[str, set[int]]:
    """New-side line numbers of every added line, by path, from a unified diff."""
    added: dict[str, set[int]] = {}
    path: str | None = None
    old_left = new_left = line = 0
    for raw in diff.splitlines():
        if old_left > 0 or new_left > 0:
            if raw.startswith("+"):
                if path is not None:
                    added.setdefault(path, set()).add(line)
                line += 1
                new_left -= 1
            elif raw.startswith("-"):
                old_left -= 1
            elif raw.startswith(" ") or raw == "":
                line += 1
                old_left -= 1
                new_left -= 1
            continue
        if raw.startswith("+++ "):
            target = _unquote(raw[4:])
            path = None if target == "/dev/null" else target.removeprefix("b/")
        elif match := HUNK_RE.match(raw):
            old_left = int(match.group(1) or "1")
            line = int(match.group(2))
            new_left = int(match.group(3) or "1")
    return added


def _diff(
    old: str, new: str, *, cwd: Path, private: Path, renames: bool
) -> dict[str, set[int]]:
    proc = _git(
        [
            "diff",
            "--no-ext-diff",
            "--no-color",
            "-M" if renames else "--no-renames",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            old,
            new,
            "--",
            PATHSPEC,
        ],
        cwd=cwd,
        private=private,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff failed: {proc.stderr.strip()[:200]}")
    return _added_lines(proc.stdout)


def _snapshot(top: Path, state: Path) -> str | None:
    """Write the work tree's .py files as a tree; None if git cannot.

    The private index starts from HEAD, never from a copy of the real index, so
    no conflict stage or split-index state can carry over into it.
    """
    index = state / "index"
    if not index.exists():
        head = _git(["rev-parse", "-q", "--verify", "HEAD"], cwd=top)
        seed = (
            ["read-tree", "HEAD"] if head.returncode == 0 else ["read-tree", "--empty"]
        )
        if _git(seed, cwd=top, private=state).returncode != 0:
            return None
    if _git(["add", "-A", "--", PATHSPEC], cwd=top, private=state).returncode != 0:
        return None
    tree = _git(["write-tree"], cwd=top, private=state)
    return tree.stdout.strip() if tree.returncode == 0 else None


def _prune_stale(base: Path, keep: Path) -> None:
    """Drop session directories untouched for a week; they are only caches."""
    now = time.time()
    for session in base.iterdir() if base.is_dir() else ():
        if session != keep and now - session.stat().st_mtime > STALE_SECONDS:
            shutil.rmtree(session, ignore_errors=True)


def _lock(state: Path, mode: str) -> int:
    """Serialize hooks that parallel tool calls run concurrently."""
    fd = os.open(state / "lock", os.O_CREAT | os.O_RDWR, 0o600)
    deadline = time.monotonic() + LOCK_SECONDS
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() > deadline:
                _note(mode, "snapshot lock busy, skipped")
            time.sleep(0.05)


def _synthetic_diff(lines: dict[str, set[int]]) -> str:
    """A diff the checker reads as 'these lines changed', with plain paths.

    The checker takes only paths and new-side line numbers from a diff, and
    cannot read the quoted path git writes for an unusual filename.
    """
    parts = []
    for path, numbers in sorted(lines.items()):
        parts.append(f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n")
        parts.extend(f"@@ -0,0 +{n},1 @@\n+\n" for n in sorted(numbers))
    return "".join(parts)


def _check(mode: str, payload: dict[str, object]) -> int:
    session = str(payload.get("session_id") or "")
    if not SESSION_RE.match(session):
        _note(mode, "no usable session_id in hook input, skipped")
    cwd = payload.get("cwd")
    if not isinstance(cwd, str) or not Path(cwd).is_dir():
        _note(mode, "no usable cwd in hook input, skipped")

    found = _git(["rev-parse", "--show-toplevel"], cwd=Path(cwd))
    if found.returncode != 0:
        _note(mode, "not in a git work tree, skipped")
    top = Path(found.stdout.strip())
    git_dir = Path(_git(["rev-parse", "--absolute-git-dir"], cwd=top).stdout.strip())
    objects = _git(
        ["rev-parse", "--path-format=absolute", "--git-path", "objects"], cwd=top
    )

    base = Path(tempfile.gettempdir()) / f"xorq-style-hook-{os.getuid()}"
    key = hashlib.sha1(str(top).encode()).hexdigest()[:16]
    state = base / session / key
    # The private store reaches the repository's objects through its own
    # alternates file, so HEAD and every committed blob resolve from it.
    (state / "objects" / "info").mkdir(parents=True, exist_ok=True)
    (state / "objects" / "info" / "alternates").write_text(
        objects.stdout.strip() + "\n"
    )
    _lock(state, mode)

    tree = _snapshot(top, state)
    if tree is None:
        # A stale private index (conflict stages, blobs pruned by gc) is the
        # usual cause: rebuild it from HEAD once rather than stay dead.
        (state / "index").unlink(missing_ok=True)
        tree = _snapshot(top, state)
        if tree is None:
            _note(mode, "snapshot failed twice, skipped")
    last = state / "last"
    previous = last.read_text().strip() if last.exists() else ""
    if (
        previous
        and _git(
            ["cat-file", "-e", f"{previous}^{{tree}}"], cwd=top, private=state
        ).returncode
    ):
        # A snapshot this store can no longer read (a recreated repository at the
        # same path): start over rather than diff against nothing.
        previous = ""
    last.with_suffix(".tmp").write_text(tree + "\n")
    last.with_suffix(".tmp").replace(last)

    if mode == "absorb":
        return 0
    if not previous:
        _prune_stale(base, base / session)
        _note(mode, "first call in this work tree: snapshot seeded, nothing checked")
    for marker in IN_PROGRESS:
        if (git_dir / marker).exists():
            _note(mode, f"{marker} present, not checked")

    head = _git(["rev-parse", "-q", "--verify", "HEAD"], cwd=top)
    committed = head.stdout.strip() if head.returncode == 0 else EMPTY_TREE
    new = _diff(previous, tree, cwd=top, private=state, renames=False)
    uncommitted = _diff(committed, tree, cwd=top, private=state, renames=True)
    lines = {
        path: numbers & uncommitted[path]
        for path, numbers in new.items()
        if numbers & uncommitted.get(path, set())
    }
    if not lines:
        _note(mode, "clean (no new uncommitted Python lines)")

    checked = subprocess.run(
        ["xorq-check-style", "--diff", "--json"],
        cwd=top,
        input=_synthetic_diff(lines),
        capture_output=True,
        text=True,
        check=False,
    )
    if checked.returncode == 0:
        _note(mode, f"clean ({sum(map(len, lines.values()))} new lines)")
    try:
        findings = json.loads(checked.stdout)
    except ValueError:
        _note(mode, f"checker failed: {checked.stderr.strip()[:200]}, skipped")
    shown = "".join(
        f"{v['filepath']}:{v['line']}: [{v['rule']}] {v['message']}\n"
        for v in findings[:MAX_SHOWN]
    )
    more = (
        f"... and {len(findings) - MAX_SHOWN} more\n"
        if len(findings) > MAX_SHOWN
        else ""
    )
    sys.stderr.write(
        f"xorq-check-style: {len(findings)} finding(s) in Python lines this Bash call wrote.\n"
        "Files written through Bash bypass the Edit|Write style hook; "
        "fix these now, they are reported once.\n" + shown + more
    )
    return 2


def main(argv: list[str]) -> int:
    mode = argv[1] if len(argv) > 1 else ""
    if mode not in ("check", "absorb"):
        _note(mode or "?", "unknown mode, skipped")
    if shutil.which("xorq-check-style") is None:
        _note(mode, "xorq-check-style not on PATH, skipped")
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        _note(mode, "hook input is not JSON, skipped")
    if not isinstance(payload, dict):
        _note(mode, "hook input is not an object, skipped")
    try:
        return _check(mode, payload)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 -- a hook must not fail loudly
        _note(mode, f"internal error ({type(e).__name__}: {e}), skipped")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
