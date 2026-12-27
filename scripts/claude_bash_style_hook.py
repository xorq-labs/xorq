"""Claude Code hook: style-check the Python lines a Bash tool call wrote.

Kind: hook (see scripts/README.md). Invoked by .claude/settings.json with the
hook's JSON on stdin:

    python3 scripts/claude_bash_style_hook.py check    after a Bash call
    python3 scripts/claude_bash_style_hook.py absorb   after an Edit or Write call

The Edit|Write hook in .claude/settings.json sees only what those two tools
write. A file written by a heredoc, sed or a generator script never reaches it,
and the changed-lines gate (check-style-diff.sh) ratchets away the rules that
only that hook enforces on new code. This hook covers the Bash path.

It keeps a snapshot of the work tree's .py files as a git tree, built in a
private index and object store under the temp directory so the repository's own
index and objects are never written. `check` reports a line only if it is both
new since the previous snapshot and uncommitted relative to HEAD (renames
detected): the first excludes lines an earlier call answered for, the second
lines that arrived by commit (a pull, a cherry-pick, a stash or restore back to
HEAD, a move). `absorb` moves the snapshot of the edited file's own work tree
forward for that one file, since the Edit|Write hook has checked it; it never
seeds a work tree that has no snapshot yet.

Wire `check` to both PostToolUse and PostToolUseFailure: a Bash call that exits
non-zero fires only the latter. Claude Code records an exit-0 hook's stderr in
the transcript without showing it to the model; exit 2 blocks and is shown.

It never fails loudly. Findings exit 2 and are reported once. A file that does
not parse, or is not UTF-8 (the checker reads UTF-8 only), is held rather than
reported: it may be half-written, and its parse error may sit on a line the
call did not write. Holding it leaves its entry in the snapshot where it was,
so the lines written to it since are checked at the first call after it parses,
and anything else that moves the snapshot answers for them as for any other
file: an Edit or Write to it, a skipped git call, a merge, rebase, cherry-pick
or revert in progress, a call adding more than MAX_FILES files, a reseed, its
deletion. A hold that git refuses is reported as "could not hold, not checked",
and the snapshot moves past that file's lines. Every other outcome, an internal
error included, exits 0. Every `check` that exits 0 writes one line on stderr.
An `absorb` writes one only when it cannot run (hook input that is not a JSON
object or lacks a usable session_id or cwd, no checker, a non-POSIX system, no
git work tree, an unsafe private directory, a busy lock, an internal error); it
skips silently an input naming no .py file, a file whose directory is gone, a
tree with no snapshot yet, a saved snapshot git cannot read back, and a file
git will not add.

Limits:
- The first call of a session in a work tree seeds the snapshot and checks
  nothing.
- A call whose command text names a git subcommand that writes the work tree
  (`git checkout`, `git stash`, ..., anywhere: in a loop, after `timeout`,
  inside `bash -c`, even in a heredoc) is not checked: its lines may be another
  branch's. Neither is anything else that call wrote. That holds when the text
  only mentions the subcommand, in a grep pattern or a commit message. Not
  recognized: git run from inside a script or alias, which the command text
  does not show; a quoted `"git"`; a `-c` value with a quoted space
  (`-c user.name='A B'`); a `-C` path with an escaped space; and `git show` or
  `git archive` output redirected or piped into the tree.
- A call that adds more than MAX_FILES .py files is not checked: that is
  generated or third-party code, not something to fix line by line.
- Lines a call writes and commits in the same call are not checked.
- An Edit or Write to a file absorbs the whole file, so lines a Bash call wrote
  to that same file and that are still waiting to be checked are absorbed too.
- A plain `mv` of an uncommitted file reports its lines again.
- A run_in_background call fires the hook at launch; its writes are checked at
  the next Bash call.
- Changes made between two calls by anything else (another session, a person)
  count as the next Bash call's.
- A Bash call is checked in the work tree containing the hook input's cwd only.
  An Edit or Write is absorbed into its own file's work tree, and only if that
  tree already has a snapshot.
- A file that never parses is never checked.
- A merge, rebase, cherry-pick or revert in progress is not checked.
- A file name containing a tab or a newline cannot be passed to the checker.
- Needs Python 3.7 or later; on a system without fcntl it skips.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NoReturn


try:
    import fcntl
except ImportError:  # Windows
    fcntl = None


PATHSPEC = ":(glob)**/*.py"
IN_PROGRESS = (
    "MERGE_HEAD",
    "CHERRY_PICK_HEAD",
    "REVERT_HEAD",
    "rebase-merge",
    "rebase-apply",
)
# A git subcommand that can write another branch's lines into the work tree
# without committing them, found anywhere in the command text: after `if`, `do`,
# `timeout`, a quote or a path, with quoted option values. Matched loosely on
# purpose: a false match only skips a check, a miss blames the call for lines
# git wrote. A git call made from inside a script is not seen. Backtracking is
# quadratic on text like `git --a git --a ...` repeated thousands of times
# (about 3 s at 4000 repeats); accepted, since no real command looks like that.
_ARG = r"(?:\"[^\"]*\"|'[^']*'|\S+)"
GIT_TREE_WRITER_RE = re.compile(
    r"(?<![\w.-])git\b"
    rf"(?:\s+(?:-[Cc]\s+{_ARG}|--[\w-]+(?:={_ARG}|\s+(?!-){_ARG})?|-\w+))*"
    r"\s+(checkout|switch|restore|merge|cherry-pick|revert|rebase|pull|stash"
    r"|apply|am|reset|read-tree|checkout-index)\b"
)
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]+$")
HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
# git's C-style escapes, by the character after the backslash.
ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13}
MAX_SHOWN = 30
MAX_FILES = 50
STALE_SECONDS = 7 * 24 * 3600
LOCK_SECONDS = 10


def _note(mode: str, message: str) -> NoReturn:
    sys.stderr.write(f"xorq style hook (bash {mode}): {message}\n")
    raise SystemExit(0)


def _git(
    args: list[str],
    *,
    cwd: Path,
    private: Path | None = None,
    stdin: str | None = None,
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
        [*prefix, "git", "-c", "core.splitIndex=false", *args],
        cwd=cwd,
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
    )


def _unquote(path: str) -> str:
    """Undo git's C-style quoting, which it applies to any non-ASCII name."""
    if len(path) < 2 or path[0] != '"' or path[-1] != '"':
        return path
    body = path[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        if body[i] != "\\":
            out += body[i].encode()
            i += 1
        elif body[i + 1 : i + 2].isdigit():
            out.append(int(body[i + 1 : i + 4], 8))
            i += 4
        else:
            escaped = body[i + 1 : i + 2]
            out.append(ESCAPES.get(escaped, ord(escaped or "\\")))
            i += 2
    return out.decode("utf-8", "surrogateescape")


def _added_lines(diff: str) -> dict[str, set[int]]:
    """New-side line numbers of every added line, by path, from a unified diff."""
    added: dict[str, set[int]] = {}
    path: str | None = None
    old_left = new_left = line = 0
    # Not splitlines(): it also splits on form feeds and other separators that
    # can sit inside a line of source, which would shift every later number.
    for raw in diff.split("\n"):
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
            # git ends the header with a tab when the path has a space in it.
            target = _unquote(raw[4:].rstrip("\t"))
            path = None if target == "/dev/null" else target[2:]
            continue
        match = HUNK_RE.match(raw)
        if match:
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


def _snapshot(top: Path, state: Path, paths: list[str]) -> str | None:
    """Write the named paths' current state into the snapshot tree; None if git cannot.

    The private index starts from HEAD, never from a copy of the real index, so
    no conflict stage or split-index state can carry over into it.
    """
    if not (state / "index").exists():
        head = _git(["rev-parse", "-q", "--verify", "HEAD"], cwd=top)
        seed = ["read-tree", "HEAD" if head.returncode == 0 else "--empty"]
        if _git(seed, cwd=top, private=state).returncode != 0:
            return None
    added = _git(["add", "-A", "--", *paths], cwd=top, private=state)
    # A tree with no .py file at all matches nothing, which git calls an error.
    if added.returncode != 0 and "did not match any files" not in added.stderr:
        return None
    tree = _git(["write-tree"], cwd=top, private=state)
    return tree.stdout.strip() if tree.returncode == 0 else None


def _snapshot_or_rebuild(top: Path, state: Path, paths: list[str]) -> str | None:
    tree = _snapshot(top, state, paths)
    if tree is None:
        # A stale private index (conflict stages, blobs pruned by gc) is the
        # usual cause: rebuild it from HEAD once rather than stay dead.
        try:
            (state / "index").unlink()
        except FileNotFoundError:
            pass
        tree = _snapshot(top, state, [PATHSPEC])
    return tree


def _private_base(mode: str) -> Path:
    """The per-user directory holding every snapshot, private to its owner.

    Snapshots are copies of uncommitted source, so a directory another user can
    read, or one they created first, is refused rather than used.
    """
    base = Path(tempfile.gettempdir()) / f"xorq-style-hook-{os.getuid()}"
    try:
        base.mkdir(mode=0o700)
    except FileExistsError:
        pass
    info = base.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        _note(mode, f"{base} is not a private directory of this user, skipped")
    return base


def _prune_stale(base: Path, keep: Path) -> None:
    """Drop session directories untouched for a week; they are only caches."""
    now = time.time()
    for session in base.iterdir():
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


def _hold_back(top: Path, state: Path, previous: str, paths: set[str]) -> str | None:
    """The snapshot with `paths` put back as `previous` had them; None if git cannot.

    A path `previous` lacks is removed, so all of that file's lines stay new.
    """
    listed = _git(
        ["--literal-pathspecs", "ls-tree", "-r", "-z", previous, "--", *sorted(paths)],
        cwd=top,
        private=state,
    )
    if listed.returncode != 0:
        return None
    entries = {}
    for record in filter(None, listed.stdout.split("\0")):
        meta, path = record.split("\t", 1)
        mode, _, sha = meta.split()
        entries[path] = f"{mode} {sha}"
    # The null id is as long as the repository's hash (40 hex, or 64 for SHA-256).
    removed = "0 " + "0" * len(previous)
    info = "".join(f"{entries.get(path, removed)}\t{path}\0" for path in sorted(paths))
    put = _git(
        ["update-index", "-z", "--index-info"], cwd=top, private=state, stdin=info
    )
    if put.returncode != 0:
        return None
    tree = _git(["write-tree"], cwd=top, private=state)
    return tree.stdout.strip() if tree.returncode == 0 else None


def _save(state: Path, tree: str) -> None:
    tmp = state / "last.tmp"
    tmp.write_text(tree + "\n")
    tmp.replace(state / "last")


def _synthetic_diff(lines: dict[str, set[int]]) -> str:
    """A diff the checker reads as 'these lines changed', with plain paths.

    The checker takes only paths and new-side line numbers from a diff, and
    cannot read the quoted path git writes for an unusual file name.
    """
    parts = []
    for path, numbers in sorted(lines.items()):
        parts.append(f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n")
        parts.extend(f"@@ -0,0 +{n},1 @@\n+\n" for n in sorted(numbers))
    return "".join(parts)


def _edited_file(payload: dict[str, object]) -> Path | None:
    """The .py file an Edit or Write named, if it still exists."""
    tool_input = payload.get("tool_input")
    file_path = tool_input.get("file_path") if isinstance(tool_input, dict) else None
    if not isinstance(file_path, str) or not file_path.endswith(".py"):
        return None
    path = Path(file_path).resolve()
    return path if path.parent.is_dir() else None


def _command(payload: dict[str, object]) -> str:
    tool_input = payload.get("tool_input")
    command = tool_input.get("command") if isinstance(tool_input, dict) else None
    # A backslash-newline continues one shell command onto the next line.
    return command.replace("\\\n", " ") if isinstance(command, str) else ""


def _check(mode: str, payload: dict[str, object]) -> int:
    session = str(payload.get("session_id") or "")
    if not SESSION_RE.match(session):
        _note(mode, "no usable session_id in hook input, skipped")
    cwd = payload.get("cwd")
    if not isinstance(cwd, str) or not Path(cwd).is_dir():
        _note(mode, "no usable cwd in hook input, skipped")
    edited = _edited_file(payload) if mode == "absorb" else None
    if mode == "absorb" and edited is None:
        return 0

    # An edit is absorbed into its own file's work tree, which need not be the
    # session's: a session in one checkout often edits files in another.
    anchor = edited.parent if edited is not None else Path(cwd)
    found = _git(["rev-parse", "--show-toplevel"], cwd=anchor)
    if found.returncode != 0:
        _note(mode, "not in a git work tree, skipped")
    top = Path(found.stdout.strip())
    git_dir = Path(_git(["rev-parse", "--absolute-git-dir"], cwd=top).stdout.strip())
    # Not --path-format=absolute, which needs git 2.31.
    common = _git(["rev-parse", "--git-common-dir"], cwd=top).stdout.strip()
    objects = (top / common).resolve() / "objects"

    base = _private_base(mode)
    key = hashlib.sha1(str(top).encode()).hexdigest()[:16]
    state = base / session / key
    # The private store reaches the repository's objects through its own
    # alternates file, so HEAD and every committed blob resolve from it.
    (state / "objects" / "info").mkdir(parents=True, exist_ok=True)
    (state / "objects" / "info" / "alternates").write_text(f"{objects}\n")
    # Pruning goes by the session directory's age: keep an active one young.
    os.utime(base / session)
    _lock(state, mode)

    last = state / "last"
    previous = last.read_text().strip() if last.exists() else ""

    if edited is not None:
        # Absorbing never seeds: a seed made here would make the next Bash call
        # in that tree answer for everything written there since this edit.
        if not previous:
            return 0
        # No rebuild fallback here: rebuilding snapshots the whole tree, which
        # would absorb every pending change unchecked. A gitignored file fails
        # to add and is simply not absorbed.
        # The private index can run ahead of `last` (a check that exited without
        # saving): start from the saved snapshot so only this file moves. `-m`
        # keeps the cached stat info of entries that match it.
        if _git(["read-tree", "-m", previous], cwd=top, private=state).returncode:
            return 0
        relative = str(edited.relative_to(top.resolve()))
        tree = _snapshot(top, state, [relative])
        if tree is not None:
            _save(state, tree)
        return 0

    tree = _snapshot_or_rebuild(top, state, [PATHSPEC])
    if tree is None:
        _note(mode, "snapshot failed twice, skipped")
    if not previous:
        _save(state, tree)
        _prune_stale(base, base / session)
        _note(mode, "first call in this work tree: snapshot seeded, nothing checked")

    for marker in IN_PROGRESS:
        if (git_dir / marker).exists():
            _save(state, tree)
            _note(mode, f"{marker} present, not checked")
    writer = GIT_TREE_WRITER_RE.search(_command(payload))
    if writer:
        _save(state, tree)
        _note(mode, f"command runs `git {writer.group(1)}`, not checked")

    head = _git(["rev-parse", "-q", "--verify", "HEAD"], cwd=top)
    if head.returncode != 0:
        # An unborn branch compares with the empty tree, whose id depends on the
        # repository's hash (SHA-1 or SHA-256).
        head = _git(["hash-object", "-t", "tree", os.devnull], cwd=top)
    committed = head.stdout.strip()
    try:
        new = _diff(previous, tree, cwd=top, private=state, renames=False)
    except RuntimeError:
        # The previous snapshot names blobs this repository no longer has (it
        # was recreated at the same path): start over rather than stay broken.
        _save(state, tree)
        _note(mode, "previous snapshot unreadable: reseeded, nothing checked")
    uncommitted = _diff(committed, tree, cwd=top, private=state, renames=True)
    lines = {
        path: numbers & uncommitted[path]
        for path, numbers in new.items()
        if numbers & uncommitted.get(path, set())
    }
    if not lines:
        _save(state, tree)
        _note(mode, "clean (no new uncommitted Python lines)")
    if len(lines) > MAX_FILES:
        _save(state, tree)
        _note(mode, f"{len(lines)} files changed in one call, not checked")

    # The checker passes a file it cannot parse, so it would read as clean. Hold
    # such a file instead of reporting it: it may be half-written, and the parse
    # error may sit on a line this call did not write.
    unparsed = {path for path in lines if not _checkable(top / path)}
    parsed = {p: n for p, n in lines.items() if p not in unparsed}
    findings, failed = _run_checker(top, parsed)
    if parsed and len(failed) == len(parsed):
        # The checker itself is broken: keep the snapshot so these lines are
        # checked again at the next call.
        _note(mode, f"checker failed: {failed[sorted(failed)[0]]}, skipped")
    held = _hold_back(top, state, previous, unparsed) if unparsed else tree
    _save(state, held or tree)
    unchecked = f" (could not check: {', '.join(sorted(failed))})" if failed else ""
    if unparsed:
        verdict = "held until they parse" if held else "could not hold, not checked"
        unchecked += f" ({verdict}: {', '.join(sorted(unparsed))})"
    if not findings:
        _note(mode, f"clean ({sum(map(len, parsed.values()))} new lines){unchecked}")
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
        "fix these now, they are reported once.\n" + shown + more + unchecked.strip()
    )
    return 2


def _checkable(path: Path) -> bool:
    """Whether the checker can read the file: UTF-8 and parseable.

    The checker decodes every file as UTF-8 and passes one it cannot decode, so
    a coding declaration that makes the file valid Python does not make it
    checkable: decode as UTF-8 first, then parse.
    """
    try:
        ast.parse(path.read_bytes().decode("utf-8"), filename=str(path))
    # MemoryError and RecursionError: the parser's own stack overflowed.
    except (UnicodeDecodeError, SyntaxError, ValueError, MemoryError, RecursionError):
        return False
    except OSError:
        return True
    return True


def _run_checker(
    top: Path, lines: dict[str, set[int]]
) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Findings for `lines`, and the files the checker failed on with its error.

    One call for all files; if that fails, one call per file, so a file the
    checker chokes on costs only its own lines.
    """
    if not lines:
        return [], {}
    findings, error = _checker(top, lines)
    if error is None:
        return findings, {}
    findings, failed = [], {}
    for path, numbers in lines.items():
        found, error = _checker(top, {path: numbers})
        if error is None:
            findings += found
        else:
            failed[path] = error
    return findings, failed


def _checker(
    top: Path, lines: dict[str, set[int]]
) -> tuple[list[dict[str, object]], str | None]:
    proc = subprocess.run(
        ["xorq-check-style", "--diff", "--json"],
        cwd=top,
        input=_synthetic_diff(lines),
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
    )
    if proc.returncode == 0:
        return [], None
    try:
        found = json.loads(proc.stdout)
    except ValueError:
        error = (proc.stderr.strip().splitlines() or ["no output"])[-1]
        return [], error if len(error) <= 300 else f"{error[:300]}..."
    return found, None


def main(argv: list[str]) -> int:
    mode = argv[1] if len(argv) > 1 else ""
    if mode not in ("check", "absorb"):
        _note(mode or "?", "unknown mode, skipped")
    if fcntl is None or not hasattr(os, "getuid"):
        _note(mode, "not a POSIX system, skipped")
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
