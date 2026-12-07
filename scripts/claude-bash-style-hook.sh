#!/usr/bin/env bash
# Claude Code hook: style-check the Python lines a Bash tool call changed.
#
# The Edit|Write hook in .claude/settings.json sees only what those two tools
# write. A file written by a heredoc, sed or a generator script never reaches
# it, and the changed-lines gate (check-style-diff.sh) ratchets away the rules
# that only that hook enforces on new code. This hook closes the Bash path: it
# snapshots the repository's .py files after each tool call and checks the
# lines that differ from the previous snapshot.
#
# Usage, from .claude/settings.json (hook JSON on stdin):
#   claude-bash-style-hook.sh check    after a Bash call. Wire it to both
#                                      PostToolUse and PostToolUseFailure: a
#                                      Bash call that exits non-zero fires only
#                                      the latter.
#   claude-bash-style-hook.sh absorb   after an Edit or Write call: move the
#                                      snapshot forward unchecked, since the
#                                      Edit|Write hook has checked those lines.
#
# It never fails loudly. Every path that cannot check exits 0 with one line on
# stderr, which Claude Code records in the transcript and does not show the
# model. Only findings exit 2, which the model sees; they are reported once.
#
# Snapshots are git trees built in a private index and object store under
# $TMPDIR, keyed by session and work tree, so the repository's own index and
# .git/objects are never written.
#
# Limits:
# - The first call of a session seeds the snapshot and checks nothing.
# - A run_in_background call fires the hook at launch, so what it writes is
#   checked at the next call.
# - Changes made between two calls by anything else (another session, a
#   person, a stash pop) count as the second call's.
# - Only the work tree containing the hook input's cwd is snapshotted.
# - HEAD moving other than by one ordinary commit (checkout, merge, rebase,
#   reset, amend), or a merge/rebase/cherry-pick in progress, reseeds the
#   snapshot without checking, so other people's lines are not reported.
set -uo pipefail

mode=${1:-}
note() {
    printf 'xorq style hook (bash %s): %s\n' "$mode" "$1" >&2
    exit 0
}

case $mode in
check | absorb) ;;
*) note "unknown mode, skipped" ;;
esac
command -v xorq-check-style >/dev/null 2>&1 || note "xorq-check-style not on PATH, skipped"
command -v python3 >/dev/null 2>&1 || note "python3 not on PATH, skipped"

mapfile -t fields < <(python3 -I -c '
import json, sys
d = json.load(sys.stdin)
print(d.get("session_id") or "")
print(d.get("cwd") or "")
' 2>/dev/null)
session=${fields[0]:-}
cwd=${fields[1]:-}
[[ $session =~ ^[A-Za-z0-9_-]+$ ]] || note "no usable session_id in hook input, skipped"
[ -n "$cwd" ] || note "no cwd in hook input, skipped"

top=$(git -C "$cwd" rev-parse --show-toplevel 2>/dev/null) || note "not in a git work tree, skipped"
cd "$top" || note "cannot enter $top, skipped"
git_dir=$(git rev-parse --absolute-git-dir) || note "no git dir, skipped"
common_objects=$(git rev-parse --path-format=absolute --git-path objects) || note "no object dir, skipped"
real_index=$(git rev-parse --path-format=absolute --git-path index) || note "no index path, skipped"

key=$(printf '%s' "$top" | git hash-object --stdin) || note "cannot key $top, skipped"
state="${TMPDIR:-/tmp}/xorq-style-hook/$session/${key:0:16}"
mkdir -p "$state/objects" || note "cannot create $state, skipped"

# Parallel tool calls run their hooks concurrently; serialize on the snapshot.
if command -v flock >/dev/null 2>&1; then
    exec 9>"$state/lock" || note "cannot open lock, skipped"
    flock -w 10 9 || note "snapshot lock busy, skipped"
fi

export GIT_OBJECT_DIRECTORY="$state/objects"
export GIT_ALTERNATE_OBJECT_DIRECTORIES="$common_objects"
pathspec=(':(glob)**/*.py')

# Seeding from the real index lets `git add` reuse its stat cache: only files
# that differ from it get hashed.
[ -f "$state/index" ] || cp "$real_index" "$state/index" 2>/dev/null
GIT_INDEX_FILE="$state/index" git add -A -- "${pathspec[@]}" >/dev/null 2>&1 ||
    note "snapshot failed, skipped"
tree=$(GIT_INDEX_FILE="$state/index" git write-tree 2>/dev/null) || note "snapshot failed, skipped"
head=$(git rev-parse -q --verify HEAD 2>/dev/null || echo none)

prev_tree=
prev_head=
if [ -f "$state/last" ]; then
    { read -r prev_tree && read -r prev_head; } <"$state/last"
fi
if ! { printf '%s\n%s\n' "$tree" "$head" >"$state/last.tmp" && mv "$state/last.tmp" "$state/last"; }; then
    note "cannot save snapshot, skipped"
fi

[ "$mode" = check ] || exit 0
[ -n "$prev_tree" ] || note "first call in this work tree: snapshot seeded, nothing checked"

for marker in MERGE_HEAD CHERRY_PICK_HEAD REVERT_HEAD rebase-merge rebase-apply; do
    [ -e "$git_dir/$marker" ] && note "$marker present: snapshot reseeded, not checked"
done
if [ "$head" != "$prev_head" ]; then
    parent=$(git rev-parse -q --verify "$head^1" 2>/dev/null)
    second=$(git rev-parse -q --verify "$head^2" 2>/dev/null)
    [ "$parent" = "$prev_head" ] && [ -z "$second" ] ||
        note "HEAD moved ${prev_head:0:12} -> ${head:0:12} other than by one commit: snapshot reseeded, not checked"
fi

diff=$(git -c core.quotepath=false diff --no-ext-diff --no-color --no-renames \
    --src-prefix=a/ --dst-prefix=b/ "$prev_tree" "$tree" -- "${pathspec[@]}") ||
    note "diff failed, skipped"
[ -n "$diff" ] || note "clean (no Python changes)"

report=$(printf '%s\n' "$diff" | xorq-check-style --diff --json 2>"$state/checker.err")
case $? in
0) note "clean" ;;
2) ;;
*) note "checker failed: $(head -c 200 "$state/checker.err"), skipped" ;;
esac
lines=$(printf '%s' "$report" | python3 -I -c '
import json, sys
found = json.load(sys.stdin)
print(len(found))
for v in found[:30]:
    print("%s:%s: [%s] %s" % (v["filepath"], v["line"], v["rule"], v["message"]))
' 2>/dev/null) || note "could not read the checker's findings, skipped"

count=${lines%%$'\n'*}
{
    echo "xorq-check-style: $count finding(s) in Python lines this Bash call changed."
    echo "Files written through Bash bypass the Edit|Write style hook; fix these now, they are reported once."
    printf '%s\n' "${lines#*$'\n'}"
    [ "$count" -le 30 ] || echo "... and $((count - 30)) more"
} >&2
exit 2
