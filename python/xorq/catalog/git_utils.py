from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from git import IndexFile, Repo
from toolz import curry

from xorq.catalog.constants import DEFAULT_REMOTE


@contextmanager
@curry
def commit_context(repo: Repo, message: str) -> Iterator[IndexFile]:
    """Commit whatever the wrapped body stages against *repo*'s index.

    The single commit primitive for the catalog (``CatalogBackend.commit_context``
    delegates here, and the root/submodule wiring calls it directly). An empty
    commit is skipped, since a no-op mutation would otherwise leave an empty
    commit in the catalog history. Every git-tracked catalog mutation funnels
    through ``repo.index.add``/``remove`` (see the backend ``stage``/
    ``stage_content``/``stage_unlink`` methods), so ``index.diff(HEAD)``
    faithfully reflects whether anything changed.

    When the body raises, the index is put back as it was before the body
    (whatever was staged then stays staged) and each path the body staged is
    restored in the working tree, or removed if the body created it, so a
    failed write leaves nothing for the next commit to absorb.
    """
    before = repo.index.write_tree().hexsha
    try:
        yield repo.index
    except BaseException:
        _restore_staged_paths(repo, before)
        raise
    if not repo.head.is_valid() or repo.index.diff(repo.head.commit):
        repo.index.commit(message)


def _restore_staged_paths(repo: Repo, tree: str) -> None:
    staged = repo.git.diff("--cached", "--name-only", "--no-renames", "-z", tree).split(
        "\0"
    )
    staged = [path for path in staged if path]
    repo.git.read_tree(tree)
    if not staged:
        return
    in_tree = set(
        repo.git.ls_tree("-r", "--name-only", "-z", tree, "--", *staged).split("\0")
    )
    restore = [path for path in staged if path in in_tree]
    if restore:
        repo.git.checkout(tree, "--", *restore)
    for path in staged:
        if path not in in_tree:
            created = Path(repo.working_dir, path)
            if created.is_symlink() or created.exists():
                created.unlink()


def add_as_submodule(repo, subrepo, remote=DEFAULT_REMOTE):
    strpath = "./" + str(Path(subrepo.working_dir).relative_to(repo.working_dir))
    match subrepo.remotes:
        case ():
            # local
            url = strpath
        case remotes if remote in remotes:
            (url, *rest) = subrepo.remote(remote).urls
            if rest:
                raise ValueError(
                    f"remote {remote!r} has multiple URLs: {list(subrepo.remote(remote).urls)}"
                )
        case _:
            raise ValueError(f"no remote named {remote!r} found in subrepo")
    repo.git.submodule("add", url, strpath)
