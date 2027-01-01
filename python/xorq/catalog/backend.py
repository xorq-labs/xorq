from __future__ import annotations

import abc
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import Any

from attr import (
    Attribute,
    field,
    frozen,
)
from attr.validators import instance_of
from git import IndexFile, Remote, Repo
from git.exc import GitCommandError

from xorq.catalog.annex import Annex, AnnexError
from xorq.catalog.constants import (
    ANNEX_BRANCH,
    CONTENT_STORE_YAML,
    POINTER_SUFFIX,
    PREFERRED_SUFFIX,
)
from xorq.catalog.content_store import (
    _HOSTED_COMPONENT_MAX_LENGTH,
    _HOSTED_COMPONENT_RE,
    _PRESIGNED_BATCH_SIZE,
    ContentCache,
    ContentIntegrityError,
    ContentSpec,
    ContentStore,
    ContentStoreCapabilityError,
    ContentStoreConfig,
    ContentStoreError,
    PresignedContentStoreConfig,
    atomic_write,
    compute_content_key,
    compute_sha256,
    copy_and_digest,
    hosted_remote_error,
    parse_pointer,
    write_pointer,
)
from xorq.catalog.enums import CatalogInfix
from xorq.catalog.git_utils import commit_context


# Objects are staged on disk before being verified and adopted into the cache,
# so a fetch of N objects must not stage all N at once. Derived from the
# presigned store's own mint batch size rather than co-declared with it: a
# group larger than one mint would cost extra round trips, and a smaller one
# would leave part of each mint unused.
_FETCH_BATCH_SIZE = _PRESIGNED_BATCH_SIZE


def _repo_has_annex_artifacts(repo: Repo) -> bool:
    repo_path = Path(repo.working_dir)
    if (repo_path / ".git" / "annex").is_dir():
        return True
    return any(
        ref.name == ANNEX_BRANCH or ref.name.endswith("/" + ANNEX_BRANCH)
        for ref in repo.refs
    )


def _repo_has_pointer_artifacts(repo: Repo) -> bool:
    repo_path = Path(repo.working_dir)
    if (repo_path / CONTENT_STORE_YAML).exists():
        return True
    entries_dir = repo_path / CatalogInfix.ENTRY
    if entries_dir.is_dir():
        return any(entries_dir.glob(f"*{POINTER_SUFFIX}"))
    return False


class CatalogBackend(abc.ABC):
    """ABC for the storage layer that Catalog delegates to."""

    @property
    @abc.abstractmethod
    def repo(self) -> Repo: ...

    @property
    def repo_path(self) -> Path:
        return Path(self.repo.working_dir)

    @abc.abstractmethod
    def stage(self, path: str | Path) -> None: ...

    @abc.abstractmethod
    def stage_content(
        self, source_path: str | Path, catalog_path: str | Path, *, upload: bool = True
    ) -> None:
        """Stage an archive; with ``upload=False``, make no remote call."""

    @abc.abstractmethod
    def stage_unlink(self, path: str | Path) -> None: ...

    def upload_unpushed_content(self, base: str | None) -> None:  # noqa: B027
        """Upload the content of every entry changed since commit *base*.

        *base* is the commit the remote branch is at, or ``None`` when the
        remote has no branch yet (every entry at HEAD is then unpushed).
        ``Catalog.push`` calls this before the git push, so a pointer never
        reaches the remote ahead of its content.
        """

    def _entry_paths_changed_since(self, base: str | None, suffix: str) -> list[Path]:
        entry_dir = str(CatalogInfix.ENTRY)
        if base is None:
            output = self.repo.git.ls_tree("-r", "--name-only", "HEAD", "--", entry_dir)
        else:
            output = self.repo.git.diff(
                "--name-only", "--diff-filter=AMR", base, "HEAD", "--", entry_dir
            )
        return [
            self.repo_path / relpath
            for relpath in output.splitlines()
            if relpath.endswith(suffix)
        ]

    @contextmanager
    def commit_context(self, message: str) -> Iterator[IndexFile]:
        # Delegates to git_utils.commit_context (skips empty commits) bound to this repo.
        with commit_context(self.repo, message) as index:
            yield index

    @abc.abstractmethod
    def is_content_local(self, path: str | Path) -> bool: ...

    @abc.abstractmethod
    def fetch_content(self, *paths: str | Path) -> None: ...

    def entry_tracked_path(self, catalog_path: str | Path) -> Path:
        """The path tracked in git for a given catalog entry (e.g. .pointer file)."""
        return Path(catalog_path)

    def repo_config_paths(self) -> tuple[str, ...]:
        """Repo-relative paths that assert_consistency should ignore."""
        return ()

    def validate_catalog_component(self, value: str, *, label: str) -> None:
        """Reject path traversal while preserving legacy local naming."""
        if not value or value in {".", ".."} or any(c in value for c in "/\\\0"):
            raise ValueError(f"{label} must be one safe path component")

    def validate_remote_url(self, remote_url: str) -> None:  # noqa: B027
        """Validate a prospective Git remote against backend-specific policy."""

    def validate_remote(self, remote: Remote) -> None:  # noqa: B027
        """Validate the effective URLs used by an existing Git remote."""

    def preflight_content_write(self) -> None:  # noqa: B027
        """Validate backend dependencies before mutating catalog metadata."""


@frozen
class GitBackend(CatalogBackend):
    """Plain-git backend — archives are stored as regular blobs."""

    repo: Repo = field(validator=instance_of(Repo))

    def stage(self, path: str | Path) -> None:
        self.repo.index.add([str(path)])

    def stage_content(
        self, source_path: str | Path, catalog_path: str | Path, *, upload: bool = True
    ) -> None:
        # The archive itself is the git blob: it travels with the push.
        with atomic_write(Path(catalog_path)) as tmp:
            shutil.copy2(source_path, tmp)
        self.stage(catalog_path)

    def stage_unlink(self, path: str | Path) -> None:
        self.repo.index.remove([str(path)])
        Path(path).unlink()

    def is_content_local(self, path: str | Path) -> bool:
        return Path(path).exists()

    def fetch_content(self, *paths: str | Path) -> None:
        pass

    @classmethod
    def from_repo(cls, repo: Repo) -> GitBackend:
        return cls(repo=repo)


@frozen
class GitAnnexBackend(CatalogBackend):
    """Git-annex backend — archives are managed by git-annex with optional special remotes."""

    repo: Repo = field(validator=instance_of(Repo))
    annex: Annex = field(validator=instance_of(Annex))

    def __attrs_post_init__(self) -> None:
        if Path(self.repo.working_dir).absolute() != self.annex.repo_path:
            raise ValueError(
                f"repo working_dir {self.repo.working_dir} does not match "
                f"annex repo_path {self.annex.repo_path}"
            )
        if _repo_has_pointer_artifacts(self.repo):
            raise ValueError(
                f"repo at {self.repo.working_dir} has pointer-backend artifacts "
                f"({CONTENT_STORE_YAML} or {POINTER_SUFFIX} files); "
                f"cannot use the git-annex backend"
            )

    def get_relpath(self, path: str | Path) -> Path:
        return Path(path).relative_to(self.repo_path)

    def stage(self, path: str | Path) -> None:
        self.repo.index.add([str(path)])

    def stage_content(
        self, source_path: str | Path, catalog_path: str | Path, *, upload: bool = True
    ) -> None:
        with atomic_write(Path(catalog_path)) as tmp:
            shutil.copy2(source_path, tmp)
        relpath = self.get_relpath(catalog_path)
        self.annex.add(relpath, copy_to_remote=upload)
        self.repo.index.add([str(catalog_path)])

    def upload_unpushed_content(self, base: str | None) -> None:
        if (remote_name := self.annex.remote_name) is None:
            return
        for path in self._entry_paths_changed_since(base, PREFERRED_SUFFIX):
            # git-annex skips content its location log already places there.
            self.annex.copy(to=remote_name, path=str(self.get_relpath(path)))

    def stage_unlink(self, path: str | Path) -> None:
        self.repo.index.remove([str(path)])
        Path(path).unlink()

    def is_content_local(self, path: str | Path) -> bool:
        p = Path(path)
        return p.exists() and not (p.is_symlink() and not p.resolve().exists())

    def _has_any_remote(self) -> bool:
        if self.annex.remote_name is not None:
            return True
        return bool(self.repo.remotes)

    def fetch_content(self, *paths: str | Path) -> None:
        if not self._has_any_remote():
            missing = [p for p in paths if not self.is_content_local(p)]
            if missing:
                raise AnnexError(
                    f"Content not local and no remote configured: {missing}"
                )
            return
        relpaths = [self.get_relpath(p) for p in paths]
        self.annex.get(*relpaths)

    @classmethod
    def from_repo(cls, repo: Repo, env: Any = None) -> GitAnnexBackend:
        annex = Annex.from_repo_path(repo.working_dir, env=env)
        return cls(repo=repo, annex=annex)


def _validate_content_cache(instance: Any, attribute: Attribute, value: Any) -> None:
    if not isinstance(value, ContentCache):
        raise TypeError(
            f"'{attribute.name}' must be a ContentCache "
            f"(got {value!r} that is a {type(value)!r})"
        )


@frozen
class GitPointerBackend(CatalogBackend):
    """Pointer-file backend — archives are stored in an external content store.

    attrs @frozen uses a custom __setattr__ that does not prevent
    cached_property descriptors from writing to the instance __dict__,
    so the lazy properties below work correctly on frozen classes.
    """

    repo: Repo = field(validator=instance_of(Repo))
    cache: ContentCache = field(validator=_validate_content_cache)

    def __attrs_post_init__(self) -> None:
        if _repo_has_annex_artifacts(self.repo):
            raise ValueError(
                f"repo at {self.repo.working_dir} has git-annex artifacts; "
                f"cannot use the pointer backend"
            )

    @cached_property
    def _config(self) -> ContentStoreConfig:
        return ContentStoreConfig.from_yaml(
            Path(self.repo.working_dir) / CONTENT_STORE_YAML
        )

    @cached_property
    def _content_store(self) -> ContentStore:
        # Keep third-party ContentStoreConfig implementations compatible with
        # the original no-argument make_store() contract.
        return self._config.make_store()

    @cached_property
    def _presigned_stores(self) -> dict[str, ContentStore]:
        return {}

    @property
    def content_store(self) -> ContentStore:
        if not isinstance(self._config, PresignedContentStoreConfig):
            return self._content_store

        # Re-read and validate the sole Git remote for every hosted operation,
        # but only once per access: the validated effective URL is also the
        # key under which stores (and their transport objects) are reused.
        remotes = tuple(self.repo.remotes)
        if len(remotes) != 1:
            raise ValueError("a presigned catalog requires exactly one Git remote")
        remote_url = self._validated_remote_url(remotes[0])
        store = self._presigned_stores.get(remote_url)
        if store is None:
            store = self._config.make_store_for_remote_url(remote_url)
            self._presigned_stores[remote_url] = store
        return store

    @cached_property
    def catalog_id(self) -> str:
        return self._config.catalog_id

    def _pointer_path(self, catalog_path: str | Path) -> Path:
        return Path(catalog_path).with_suffix(POINTER_SUFFIX)

    def validate_catalog_component(self, value: str, *, label: str) -> None:
        super().validate_catalog_component(value, label=label)
        if (
            isinstance(self._config, PresignedContentStoreConfig)
            and _HOSTED_COMPONENT_RE.fullmatch(value) is None
        ):
            raise ValueError(
                f"hosted {label} must be 1-{_HOSTED_COMPONENT_MAX_LENGTH} ASCII "
                "characters: an alphanumeric first character followed by "
                "alphanumerics, '_' or '-'"
            )

    def validate_remote_url(self, remote_url: str) -> None:
        if isinstance(self._config, PresignedContentStoreConfig):
            self._config.validate_remote_url(remote_url)

    @staticmethod
    def _remote_urls(remote: Remote, *, push: bool) -> tuple[str, ...]:
        args = ["get-url"]
        if push:
            args.append("--push")
        args.extend(("--all", remote.name))
        try:
            output = remote.repo.git.remote(*args)
        except GitCommandError as exc:
            raise ValueError(
                "the presigned catalog Git remote must have exactly one URL"
            ) from exc
        return tuple(output.splitlines()) if output else ()

    def validate_remote(self, remote: Remote) -> None:
        if isinstance(self._config, PresignedContentStoreConfig):
            self._validated_remote_url(remote)

    def _validated_remote_url(self, remote: Remote) -> str:
        """Validate *remote*'s effective URLs and return the one it uses."""
        fetch_urls = self._remote_urls(remote, push=False)
        push_urls = self._remote_urls(remote, push=True)
        if len(fetch_urls) != 1 or len(push_urls) != 1:
            raise ValueError(
                "the presigned catalog Git remote must have exactly one fetch URL "
                "and one effective push URL"
            )
        if fetch_urls != push_urls:
            raise ValueError(
                "the presigned catalog Git remote fetch and push URLs must match"
            )
        try:
            self._config.validate_remote_url(fetch_urls[0])
        except ValueError as exc:
            raise hosted_remote_error(exc, fetch_urls[0]) from exc
        return fetch_urls[0]

    def preflight_content_write(self) -> None:
        self.content_store.preflight_write()

    def _parse_pointer(self, path: str | Path) -> tuple[str, int]:
        return parse_pointer(
            path,
            canonical=isinstance(self._config, PresignedContentStoreConfig),
        )

    def stage(self, path: str | Path) -> None:
        self.repo.index.add([str(path)])

    def _remove_from_index(self, path: str | Path) -> None:
        try:
            self.repo.index.remove([str(path)])
        except GitCommandError as exc:
            if "did not match any files" not in str(exc):
                raise

    def stage_content(
        self, source_path: str | Path, catalog_path: str | Path, *, upload: bool = True
    ) -> None:
        # local copy is kept intentionally: it's read from at use time, and
        # it is what upload_unpushed_content uploads when upload=False.
        archive_path = Path(catalog_path)
        # Resolving the store checks the catalog's configuration (a hosted
        # catalog's one Git remote) locally, and calls nothing.
        store = self.content_store
        if upload:
            # Before the copy: a write that cannot succeed must not read the
            # archive first (it can be gigabytes).
            store.preflight_write()
        with atomic_write(archive_path) as tmp:
            # One pass: the store re-verifies the digest against the bytes as
            # it uploads them, so this copy must not also re-read them.
            sha256 = copy_and_digest(source_path, tmp)
            size = tmp.stat().st_size

        if upload:
            try:
                store.ensure_present(
                    compute_content_key(self.catalog_id, sha256),
                    archive_path,
                    sha256=sha256,
                )
            except BaseException:
                archive_path.unlink(missing_ok=True)
                raise

        pointer_path = self._pointer_path(catalog_path)
        try:
            write_pointer(pointer_path, sha256, size)
            self.repo.index.add([str(pointer_path)])
        except BaseException:
            # An uploaded blob stays: deleting blobs is gc's job alone.
            pointer_path.unlink(missing_ok=True)
            archive_path.unlink(missing_ok=True)
            raise

    def stage_unlink(self, path: str | Path) -> None:
        # The blob stays in the content store: the removal is not durable
        # until it is committed and pushed, and deleting blobs is gc's job.
        pointer_path = self._pointer_path(path)
        if pointer_path.exists():
            self._remove_from_index(pointer_path)
            pointer_path.unlink()
            archive_path = Path(path)
            if archive_path.exists():
                archive_path.unlink()
        else:
            self._remove_from_index(path)
            Path(path).unlink(missing_ok=True)

    def upload_unpushed_content(self, base: str | None) -> None:
        objects: list[tuple[ContentSpec, Path]] = []
        absent: list[ContentSpec] = []
        for pointer_path in self._entry_paths_changed_since(base, POINTER_SUFFIX):
            try:
                sha256, size = self._parse_pointer(pointer_path)
            except (ValueError, OSError) as exc:
                raise ContentIntegrityError(
                    f"corrupt pointer file {pointer_path}"
                ) from exc
            spec = ContentSpec(
                key=compute_content_key(self.catalog_id, sha256),
                sha256=sha256,
                size=size,
            )
            archive_path = pointer_path.with_suffix(PREFERRED_SUFFIX)
            if archive_path.exists():
                objects.append((spec, archive_path))
            else:
                absent.append(spec)
        if not objects and not absent:
            return
        store = self.content_store
        if objects:
            store.preflight_write()
            store.ensure_present_many(objects)
        if absent and store.client_managed_lifecycle:
            # No local copy to upload from: the push is safe only if the store
            # already has the content. A hosted service refuses such a push
            # itself, and cannot be asked.
            missing = [spec.key for spec in absent if not store.exists(spec.key)]
            if missing:
                raise ContentStoreError(
                    "cannot push: no local copy of content the content store "
                    f"lacks: {', '.join(missing)}"
                )

    def is_content_local(self, path: str | Path) -> bool:
        return Path(path).exists()

    def _verify_content(
        self, local: Path, path: str | Path, sha256: str, size: int
    ) -> None:
        actual_size = local.stat().st_size
        if actual_size != size:
            local.unlink(missing_ok=True)
            raise ContentIntegrityError(
                f"Size mismatch for {path}: expected {size}, got {actual_size}"
            )
        actual = compute_sha256(local)
        if actual != sha256:
            local.unlink(missing_ok=True)
            raise ContentIntegrityError(
                f"SHA256 mismatch for {path}: expected {sha256}, got {actual}"
            )

    def fetch_content(self, *paths: str | Path) -> None:
        pending: dict[str, tuple[ContentSpec, list[Path]]] = {}
        for path in paths:
            archive_path = Path(path)
            if archive_path.exists():
                continue
            pointer_path = self._pointer_path(path)
            if not pointer_path.exists():
                raise FileNotFoundError(
                    f"Pointer file missing for {path}: {pointer_path}"
                )
            try:
                sha256, size = self._parse_pointer(pointer_path)
            except (ValueError, OSError) as exc:
                raise ContentIntegrityError(
                    f"corrupt pointer file for {path}: {pointer_path}"
                ) from exc
            key = compute_content_key(self.catalog_id, sha256)
            spec = ContentSpec(key=key, sha256=sha256, size=size)
            previous = pending.get(key)
            if previous is not None:
                if previous[0] != spec:
                    raise ContentIntegrityError(
                        f"Conflicting pointer metadata for content key {key}"
                    )
                if archive_path not in previous[1]:
                    previous[1].append(archive_path)
                continue

            cached = self.cache.get_path(key)
            if cached is not None:
                try:
                    self._verify_content(cached, path, sha256, size)
                    with atomic_write(archive_path) as tmp_path:
                        shutil.copy2(cached, tmp_path)
                except (FileNotFoundError, ContentIntegrityError):
                    # The cache entry can be evicted between get_path() and
                    # copy, or fail verification — which unlinks it. Either
                    # way it is no longer a hit, so fetch it like a miss.
                    pass
                else:
                    continue

            pending[key] = (spec, [archive_path])

        if not pending:
            return

        items = tuple(pending.items())
        for start in range(0, len(items), _FETCH_BATCH_SIZE):
            self._fetch_batch(items[start : start + _FETCH_BATCH_SIZE])

    def _fetch_batch(
        self, batch: tuple[tuple[str, tuple[ContentSpec, list[Path]]], ...]
    ) -> None:
        """Download one bounded group, then materialise and cache each object.

        Objects are staged next to the cache rather than in the system temp
        dir: that is the volume sized for content, and it lets ``adopt`` rename
        instead of copying the whole object a second time.

        ``get_many`` is all-or-nothing, so a transport or in-transit integrity
        failure discards this whole group — but earlier groups are already
        adopted and stay cached, which is why ``fetch_content`` splits the work
        rather than staging every object at once. A local ``_verify_content``
        failure below is not group-atomic: keys earlier in the group are
        already written and cached. That leaves valid data, since each key is
        verified against its own pointer before it is written.
        """
        staging_dir = self.cache.staging_dir
        if staging_dir is not None:
            # Created when the cache was, but a cache cleanup since then may
            # have removed it; mkstemp needs it to exist.
            staging_dir.mkdir(parents=True, exist_ok=True)
        downloads: dict[str, Path] = {}
        try:
            for key, _entry in batch:
                # Location is what keeps these out of cache eviction and the
                # budget. The ".tmp" suffix only matters if a
                # DirectoryContentStore shares this volume, where it keeps
                # in-flight files out of list_keys.
                fd, tmp = tempfile.mkstemp(dir=staging_dir, suffix=".tmp")
                os.close(fd)
                downloads[key] = Path(tmp)

            verified = (
                self.content_store.get_many(
                    (spec, downloads[key]) for key, (spec, _paths) in batch
                )
                or frozenset()
            )

            for key, (spec, archive_paths) in batch:
                downloaded = downloads[key]
                if key not in verified:
                    # The store only moved bytes; prove them here. A store that
                    # hashed them in transit reports the key and is trusted.
                    self._verify_content(
                        downloaded,
                        archive_paths[0],
                        spec.sha256,
                        spec.size,
                    )
                for archive_path in archive_paths:
                    with atomic_write(archive_path) as tmp_path:
                        shutil.copy2(downloaded, tmp_path)
                # adopt() consumes the staging file, so it goes last.
                self.cache.adopt(key, downloaded)
                downloads.pop(key)
        finally:
            for downloaded in downloads.values():
                downloaded.unlink(missing_ok=True)

    def _iter_pointer_sha256s(self) -> Iterator[str]:
        # flat scan — entries_dir is intentionally flat (no subdirectories)
        entries_dir = self.repo_path / CatalogInfix.ENTRY
        if not entries_dir.is_dir():
            return
        for p in entries_dir.glob(f"*{POINTER_SUFFIX}"):
            try:
                sha256, _ = self._parse_pointer(p)
            except (ValueError, OSError):
                import structlog  # noqa: PLC0415

                structlog.get_logger(__name__).warning(
                    "corrupt pointer file %s; skipping for reference counting",
                    p,
                )
                continue
            yield sha256

    def _has_references(self, sha256: str) -> bool:
        return any(s == sha256 for s in self._iter_pointer_sha256s())

    def gc_content_store(self, dry_run: bool = True) -> list[str]:
        """Find and optionally delete content store keys not referenced by any pointer file."""
        if isinstance(self._config, PresignedContentStoreConfig):
            raise ContentStoreCapabilityError(
                "hosted blob garbage collection is server-owned; "
                "client-side catalog gc is unavailable"
            )
        store = self.content_store
        if not store.client_managed_lifecycle:
            raise ContentStoreCapabilityError(
                "blob garbage collection is unavailable for this content store"
            )
        referenced = {
            compute_content_key(self.catalog_id, sha)
            for sha in self._iter_pointer_sha256s()
        }
        orphans = [
            key
            for key in store.list_keys(prefix=f"{self.catalog_id}/")
            if key not in referenced
        ]

        if not dry_run:
            for key in orphans:
                store.delete(key)

        return orphans

    def entry_tracked_path(self, catalog_path: str | Path) -> Path:
        return self._pointer_path(catalog_path)

    def repo_config_paths(self) -> tuple[str, ...]:
        return (".gitignore", CONTENT_STORE_YAML)

    @classmethod
    def from_repo(
        cls, repo: Repo, cache: ContentCache | None = None
    ) -> GitPointerBackend:
        return cls(
            repo=repo,
            cache=cache or ContentCache.default(),
        )
