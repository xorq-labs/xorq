from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from git import Repo

from xorq.catalog.aliases import AliasPlan, add_with_aliases
from xorq.catalog.annex import DirectoryRemoteConfig
from xorq.catalog.catalog import Catalog, CatalogPushError
from xorq.catalog.constants import MAIN_BRANCH
from xorq.catalog.content_store import (
    ContentStore,
    ContentStoreError,
    compute_content_key,
    compute_sha256,
)
from xorq.catalog.tests.conftest import (
    add_expr_entry,
    directory_store_config,
    make_build_zip,
    requires_annex,
)


class RecordingStore(ContentStore):
    """Delegates to *inner*, recording each call by name."""

    def __init__(
        self, inner: ContentStore, fail_put: bool = False, fail_preflight: bool = False
    ) -> None:
        self.inner = inner
        self.fail_put = fail_put
        self.fail_preflight = fail_preflight
        self.calls: list[tuple[str, ...]] = []

    def put(
        self, key: str, local_path: str | Path, *, sha256: str | None = None
    ) -> None:
        self.calls.append(("put", key))
        if self.fail_put:
            raise ContentStoreError("upload failed")
        self.inner.put(key, local_path, sha256=sha256)

    def get(self, key: str, local_path: str | Path) -> None:
        self.calls.append(("get", key))
        self.inner.get(key, local_path)

    def exists(self, key: str) -> bool:
        self.calls.append(("exists", key))
        return self.inner.exists(key)

    def delete(self, key: str) -> bool:
        self.calls.append(("delete", key))
        return self.inner.delete(key)

    def list_keys(self, prefix: str = "") -> Iterator[str]:
        self.calls.append(("list_keys", prefix))
        return self.inner.list_keys(prefix)

    def preflight_write(self) -> None:
        self.calls.append(("preflight_write",))
        if self.fail_preflight:
            raise ContentStoreError("no write token")

    def puts(self) -> list[str]:
        return [call[1] for call in self.calls if call[0] == "put"]


def record_store(
    catalog: Catalog, fail_put: bool = False, fail_preflight: bool = False
) -> RecordingStore:
    backend = catalog.backend
    recording = RecordingStore(
        backend.content_store, fail_put=fail_put, fail_preflight=fail_preflight
    )
    # _content_store is a cached_property on a frozen (slotted) class: set its slot.
    object.__setattr__(backend, "_content_store", recording)
    return recording


def pointer_catalog_with_origin(tmp_path: Path, name: str = "a") -> Catalog:
    origin = tmp_path / "origin.git"
    Repo.init(origin, bare=True, initial_branch=MAIN_BRANCH)
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    catalog = Catalog.from_repo_path(
        tmp_path / name,
        init=True,
        content_store_config=directory_store_config(store_dir),
    )
    catalog.repo.create_remote(name="origin", url=str(origin))
    catalog.push()
    return catalog


def clone(catalog: Catalog, tmp_path: Path, name: str) -> Catalog:
    origin = catalog.repo.remote("origin").url
    return Catalog.clone_from(url=origin, repo_path=tmp_path / name)


def content_key(catalog: Catalog, name: str) -> str:
    entry = catalog.get_catalog_entry(name)
    return compute_content_key(
        catalog.backend.catalog_id, compute_sha256(entry.catalog_path)
    )


def origin_head(catalog: Catalog) -> str:
    return Repo(catalog.repo.remote("origin").url).head.commit.hexsha


def test_no_sync_add_makes_no_store_call(tmp_path: Path) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    recording = record_store(catalog)
    head = origin_head(catalog)

    name = add_expr_entry(catalog, "t", 1)

    assert recording.calls == []
    assert origin_head(catalog) == head
    # the entry reads from its local archive, which is all there is
    catalog.get_catalog_entry(name).fetch()
    assert recording.calls == []


def test_synced_add_uploads_before_it_commits(tmp_path: Path) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    recording = record_store(catalog)

    entry = catalog.add(make_build_zip(tmp_path, "t"))

    key = content_key(catalog, entry.name)
    assert recording.calls[0] == ("preflight_write",)
    assert recording.puts() == [key]
    assert recording.inner.exists(key)
    assert origin_head(catalog) == catalog.repo.head.commit.hexsha


def test_synced_add_whose_upload_fails_commits_nothing(tmp_path: Path) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    head = catalog.repo.head.commit.hexsha
    record_store(catalog, fail_put=True)

    with pytest.raises(ContentStoreError, match="upload failed"):
        catalog.add(make_build_zip(tmp_path, "t"))

    assert catalog.repo.head.commit.hexsha == head
    assert catalog.list() == []


@pytest.mark.parametrize("synced", (True, False), ids=("synced", "unsynced"))
def test_add_with_aliases_preflights_only_when_synced(
    tmp_path: Path, synced: bool
) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    old = catalog.get_catalog_entry(add_expr_entry(catalog, "old", 1))
    head = catalog.repo.head.commit.hexsha
    record_store(catalog, fail_preflight=True)
    build = make_build_zip(tmp_path, "new")
    plan = AliasPlan.read(old, new=build.name)

    if synced:
        with pytest.raises(ContentStoreError, match="no write token"):
            add_with_aliases(plan, build, pulled=True)
        assert catalog.repo.head.commit.hexsha == head
    else:
        add_with_aliases(plan, build, pulled=False)
        assert catalog.repo.head.commit.hexsha != head


def test_push_uploads_exactly_the_missing_blobs(tmp_path: Path) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    present = add_expr_entry(catalog, "present", 1)
    missing = add_expr_entry(catalog, "missing", 2)
    present_key = content_key(catalog, present)
    missing_key = content_key(catalog, missing)
    store = catalog.backend.content_store
    # as an earlier, half-finished push would have left it
    store.put(present_key, catalog.get_catalog_entry(present).catalog_path)
    recording = record_store(catalog)

    catalog.push()

    assert recording.puts() == [missing_key]
    assert store.exists(missing_key)
    assert origin_head(catalog) == catalog.repo.head.commit.hexsha


def test_push_pushes_nothing_when_an_upload_fails(tmp_path: Path) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    head = origin_head(catalog)
    add_expr_entry(catalog, "t", 1)
    recording = record_store(catalog, fail_put=True)

    with pytest.raises(ContentStoreError, match="upload failed"):
        catalog.push()

    assert recording.puts()
    assert origin_head(catalog) == head


def test_push_refuses_a_pointer_with_no_content_anywhere(tmp_path: Path) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    head = origin_head(catalog)
    name = add_expr_entry(catalog, "t", 1)
    catalog.get_catalog_entry(name).catalog_path.unlink()

    with pytest.raises(ContentStoreError, match="no local copy"):
        catalog.push()

    assert origin_head(catalog) == head


def test_unsynced_adds_reach_a_clone_after_push(tmp_path: Path) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    names = [add_expr_entry(catalog, f"t{i}", i) for i in range(2)]

    catalog.push()

    other = clone(catalog, tmp_path, "b")
    for name in names:
        entry = other.get_catalog_entry(name)
        assert not entry.is_content_local
        entry.fetch()
        assert entry.is_content_local


def test_remove_keeps_blob_until_gc(tmp_path: Path) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    name = catalog.add(make_build_zip(tmp_path, "t")).name
    key = content_key(catalog, name)

    catalog.remove(name, sync=False)
    assert catalog.backend.content_store.exists(key)
    catalog.repo.git.reset("--hard", "HEAD~1")

    restored = Catalog.from_repo_path(catalog.repo_path)
    entry = restored.get_catalog_entry(name)
    assert not entry.is_content_local
    entry.fetch()
    assert entry.is_content_local
    assert restored.backend.gc_content_store(dry_run=True) == []


def test_remove_with_rejected_push_keeps_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    name = catalog.add(make_build_zip(tmp_path, "t")).name
    key = content_key(catalog, name)
    other = clone(catalog, tmp_path, "b")
    pull = Catalog.pull

    def pull_then_race(self: Catalog) -> object:
        result = pull(self)
        if self is catalog:
            # lands on the remote after this pull, so the remove's push is rejected
            add_expr_entry(other, "racer", 1)
            other.push()
        return result

    monkeypatch.setattr(Catalog, "pull", pull_then_race)
    with pytest.raises(CatalogPushError):
        catalog.remove(name, sync=True)
    monkeypatch.undo()

    assert catalog.backend.content_store.exists(key)
    other.pull()
    entry = other.get_catalog_entry(name)
    assert not entry.is_content_local
    entry.fetch()
    assert entry.is_content_local


def test_remove_no_sync_makes_no_store_call(tmp_path: Path) -> None:
    catalog = pointer_catalog_with_origin(tmp_path)
    name = catalog.add(make_build_zip(tmp_path, "t")).name
    recording = record_store(catalog)

    catalog.remove(name, sync=False)

    assert recording.calls == []


@pytest.fixture(name="annex_catalog_with_origin")
def fixture_annex_catalog_with_origin(tmp_path: Path) -> tuple[Catalog, Path]:
    origin = tmp_path / "origin.git"
    Repo.init(origin, bare=True, initial_branch=MAIN_BRANCH)
    special_remote = tmp_path / "special-remote"
    special_remote.mkdir()
    catalog = Catalog.from_repo_path(
        tmp_path / "a",
        init=True,
        annex=DirectoryRemoteConfig(name="dir", directory=str(special_remote)),
    )
    catalog.repo.create_remote(name="origin", url=str(origin))
    catalog.push()
    return catalog, special_remote


def special_remote_files(special_remote: Path) -> list[Path]:
    return [p for p in special_remote.rglob("*") if p.is_file()]


# Catalog.push on such a catalog is rejected after an add for a reason unrelated
# to uploads (its git-annex branch push), so these call the upload step directly.
@requires_annex
def test_annex_no_sync_add_copies_nothing_until_upload(
    annex_catalog_with_origin: tuple[Catalog, Path],
) -> None:
    catalog, special_remote = annex_catalog_with_origin
    pushed = origin_head(catalog)

    add_expr_entry(catalog, "t", 1)
    assert special_remote_files(special_remote) == []

    catalog.backend.upload_unpushed_content(pushed)
    assert special_remote_files(special_remote)


@requires_annex
def test_annex_stage_content_uploads_by_default(
    annex_catalog_with_origin: tuple[Catalog, Path], tmp_path: Path
) -> None:
    catalog, special_remote = annex_catalog_with_origin
    archive = catalog.repo_path / "entries" / "t.zip"
    archive.parent.mkdir(exist_ok=True)

    catalog.backend.stage_content(make_build_zip(tmp_path, "t"), archive)

    assert special_remote_files(special_remote)
