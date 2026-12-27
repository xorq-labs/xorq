from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner
from git import Repo

from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli
from xorq.catalog.exceptions import CatalogConsistencyError
from xorq.catalog.git_utils import commit_context
from xorq.catalog.tests.conftest import every_storage_backend, make_build_zip


def uncommitted(repo: Repo) -> list[str]:
    return repo.git.status("--porcelain", "--untracked-files=no").splitlines()


def test_commit_context_restores_what_a_failed_body_staged(tmp_path: Path) -> None:
    repo = Repo.init(tmp_path / "repo")
    work = Path(repo.working_dir)
    for name in ("kept.txt", "modified.txt", "deleted.txt"):
        work.joinpath(name).write_text(f"{name} at HEAD\n")
    repo.index.add(["kept.txt", "modified.txt", "deleted.txt"])
    repo.index.commit("init")
    # staged before the body: must stay staged
    work.joinpath("prestaged.txt").write_text("staged by the user\n")
    repo.index.add(["prestaged.txt"])

    with pytest.raises(RuntimeError, match="body failed"):
        with commit_context(repo, "never committed"):
            work.joinpath("created.txt").write_text("new\n")
            work.joinpath("modified.txt").write_text("rewritten\n")
            repo.index.add(["created.txt", "modified.txt"])
            repo.index.remove(["deleted.txt"])
            work.joinpath("deleted.txt").unlink()
            raise RuntimeError("body failed")

    assert repo.head.commit.message == "init"
    assert [d.a_path for d in repo.index.diff(repo.head.commit)] == ["prestaged.txt"]
    assert not work.joinpath("created.txt").exists()
    assert work.joinpath("modified.txt").read_text() == "modified.txt at HEAD\n"
    assert work.joinpath("deleted.txt").read_text() == "deleted.txt at HEAD\n"
    assert work.joinpath("prestaged.txt").read_text() == "staged by the user\n"


@every_storage_backend
def test_failed_add_leaves_index_clean(catalog: Catalog, tmp_path: Path) -> None:
    catalog_yaml = catalog.catalog_yaml.yaml_path.read_bytes()
    head = catalog.repo.head.commit.hexsha
    junk = catalog.repo_path / "aliases" / "foo.zip"
    junk.parent.mkdir(exist_ok=True)
    junk.write_text("not a symlink")

    with pytest.raises(ValueError, match="non symlink already exists"):
        catalog.add(make_build_zip(tmp_path, "x"), aliases=("foo",), sync=False)

    assert catalog.repo.head.commit.hexsha == head
    assert uncommitted(catalog.repo) == []
    assert catalog.catalog_yaml.yaml_path.read_bytes() == catalog_yaml
    # the next command loads, with its consistency check
    Catalog.from_repo_path(catalog.repo_path).assert_consistency()


@every_storage_backend
def test_next_commit_contains_only_its_own_paths(
    catalog: Catalog, tmp_path: Path
) -> None:
    junk = catalog.repo_path / "aliases" / "foo.zip"
    junk.parent.mkdir(exist_ok=True)
    junk.write_text("not a symlink")
    with pytest.raises(ValueError, match="non symlink already exists"):
        catalog.add(make_build_zip(tmp_path, "x"), aliases=("foo",), sync=False)

    entry = catalog.add(make_build_zip(tmp_path, "y"), sync=False)

    changed = catalog.repo.git.show("--name-only", "--format=", "HEAD").splitlines()
    assert changed and all(
        path == "catalog.yaml" or entry.name in path for path in changed
    ), changed


@pytest.fixture(name="half_written_catalog")
def fixture_half_written_catalog(tmp_path: Path) -> tuple[Catalog, str]:
    catalog = Catalog.from_repo_path(tmp_path / "repo", init=True, annex=False)
    name = catalog.add(make_build_zip(tmp_path, "x"), sync=False).name
    # an add's paths staged and catalog.yaml rewritten, nothing committed
    catalog.repo.git.reset("--soft", "HEAD~1")
    return catalog, name


def test_inconsistent_catalog_names_the_paths(
    half_written_catalog: tuple[Catalog, str],
) -> None:
    catalog, name = half_written_catalog

    with pytest.raises(CatalogConsistencyError) as raised:
        Catalog.from_repo_path(catalog.repo_path)

    detail, _, hint = str(raised.value).partition("; uncommitted changes")
    assert "catalog.yaml names paths HEAD lacks" in detail
    assert f"metadata/{name}.zip.metadata.yaml" in detail
    assert f"entries/{name}.zip" in detail
    assert f"entries/{name}.zip" in hint
    assert isinstance(raised.value, AssertionError)


def test_cli_says_why_a_catalog_is_inconsistent(
    half_written_catalog: tuple[Catalog, str],
) -> None:
    catalog, name = half_written_catalog

    result = CliRunner().invoke(cli, ["--path", str(catalog.repo_path), "list"])

    assert result.exit_code != 0
    assert f"catalog.yaml names paths HEAD lacks: entries/{name}.zip" in result.output
