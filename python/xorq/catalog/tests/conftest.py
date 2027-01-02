from __future__ import annotations

import errno
import functools
import json
import shlex
import shutil
import sys
import uuid
import zipfile
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest
import toolz
from attr import evolve, field, frozen
from attr.validators import instance_of
from click.testing import CliRunner
from git import (
    Blob,
    Repo,
)

import xorq.api as xo
import xorq.catalog.catalog as catalog_mod
import xorq.catalog.credential_tool as credential_tool
import xorq.catalog.git_credential as git_credential
from xorq.backends.sqlite import Backend as SqliteBackend
from xorq.catalog.backend import GitBackend, GitPointerBackend
from xorq.catalog.catalog import (
    CATALOG_YAML_NAME,
    METADATA_APPEND,
    PREFERRED_SUFFIX,
    Catalog,
    CatalogAlias,
)
from xorq.catalog.constants import CONTENT_STORE_YAML, MAIN_BRANCH, POINTER_SUFFIX
from xorq.catalog.content_store import (
    ContentCache,
    DirectoryContentStoreConfig,
)
from xorq.catalog.enums import CatalogInfix
from xorq.catalog.expr_utils import build_expr_context_zip
from xorq.catalog.replay import Replayer
from xorq.catalog.zip_utils import with_pure_suffix
from xorq.ibis_yaml.enums import DumpFiles
from xorq.ibis_yaml.packager import WheelPackager
from xorq.vendor.ibis.expr import operations as ops


RECORDED = pa.table({"a": pa.array([1, 2], pa.int64()), "b": ["x", "y"]})


def _replay_rebuild(source_catalog_obj, target_path, on_unrebuilt_builder="raise"):
    target = Catalog.from_repo_path(target_path, init=True)
    Replayer(
        from_catalog=source_catalog_obj,
        rebuild=True,
        on_unrebuilt_builder=on_unrebuilt_builder,
    ).replay(target)
    return target


# Fake wheel name for tests that construct synthetic archives.
TEST_WHEEL_NAME = "pkg-0.0.0-py3-none-any.whl"


def dist_info_only_wheel(wheel_path: Path, out_dir: Path) -> Path:
    """A copy of ``wheel_path`` holding only its ``.dist-info`` members.

    Same file name and metadata, a few KB instead of the 2 MB package. Catalog
    tests carry an entry's wheel but, unless marked ``installs_entry_wheel``,
    never install it: ``run`` and ``compose`` get ``--use-this-venv`` and
    ``uv tool run`` is stubbed.
    """
    out_path = out_dir / wheel_path.name
    with (
        zipfile.ZipFile(wheel_path) as src,
        zipfile.ZipFile(out_path, "w") as dst,
    ):
        for info in src.infolist():
            if ".dist-info/" in info.filename:
                dst.writestr(info, src.read(info))
    return out_path


@frozen
class EntryWheel:
    """The wheel and requirements an entry's build carries, instead of a fresh build."""

    wheel_path: Path = field(validator=instance_of(Path))
    requirements_path: Path = field(validator=instance_of(Path))

    def ensure_wheel_artifacts(self, build_dir, project_path=None):
        """Stands in for ``catalog._ensure_wheel_artifacts``: copy, never build."""
        build_dir = Path(build_dir)
        reqs_path = build_dir / DumpFiles.requirements
        if not tuple(build_dir.glob("*.whl")):
            shutil.copy2(self.wheel_path, build_dir / self.wheel_path.name)
        if not reqs_path.exists():
            shutil.copy2(self.requirements_path, reqs_path)

    def metadata_only(self, out_dir: Path) -> EntryWheel:
        return evolve(self, wheel_path=dist_info_only_wheel(self.wheel_path, out_dir))


@pytest.fixture(scope="session")
def _installable_wheel(tmp_path_factory, root_dir) -> EntryWheel:
    """xorq's wheel, built once per test session.

    Copied out of the bundle, whose temporary dir goes with it.
    """
    bundle = WheelPackager(root_dir).build()
    out_dir = tmp_path_factory.mktemp("wheel")
    return EntryWheel(
        wheel_path=Path(shutil.copy2(bundle.wheel_path, out_dir)),
        requirements_path=Path(shutil.copy2(bundle.requirements_path, out_dir)),
    )


@pytest.fixture(scope="session")
def _metadata_only_wheel(tmp_path_factory, _installable_wheel) -> EntryWheel:
    """The wheel entries carry unless a test is marked ``installs_entry_wheel``.

    A fixture wider than function scope that adds entries requests this, so
    an ``installs_entry_wheel`` test that uses it is refused by ``_entry_wheel``.
    """
    return _installable_wheel.metadata_only(
        tmp_path_factory.mktemp("wheel-metadata-only")
    )


@contextmanager
def entry_wheel_artifacts(entry_wheel: EntryWheel):
    """Entries added inside carry ``entry_wheel`` instead of a fresh build.

    For fixtures wider than function scope that add entries; tests get it
    from ``_entry_wheel``. Patched only for the block, so nothing outside the
    catalog tests sees it.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            catalog_mod, "_ensure_wheel_artifacts", entry_wheel.ensure_wheel_artifacts
        )
        yield


# A stand-in for `uv` as the credential tool's callers run it:
# `uv tool run --from <spec> xorq-catalog-auth <command> ...`. It appends each
# argv (and a git-credential call's stdin) to $XORQ_TEST_UV_LOG as one JSON
# line, and answers `status` and `git-credential get` as the test configures.
_STUB_UV_SOURCE = """\
import json, os, sys, time

args = sys.argv[1:]
record = {"argv": args}
command = args[5] if len(args) > 5 else None
if command == "git-credential":
    record["stdin"] = sys.stdin.read()
with open(os.environ["XORQ_TEST_UV_LOG"], "a") as log:
    log.write(json.dumps(record) + "\\n")
if command == "status":
    if "XORQ_TEST_STATUS_GRANDCHILD_PID" in os.environ:
        # holds the pipes open, as the tool does under uv
        import subprocess
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        with open(os.environ["XORQ_TEST_STATUS_GRANDCHILD_PID"], "w") as pid_file:
            pid_file.write(str(child.pid))
    time.sleep(float(os.environ.get("XORQ_TEST_STATUS_SLEEP", "0")))
    sys.stdout.buffer.write(os.environb[b"XORQ_TEST_STATUS_STDOUT"])
    sys.stderr.buffer.write(os.environb.get(b"XORQ_TEST_STATUS_STDERR", b""))
    sys.exit(int(os.environ.get("XORQ_TEST_STATUS_EXIT", "0")))
if command == "git-credential" and args[6:] == ["get"]:
    sys.stdout.write("username=x-access-token\\npassword=stub-token\\n")
"""


def _no_real_credential_tool() -> tuple[str, ...]:
    raise FileNotFoundError("tests never run the real credential tool")


@pytest.fixture(autouse=True)
def _credential_tool(monkeypatch):
    # The default command would run `uv tool run` against PyPI: a test that
    # sets neither XORQ_CATALOG_TOKEN nor the command reads the tool as
    # unavailable instead, and one that needs it sets a stub command.
    monkeypatch.delenv(credential_tool.CREDENTIAL_COMMAND_ENV, raising=False)
    monkeypatch.setattr(credential_tool, "default_command", _no_real_credential_tool)
    credential_tool.clear_token_cache()
    yield
    credential_tool.clear_token_cache()


# A stand-in for xorq-catalog-auth: answer i of its plan answers call i (the
# last answer repeats), and each call's argv is appended to calls.jsonl.
_STUB_CREDENTIAL_TOOL = """\
import json, subprocess, sys, time
from pathlib import Path

here = Path(__file__).parent
calls = here / "calls.jsonl"
with calls.open("a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
plan = json.loads((here / "plan.json").read_text())
answer = plan[min(len(calls.read_text().splitlines()), len(plan)) - 1]
sys.stderr.write(answer.get("stderr", ""))
sys.stderr.flush()
if answer.get("grandchild"):
    # holds the pipes open, as the tool does under uv; "own-session" leaves
    # the group, so killing the group leaves it holding them
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=answer["grandchild"] == "own-session",
    )
    (here / "grandchild.pid").write_text(str(child.pid))
time.sleep(answer.get("sleep", 0))
sys.stdout.write(answer.get("stdout", ""))
sys.exit(answer.get("exit", 0))
"""


def process_gone(pid: int) -> bool:
    """Whether *pid* has exited (a zombie counts); needs /proc."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        # ProcessLookupError: the process exited between the open and the read
        return True
    return state == "Z"


@frozen
class CatalogAuthStub:
    """The stub uv every catalog test runs in place of the real one."""

    uv_bin: Path
    log_path: Path

    def calls(self) -> tuple[dict, ...]:
        if not self.log_path.exists():
            return ()
        return tuple(
            json.loads(line) for line in self.log_path.read_text().splitlines()
        )

    def commands(self) -> tuple[str, ...]:
        return tuple(call["argv"][5] for call in self.calls())


@pytest.fixture(autouse=True)
def catalog_auth_stub(tmp_path_factory, monkeypatch) -> CatalogAuthStub:
    # autouse: registering git's helper for a hosted catalog asks the tool
    # whether anyone is signed in, which must never reach PyPI from a test
    stub_dir = tmp_path_factory.mktemp("stub-uv-bin")
    uv_bin = stub_dir / "uv"
    uv_bin.write_text(f"#!{sys.executable}\n{_STUB_UV_SOURCE}")
    uv_bin.chmod(0o755)
    stub = CatalogAuthStub(uv_bin=uv_bin, log_path=stub_dir / "calls.jsonl")
    monkeypatch.setattr(git_credential, "_uv_bin", lambda: str(uv_bin))
    monkeypatch.setenv("XORQ_TEST_UV_LOG", str(stub.log_path))
    monkeypatch.setenv(
        "XORQ_TEST_STATUS_STDOUT",
        json.dumps({"version": 1, "url": "", "service_url": None, "signed_in": True}),
    )
    monkeypatch.delenv("XORQ_CATALOG_TOKEN", raising=False)
    return stub


@frozen
class StubCredentialTool:
    directory: Path = field(validator=instance_of(Path))

    @property
    def command(self) -> str:
        return shlex.join((sys.executable, str(self.directory / "stub.py")))

    def answer(self, *answers: dict) -> None:
        (self.directory / "plan.json").write_text(json.dumps(answers))

    def answer_token(self, *tokens: str, expires_at: int = 4102444800) -> None:
        self.answer(
            *(
                {
                    "stdout": json.dumps(
                        {"version": 1, "token": token, "expires_at": expires_at}
                    )
                }
                for token in tokens
            )
        )

    def calls(self) -> list[list[str]]:
        log = self.directory / "calls.jsonl"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.fixture
def stub_credential_tool(tmp_path, monkeypatch) -> StubCredentialTool:
    """A stub credential command, set through XORQ_CATALOG_CREDENTIAL_COMMAND."""
    directory = tmp_path / "stub-credential-tool"
    directory.mkdir()
    (directory / "stub.py").write_text(_STUB_CREDENTIAL_TOOL)
    stub = StubCredentialTool(directory)
    stub.answer({"exit": 1, "stderr": "no answer planned"})
    monkeypatch.setenv(credential_tool.CREDENTIAL_COMMAND_ENV, stub.command)
    return stub


@pytest.fixture(autouse=True)
def _content_cache_dir(tmp_path, monkeypatch):
    # ContentCache.default() is ~/.cache/xorq/content, shared across xdist
    # workers and with the developer: each test gets an empty one of its own
    monkeypatch.setenv("XORQ_CONTENT_CACHE_DIR", str(tmp_path / "content-cache"))


@pytest.fixture(autouse=True)
def _entry_wheel(request, monkeypatch):
    # autouse, so it is in place before the test's catalog fixtures add entries;
    # the wheel is requested here, not as a parameter, so _metadata_only_wheel
    # is in the test's closure only when a wider fixture added entries with it
    installs = request.node.get_closest_marker("installs_entry_wheel") is not None
    match (installs, "_metadata_only_wheel" in request.fixturenames):
        case (True, True):
            pytest.fail(
                "installs_entry_wheel cannot use a fixture that requests "
                "_metadata_only_wheel: its entries carry the metadata-only wheel",
                pytrace=False,
            )
        case (True, False):
            entry_wheel = request.getfixturevalue("_installable_wheel")
        case _:
            entry_wheel = request.getfixturevalue("_metadata_only_wheel")
    # the test's own monkeypatch: a test that patches the function again, a
    # spy say, is undone first, then this
    monkeypatch.setattr(
        catalog_mod, "_ensure_wheel_artifacts", entry_wheel.ensure_wheel_artifacts
    )


def crash_mid_write(monkeypatch, cls, name):
    """Make cls.name write half its payload, then fail like a full disk."""
    original = getattr(cls, name)

    def half_then_fail(*args, **kwargs):
        *head, data = args
        original(*head, data[: len(data) // 2], **kwargs)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(cls, name, half_then_fail)


def get_split_tree(repo):
    dct = toolz.groupby(
        Path.parent.fget,
        (
            Path(blob.path)
            for blob in repo.head.commit.tree.list_traverse()
            if isinstance(blob, Blob)
        ),
    )
    return {
        str(parent): tuple(
            zip(
                *(
                    (str(with_pure_suffix(p, "")), "".join(p.suffixes))
                    for p in (p.relative_to(parent) for p in ps)
                )
            )
        )
        for parent, ps in dct.items()
    }


def compare_repo_and_catalog(repo, catalog):
    is_pointer = isinstance(catalog.backend, GitPointerBackend)
    tree = get_split_tree(repo)

    toplevel_names, toplevel_suffixes = tree["."]
    if is_pointer:
        expected_top_names = tuple(
            sorted(
                (
                    Path(CATALOG_YAML_NAME).stem,
                    ".gitignore",  # dotfile: no suffix to strip
                    "content_store",  # content_store.yaml stem
                )
            )
        )
        assert tuple(sorted(toplevel_names)) == expected_top_names
        expected_top_suffixes = tuple(
            sorted(
                ("", Path(CATALOG_YAML_NAME).suffix, Path(CONTENT_STORE_YAML).suffix)
            )
        )
        assert tuple(sorted(toplevel_suffixes)) == expected_top_suffixes
    else:
        assert toplevel_names == (Path(CATALOG_YAML_NAME).stem,)
        assert toplevel_suffixes == (Path(CATALOG_YAML_NAME).suffix,)

    expected_entry_suffix = POINTER_SUFFIX if is_pointer else PREFERRED_SUFFIX
    entry_names, entry_suffixes = tree[CatalogInfix.ENTRY]
    (entry_suffix, *rest) = set(entry_suffixes)
    assert entry_suffix == expected_entry_suffix and not rest, (entry_suffix, *rest)

    metadata_names, metadata_suffixes = tree[CatalogInfix.METADATA]
    (metadata_suffix, *rest) = set(metadata_suffixes)
    assert metadata_suffix == PREFERRED_SUFFIX + METADATA_APPEND and not rest, (
        metadata_suffix,
        *rest,
    )

    actual = tuple(sorted(catalog.list()))
    expecteds = tuple(tuple(sorted(el)) for el in (entry_names, metadata_names))
    assert all(actual == expected for expected in expecteds), (actual, expecteds)

    alias_names, alias_suffixes = tree.get(CatalogInfix.ALIAS, ((), ()))
    if alias_suffixes:
        (alias_suffix, *rest) = set(alias_suffixes)
        assert alias_suffix == PREFERRED_SUFFIX and not rest, (alias_suffix, *rest)
    assert tuple(sorted(alias_names)) == tuple(sorted(catalog.list_aliases()))


# Every storage backend, once: the session fixture below and the marks that
# re-parametrize `backend_type` all read it.
STORAGE_BACKENDS = ("git", "pointer")

# Eight modules pin `backend_type` to git (test_tui, test_cli_inspect_git,
# test_cli_lineage, test_cli_params, test_drift_connections, test_drift_json,
# test_drift_reads, test_rebase), so a new test there runs on git alone unless
# marked with this. Mark any test
# whose outcome depends on how the backend stores an entry or alias: adding,
# removing or re-pointing one, pushing, pulling, or fetching content that no
# per-backend test in test_catalog.py already reads.
every_storage_backend = pytest.mark.parametrize(
    "backend_type", STORAGE_BACKENDS, scope="session"
)

# For tests whose outcome cannot depend on the storage backend. Session scope,
# like every_storage_backend, so pytest groups tests by backend.
git_storage_only = pytest.mark.parametrize(
    "backend_type", (pytest.param("git", id="git"),), scope="session"
)


@pytest.fixture(scope="session", params=STORAGE_BACKENDS)
def backend_type(request: pytest.FixtureRequest) -> str:
    return request.param


def _make_pointer_backend(repo: Repo, store_dir: str | Path) -> GitPointerBackend:
    repo_path = Path(repo.working_dir)
    config_path = repo_path / CONTENT_STORE_YAML
    if not config_path.exists():
        config = DirectoryContentStoreConfig(
            catalog_id=str(uuid.uuid4()),
            directory=store_dir,
        )
        config.write_yaml(config_path)
        repo.index.add([CONTENT_STORE_YAML])
        repo.index.commit("add content store config")
    cache = ContentCache(
        cache_dir=repo_path / ".xorq-cache",
        max_bytes=1024 * 1024 * 1024,
    )
    return GitPointerBackend.from_repo(repo, cache=cache)


def _make_catalog_from_repo(
    repo: Repo, backend_type: str, store_dir: str | Path | None = None
) -> Catalog:
    repo_path = Path(repo.working_dir)
    if backend_type == "pointer":
        backend = _make_pointer_backend(repo, store_dir or repo_path / ".store")
    else:
        backend = GitBackend(repo=repo)
    return Catalog(backend=backend)


def directory_store_config(
    directory: str | Path, catalog_id: str | None = None
) -> DirectoryContentStoreConfig:
    kwargs = {"directory": str(directory)}
    if catalog_id is not None:
        kwargs["catalog_id"] = catalog_id
    return DirectoryContentStoreConfig(**kwargs)


def _init_catalog_repo(
    repo_path: str | Path, backend_type: str, store_dir: Path | None = None
) -> Repo:
    if backend_type == "pointer":
        store_dir = store_dir or Path(repo_path).parent / "content-store"
        store_dir.mkdir(parents=True, exist_ok=True)
        config = directory_store_config(store_dir)
        return Catalog.init_repo_path(repo_path, content_store_config=config)
    return Catalog.init_repo_path(repo_path)


def make_build_zip(tmpdir, name):
    expr = xo.memtable({name: [name]})
    with build_expr_context_zip(expr) as zip_path:
        target = Path(tmpdir).joinpath(zip_path.name)
        shutil.copy(zip_path, target)
        return target


_DATA_DICT_NAMES = tuple(
    map(
        chr,
        (
            *range(ord("a"), ord("c")),
            *range(ord("A"), ord("C")),
        ),
    )
)


@pytest.fixture(scope="session")
def _data_dict_template(tmp_path_factory, _metadata_only_wheel):
    root = tmp_path_factory.mktemp("data-dict-template")
    with entry_wheel_artifacts(_metadata_only_wheel):
        return {
            (target := make_build_zip(root, name)).name: target
            for name in _DATA_DICT_NAMES
        }


@pytest.fixture
def data_dict(tmpdir, _data_dict_template):
    dst_root = Path(tmpdir)
    return {
        name: Path(shutil.copy(src, dst_root.joinpath(name)))
        for name, src in _data_dict_template.items()
    }


# Session templates are memoized factories keyed by backend_type, never
# session fixtures that request it: a session fixture's cache ignores the
# value of a fixture it depends on, so a template built under one module's
# backend_type would be handed to a later test of another backend.
@pytest.fixture(scope="session")
def _catalog_populated_templates(
    tmp_path_factory, _data_dict_template, _metadata_only_wheel
) -> Callable[[str], tuple[Path, Path]]:
    @functools.cache
    def build(backend_type: str) -> tuple[Path, Path]:
        root = tmp_path_factory.mktemp(f"catalog-populated-template-{backend_type}")
        repo_path = root / "repo"
        store_dir = root / "content-store"
        repo = _init_catalog_repo(repo_path, backend_type, store_dir=store_dir)
        catalog = _make_catalog_from_repo(repo, backend_type, store_dir=store_dir)
        with entry_wheel_artifacts(_metadata_only_wheel):
            for path in _data_dict_template.values():
                catalog.add(path)
        return repo_path, store_dir

    return build


@pytest.fixture
def repo(tmpdir, backend_type):
    repo = _init_catalog_repo(Path(tmpdir).joinpath("repo"), backend_type)
    yield repo


@pytest.fixture
def catalog(repo, backend_type):
    store_dir = Path(repo.working_dir).parent / "content-store"
    yield _make_catalog_from_repo(repo, backend_type, store_dir=store_dir)


@pytest.fixture
def catalog_path(catalog):
    yield str(catalog.repo_path)


@pytest.fixture
def world_aliases() -> tuple[str, ...]:
    """Aliases the shared `world` entry is added under; override per module."""
    return ("live",)


@pytest.fixture
def world(
    tmp_path: Path, catalog_path: str, world_aliases: tuple[str, ...]
) -> SimpleNamespace:
    """A sqlite table `t` holding RECORDED, and a catalog entry built over it."""
    db_path = tmp_path / "live.sqlite"
    con = SqliteBackend().connect(str(db_path))
    con.create_table("t", RECORDED.to_pandas())
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    t = con.table("t")
    entry = catalog.add(t.filter(t.a > 1), aliases=world_aliases)
    return SimpleNamespace(
        db_path=db_path,
        con=con,
        catalog=catalog,
        catalog_path=catalog_path,
        name=entry.name,
        tmp_path=tmp_path,
    )


@pytest.fixture
def catalog_populated(tmp_path, backend_type, _catalog_populated_templates):
    template_repo_path, template_store_dir = _catalog_populated_templates(backend_type)
    dst = tmp_path / "repo"
    shutil.copytree(template_repo_path, dst, symlinks=True)
    store_dir = tmp_path / "content-store"
    if template_store_dir.exists():
        shutil.copytree(template_store_dir, store_dir)
    repo = Repo(dst)
    yield _make_catalog_from_repo(repo, backend_type, store_dir=store_dir)


@pytest.fixture
def root_repo(tmpdir):
    root_path = Path(tmpdir).joinpath("root")
    root_path.mkdir()
    repo = Repo.init(root_path, initial_branch=MAIN_BRANCH)
    (root_path / "README.md").write_text("root repo")
    repo.index.add(["README.md"])
    repo.index.commit("initial commit")
    yield repo


class _AutoVenvCliRunner(CliRunner):
    """CliRunner that auto-injects ``--use-this-venv`` on ``run`` /
    ``run-cached`` / ``compose`` / ``pin`` / ``unpin`` / ``rebase``
    invocations.

    These commands default to spawning ``uv tool run`` for isolated execution.
    Under CliRunner the subprocess writes to OS fd 1, which bypasses
    CliRunner's ``sys.stdout`` capture and yields an empty ``result.output``.
    The ``--use-this-venv`` flag opts into the in-process path so tests stay
    fast and output-capturable.
    """

    def invoke(self, cli, args=(), **kwargs):
        args = list(args)
        catalog_opts_with_value = {
            "-n",
            "--name",
            "-p",
            "--path",
            "-u",
            "--url",
            "-r",
            "--root-repo",
        }
        i = 0
        while i < len(args):
            a = args[i]
            if a in catalog_opts_with_value:
                i += 2
                continue
            if any(a.startswith(f"{opt}=") for opt in catalog_opts_with_value):
                i += 1
                continue
            # `xorq catalog ...` through the top-level CLI: look past the group.
            if a.startswith("-") or a == "catalog":
                i += 1
                continue
            if a in ("run", "run-cached", "compose", "pin", "unpin", "rebase"):
                args = args[: i + 1] + ["--use-this-venv"] + args[i + 1 :]
            break
        return super().invoke(cli, args, **kwargs)


@pytest.fixture
def runner():
    yield _AutoVenvCliRunner()


def _add_source_and_transform(catalog_path: str) -> tuple[str, str]:
    """Add a source entry and an unbound transform entry; return their names."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)

    source = xo.memtable(
        {"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0], "name": ["a", "b", "c"]}
    )
    source_entry = catalog.add(source, aliases=("src",))

    schema = source.schema()
    unbound = ops.UnboundTable(name="placeholder", schema=schema).to_expr()
    transform = unbound.filter(unbound.amount > 0).select("user_id", "amount")
    transform_entry = catalog.add(transform, aliases=("trn",))

    return source_entry.name, transform_entry.name


@pytest.fixture(scope="session")
def _source_and_transform_templates(
    tmp_path_factory: pytest.TempPathFactory,
    _metadata_only_wheel: EntryWheel,
) -> Callable[[str], tuple[Path, str, str]]:
    @functools.cache
    def build(backend_type: str) -> tuple[Path, str, str]:
        # a pointer repo records its store's absolute path: every copy would
        # share it
        if backend_type == "pointer":
            raise ValueError("a pointer catalog cannot be copied from a template")
        root = tmp_path_factory.mktemp(f"source-and-transform-template-{backend_type}")
        repo_path = root / "repo"
        _init_catalog_repo(repo_path, backend_type)
        # built inside whichever test asks first: pin env and cwd to the
        # template's own root so that test's tmp_path state never ends up in it
        with (
            entry_wheel_artifacts(_metadata_only_wheel),
            pytest.MonkeyPatch.context() as mp,
        ):
            mp.setenv("XORQ_CONTENT_CACHE_DIR", str(root / "content-cache"))
            mp.chdir(root)
            return repo_path, *_add_source_and_transform(str(repo_path))

    return build


@pytest.fixture
def catalog_with_source_and_transform(
    request: pytest.FixtureRequest, tmp_path: Path, backend_type: str
) -> tuple[str, str, str]:
    """Populate a catalog with a source entry and an unbound transform entry.

    Copied from a per-session template, one per backend: adding the two
    entries costs most of a test's time. Built in place instead for a pointer catalog, whose
    repo records its store's absolute path (a copy would share the template's
    store), and for an ``installs_entry_wheel`` test, whose entries must carry
    the installable wheel rather than the template's metadata-only one.
    """
    installs = request.node.get_closest_marker("installs_entry_wheel") is not None
    if installs or backend_type == "pointer":
        catalog_path = request.getfixturevalue("catalog_path")
        return catalog_path, *_add_source_and_transform(catalog_path)
    template_path, source_name, transform_name = request.getfixturevalue(
        "_source_and_transform_templates"
    )(backend_type)
    dst = tmp_path / "source-and-transform"
    shutil.copytree(template_path, dst, symlinks=True)
    return str(dst), source_name, transform_name


@pytest.fixture
def catalog_with_two_sources(catalog_path: str) -> tuple[str, str, str]:
    """Populate a catalog with two independent, joinable/unionable source entries."""
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)

    left = xo.memtable(
        {"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]}, name="left_source"
    )
    left_entry = catalog.add(left, aliases=("left-src",))

    right = xo.memtable(
        {"user_id": [1, 2, 4], "name": ["a", "b", "d"]}, name="right_source"
    )
    right_entry = catalog.add(right, aliases=("right-src",))

    return catalog_path, left_entry.name, right_entry.name


@pytest.fixture
def repo_cloned_bare(catalog_populated, tmp_path):
    bare_path = tmp_path / "catalog-populated-bare"
    yield Repo.clone_from(
        catalog_populated.repo_path,
        bare_path,
        bare=True,
    )


# ---------------------------------------------------------------------------
# Shared helpers for catalog pull tests
# ---------------------------------------------------------------------------


def add_expr_entry(catalog, table_name, value, aliases=()):
    """Add a tiny memtable expression as a catalog entry; return its hash name."""
    expr = xo.memtable({"x": [value]}, name=table_name)
    with build_expr_context_zip(expr) as zip_path:
        entry = catalog.add(zip_path, sync=False, aliases=aliases)
    return entry.name


def remove_alias(catalog, alias):
    CatalogAlias.from_name(alias, catalog).remove()


def alias_target_hash(catalog: Catalog, alias: str) -> str:
    return CatalogAlias.from_name(alias, catalog).catalog_entry.name


def fail_nth_alias_move(
    monkeypatch: pytest.MonkeyPatch, n: int, after_write: bool = False
) -> None:
    """Fail the ``n``th alias move; ``after_write`` fails it once the symlink is
    written, as a failed commit would."""
    add = CatalogAlias.add
    calls = []

    def failing_add(self: CatalogAlias) -> None:
        calls.append(self.alias)
        if len(calls) == n:
            if after_write:
                self._add()
            raise RuntimeError("alias move failed")
        return add(self)

    monkeypatch.setattr(CatalogAlias, "add", failing_add)


def pull_then(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[Catalog], object]
) -> None:
    """Stand in for a sync whose pull applies ``change`` to the catalog."""
    monkeypatch.setattr(Catalog, "pull", change)


@pytest.fixture
def two_clones(tmpdir):
    """Two plain-git catalogs sharing a bare origin, both at the boot commit.

    Initial state on origin/main:
        entries: ['boot']
        aliases: ['boot-alias' -> boot]
    """
    workdir = Path(tmpdir)
    origin_path = workdir / "origin.git"
    user_a_path = workdir / "user-a"
    user_b_path = workdir / "user-b"

    Repo.init(origin_path, bare=True, initial_branch=MAIN_BRANCH)

    cat_a = Catalog.from_repo_path(user_a_path, init=True)
    add_expr_entry(cat_a, "boot", value=0, aliases=("boot-alias",))
    cat_a.repo.create_remote(name="origin", url=str(origin_path))
    cat_a.repo.git.push("-u", "origin", MAIN_BRANCH)

    cat_b = Catalog.clone_from(url=str(origin_path), repo_path=user_b_path)
    return cat_a, cat_b
