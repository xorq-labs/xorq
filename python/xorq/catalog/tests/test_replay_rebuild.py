import uuid
import warnings
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

import xorq.api as xo
from xorq.catalog import replay
from xorq.catalog.backend import GitBackend, GitPointerBackend
from xorq.catalog.bind import bind
from xorq.catalog.catalog import (
    Catalog,
    SourceAt,
    SwappedSource,
    stamp_rebased_from,
)
from xorq.catalog.cli import cli
from xorq.catalog.composer import ExprComposer
from xorq.catalog.content_store import (
    ContentCache,
    ContentStoreError,
    PresignedContentStore,
    PresignedContentStoreConfig,
    compute_content_key,
    compute_sha256,
    parse_pointer,
)
from xorq.catalog.enums import CatalogTag
from xorq.catalog.expr_utils import build_expr_context
from xorq.catalog.replay import (
    AddAlias,
    AddEntry,
    RebuildContext,
    RemoveEntry,
    Replayer,
    UnknownOp,
    _rebuild_expr_for_target,
    _rebuild_subexpr,
)
from xorq.catalog.tests.conftest import _replay_rebuild, directory_store_config
from xorq.common.utils.graph_utils import find_all_sources, replace_nodes, walk_nodes
from xorq.expr.builders import TagHandler, register_tag_handler
from xorq.expr.relations import HashingTag, Tag
from xorq.ibis_yaml.enums import ExprKind
from xorq.vendor.ibis.backends.profiles import Profile
from xorq.vendor.ibis.expr import operations as ops


@pytest.fixture
def source_catalog(tmpdir):
    repo = Catalog.init_repo_path(Path(tmpdir).joinpath("source-repo"))
    catalog = Catalog(backend=GitBackend(repo=repo))
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    source_entry = catalog.add(source_expr, aliases=("my-source",))
    unbound = ops.UnboundTable(
        name="placeholder", schema=source_expr.schema()
    ).to_expr()
    transform_expr = unbound.filter(unbound.amount > 0).select("user_id", "amount")
    transform_entry = catalog.add(transform_expr, aliases=("my-transform",))
    bound = bind(source_entry, transform_entry)
    bound_entry = catalog.add(bound, aliases=("bound1",))
    return catalog, source_entry, transform_entry, bound_entry


@pytest.fixture
def target_path(tmpdir):
    return Path(tmpdir).joinpath("target-repo")


def test_rebuild_produces_consistent_target(source_catalog, target_path):
    catalog, *_ = source_catalog
    target = _replay_rebuild(catalog, target_path)
    assert len(target.list()) == len(catalog.list())
    assert set(target.list_aliases()) == set(catalog.list_aliases())
    target.assert_consistency()

    # Execution-equivalence: every aliased entry must execute to the same data
    # in source and target. Structural checks (schema/recipe/hash) can line up
    # while a broken rebuild silently returns wrong rows.

    for alias in ("my-source", "my-transform", "bound1"):
        src_entry = catalog.get_catalog_entry(alias, maybe_alias=True)
        tgt_entry = target.get_catalog_entry(alias, maybe_alias=True)
        if src_entry.kind == ExprKind.UnboundExpr:
            continue
        src_df = src_entry.expr.execute().reset_index(drop=True)
        tgt_df = tgt_entry.expr.execute().reset_index(drop=True)
        pd.testing.assert_frame_equal(src_df, tgt_df)


def test_plain_replay_uploads_entry_to_presigned_target(tmp_path, monkeypatch):
    source = Catalog(backend=GitBackend(repo=Catalog.init_repo_path(tmp_path / "src")))
    source_entry = source.add(xo.memtable({"value": [1, 2, 3]}))

    catalog_id = str(uuid.uuid4())
    service_url = "http://127.0.0.1:8765/"
    config = PresignedContentStoreConfig(
        catalog_id=catalog_id,
        service_url=service_url,
    )
    target_repo = Catalog.init_repo_path(
        tmp_path / "target",
        content_store_config=config,
    )
    target_repo.create_remote("origin", f"{service_url}alice/replay.git")
    target = Catalog(
        backend=GitPointerBackend.from_repo(
            target_repo,
            cache=ContentCache(cache_dir=tmp_path / "cache", max_bytes=10**9),
        )
    )

    uploaded = {}

    def upload(_store, objects):
        for spec, local_path in objects:
            uploaded[spec.key] = (Path(local_path).read_bytes(), spec.sha256)
        return set(uploaded)

    monkeypatch.setattr(PresignedContentStore, "ensure_present_many", upload)
    # A hosted add checks its token before reading the archive.
    monkeypatch.setenv("XORQ_CATALOG_TOKEN", "write-token")
    monkeypatch.setenv("XORQ_CATALOG_TOKEN_SERVICE_URL", service_url)

    Replayer(from_catalog=source).replay(target)

    target_entry = target.get_catalog_entry(source_entry.name)
    pointer_path = target.backend.entry_tracked_path(target_entry.catalog_path)
    source_bytes = source_entry.catalog_path.read_bytes()
    sha256 = compute_sha256(source_entry.catalog_path)
    key = compute_content_key(catalog_id, sha256)

    assert target.list() == [source_entry.name]
    assert target_entry.sidecar_metadata == source_entry.sidecar_metadata
    assert parse_pointer(pointer_path, canonical=True) == (sha256, len(source_bytes))
    assert target_entry.catalog_path.read_bytes() == source_bytes
    assert uploaded == {key: (source_bytes, sha256)}


def test_replay_to_presigned_target_needs_a_token_before_reading_archives(
    tmp_path, monkeypatch
):
    source = Catalog(backend=GitBackend(repo=Catalog.init_repo_path(tmp_path / "src")))
    source.add(xo.memtable({"value": [1, 2, 3]}))
    service_url = "http://127.0.0.1:8765/"
    config = PresignedContentStoreConfig(
        catalog_id=str(uuid.uuid4()), service_url=service_url
    )
    target_repo = Catalog.init_repo_path(
        tmp_path / "target", content_store_config=config
    )
    target_repo.create_remote("origin", f"{service_url}alice/replay.git")
    target = Catalog(
        backend=GitPointerBackend.from_repo(
            target_repo,
            cache=ContentCache(cache_dir=tmp_path / "cache", max_bytes=10**9),
        )
    )
    monkeypatch.delenv("XORQ_CATALOG_TOKEN", raising=False)

    def refuse(*args):
        raise AssertionError("read an archive before checking the token")

    monkeypatch.setattr("xorq.catalog.backend.copy_and_digest", refuse)

    with pytest.raises(ContentStoreError, match="XORQ_CATALOG_TOKEN is required"):
        Replayer(from_catalog=source).replay(target)


def test_rebuild_preserves_composed_from_linkage(source_catalog, target_path):
    catalog, source_entry, transform_entry, bound_entry = source_catalog
    target = _replay_rebuild(catalog, target_path)

    new_bound = target.get_catalog_entry("bound1", maybe_alias=True)
    new_source = target.get_catalog_entry("my-source", maybe_alias=True)
    new_transform = target.get_catalog_entry("my-transform", maybe_alias=True)

    composed_entry_names = {c["entry_name"] for c in new_bound.composed_from}
    assert new_source.name in composed_entry_names
    assert new_transform.name in composed_entry_names
    for name in composed_entry_names:
        assert name in target.list(), (
            f"bound composed_from refers to {name} which is not in target"
        )


def test_rebuild_rewrites_remote_expr_not_just_metadata(source_catalog, target_path):
    catalog, _source, _transform, _bound = source_catalog
    target = _replay_rebuild(catalog, target_path)

    new_source = target.get_catalog_entry("my-source", maybe_alias=True)
    new_transform = target.get_catalog_entry("my-transform", maybe_alias=True)
    new_bound = target.get_catalog_entry("bound1", maybe_alias=True)

    # Strong invariant: the rebuilt expression's recovered recipe references
    # target entries by name. ExprComposer.from_expr walks HashingTag.metadata
    # only, so this is independent of RemoteTable.name (gen_name-tainted) and
    # of remote_expr op identity (which can shift across code versions).
    recovered = ExprComposer.from_expr(new_bound.lazy_expr, target)
    assert recovered.source.name == new_source.name
    assert tuple(t.name for t in recovered.transforms) == (new_transform.name,)
    assert recovered.code is None


def test_rebuild_expr_for_target_returns_input_when_no_catalog_tags(source_catalog):
    from types import SimpleNamespace  # noqa: PLC0415

    catalog, _source, _transform, _bound = source_catalog
    # Stub a minimal source_entry so lazy_expr is a stable object; the
    # real CatalogEntry.lazy_expr reloads from zip on each access, which
    # defeats identity comparison.
    expr = xo.memtable({"x": [1, 2, 3]})
    stub = SimpleNamespace(lazy_expr=expr, catalog=catalog, name="stub")
    result = _rebuild_expr_for_target(stub, catalog, RebuildContext(rebuild=True))
    assert result is expr


def test_bind_is_hash_deterministic(source_catalog, tmpdir):
    # Use two separate catalogs: re-adding the same content into one catalog
    # would raise (exist_ok=False) or no-op against the existing entry, so a
    # second add can't independently reveal the hash. Scratch catalogs
    # populated with the same source and transform will produce matching
    # hashes iff bind() is deterministic.
    _, source_entry, transform_entry, _ = source_catalog
    a_cat = Catalog.from_repo_path(Path(tmpdir).joinpath("det-a"), init=True)
    a_src = a_cat.add(source_entry.lazy_expr)
    a_tr = a_cat.add(transform_entry.lazy_expr)
    a = a_cat.add(bind(a_src, a_tr))
    b_cat = Catalog.from_repo_path(Path(tmpdir).joinpath("det-b"), init=True)
    b_src = b_cat.add(source_entry.lazy_expr)
    b_tr = b_cat.add(transform_entry.lazy_expr)
    b = b_cat.add(bind(b_src, b_tr))
    assert a.name == b.name, (
        "bind() is non-deterministic; gen_name is leaking into entry hash"
    )


def test_rebuild_matches_fresh_bind(source_catalog, target_path, tmpdir):
    catalog, *_ = source_catalog
    target = _replay_rebuild(catalog, target_path)

    new_source = target.get_catalog_entry("my-source", maybe_alias=True)
    new_transform = target.get_catalog_entry("my-transform", maybe_alias=True)
    new_bound = target.get_catalog_entry("bound1", maybe_alias=True)

    # Re-add into a SCRATCH catalog so add()'s exist_ok-collision behavior
    # cannot mask a name mismatch. Sanity-check that source/transform hash
    # is content-pure first; otherwise the bind comparison below is moot.
    # Aliases must match too: _make_source_tag falls back to the first
    # alias of the source entry, and rebuild pins that alias explicitly.
    scratch = Catalog.from_repo_path(Path(tmpdir).joinpath("scratch"), init=True)
    scratch_source = scratch.add(new_source.lazy_expr, aliases=("my-source",))
    scratch_transform = scratch.add(new_transform.lazy_expr, aliases=("my-transform",))
    assert scratch_source.name == new_source.name
    assert scratch_transform.name == new_transform.name

    fresh = bind(scratch_source, scratch_transform)
    fresh_entry = scratch.add(fresh)
    assert fresh_entry.name == new_bound.name


def test_rebuild_chained_bind_of_bind(tmpdir):
    repo = Catalog.init_repo_path(Path(tmpdir).joinpath("src"))
    catalog = Catalog(backend=GitBackend(repo=repo))
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    source_entry = catalog.add(source_expr, aliases=("my-source",))

    # First transform keeps schema (filter + select).
    u1 = ops.UnboundTable(name="p1", schema=source_expr.schema()).to_expr()
    t1 = u1.filter(u1.amount > 0).select("user_id", "amount")
    t1_entry = catalog.add(t1, aliases=("t1",))

    # Second transform keeps schema too.
    u2 = ops.UnboundTable(name="p2", schema=source_expr.schema()).to_expr()
    t2 = u2.select("user_id", "amount")
    t2_entry = catalog.add(t2, aliases=("t2",))

    # bound1 = bind(source, t1); bound2 = bind(bound1_as_source, t2) via a
    # fresh source entry. The interesting case is chained transforms in
    # one bind() call, which ExprComposer handles as transforms=(t1, t2).
    bound = bind(source_entry, t1_entry, t2_entry)
    catalog.add(bound, aliases=("chained",))

    target = _replay_rebuild(catalog, Path(tmpdir).joinpath("tgt"))
    new_chained = target.get_catalog_entry("chained", maybe_alias=True)
    new_source = target.get_catalog_entry("my-source", maybe_alias=True)
    new_t1 = target.get_catalog_entry("t1", maybe_alias=True)
    new_t2 = target.get_catalog_entry("t2", maybe_alias=True)

    recovered = ExprComposer.from_expr(new_chained.lazy_expr, target)
    assert recovered.source.name == new_source.name
    assert tuple(t.name for t in recovered.transforms) == (new_t1.name, new_t2.name)
    assert recovered.code is None


def test_rebuild_code_only_composition(tmpdir):
    repo = Catalog.init_repo_path(Path(tmpdir).joinpath("src"))
    catalog = Catalog(backend=GitBackend(repo=repo))
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    source_entry = catalog.add(source_expr, aliases=("my-source",))

    composed = ExprComposer(
        source=source_entry,
        code="source.filter(source.amount > 0)",
    )
    catalog.add(composed.expr, aliases=("code-only",))

    target = _replay_rebuild(catalog, Path(tmpdir).joinpath("tgt"))
    new_code_only = target.get_catalog_entry("code-only", maybe_alias=True)
    new_source = target.get_catalog_entry("my-source", maybe_alias=True)

    # (a) rebuilt entry has a CODE tag with the expected code metadata
    code_tags = tuple(
        ht
        for ht in walk_nodes(HashingTag, new_code_only.lazy_expr)
        if ht.metadata.get("tag") == CatalogTag.CODE
    )
    assert len(code_tags) == 1
    assert code_tags[0].metadata["code"] == "source.filter(source.amount > 0)"

    # (b) every catalog-tag entry_name is in target.list()
    tag_names = {
        ht.metadata["entry_name"]
        for ht in walk_nodes(HashingTag, new_code_only.lazy_expr)
        if ht.metadata.get("tag") in frozenset(CatalogTag)
        and ht.metadata.get("entry_name")
    }
    assert tag_names <= set(target.list())

    # (c) recovered recipe matches
    recovered = ExprComposer.from_expr(new_code_only.lazy_expr, target)
    assert recovered.source.name == new_source.name
    assert recovered.transforms == ()
    assert recovered.code == "source.filter(source.amount > 0)"


def test_rebuild_source_transform_code_composition(source_catalog, target_path):
    catalog, source_entry, transform_entry, _bound = source_catalog

    composed = ExprComposer(
        source=source_entry,
        transforms=(transform_entry,),
        code="source.select('user_id')",
    )
    catalog.add(composed.expr, aliases=("full-recipe",))

    target = _replay_rebuild(catalog, target_path)
    new_full = target.get_catalog_entry("full-recipe", maybe_alias=True)
    new_source = target.get_catalog_entry("my-source", maybe_alias=True)
    new_transform = target.get_catalog_entry("my-transform", maybe_alias=True)

    code_tags = tuple(
        ht
        for ht in walk_nodes(HashingTag, new_full.lazy_expr)
        if ht.metadata.get("tag") == CatalogTag.CODE
    )
    assert len(code_tags) == 1
    assert code_tags[0].metadata["code"] == "source.select('user_id')"

    tag_names = {
        ht.metadata["entry_name"]
        for ht in walk_nodes(HashingTag, new_full.lazy_expr)
        if ht.metadata.get("tag") in frozenset(CatalogTag)
        and ht.metadata.get("entry_name")
    }
    assert tag_names <= set(target.list())

    recovered = ExprComposer.from_expr(new_full.lazy_expr, target)
    assert recovered.source.name == new_source.name
    assert tuple(t.name for t in recovered.transforms) == (new_transform.name,)
    assert recovered.code == "source.select('user_id')"


def _negate_amount(expr):
    return expr.mutate(amount=-expr.amount)


def _interior_ops(source_entry, transform_entry):
    """Ops of the user's own between the source tag and the transform."""
    return bind(_negate_amount(source_entry.catalog.load("my-source")), transform_entry)


def _interior_ops_over_into_backend(source_entry, transform_entry):
    """The same, over a RemoteTable of the user's own: it wraps the source tag
    exactly as the one bind() adds does, so the tags alone look like a chain."""
    loaded = source_entry.catalog.load("my-source")
    return bind(_negate_amount(loaded.into_backend(xo.connect())), transform_entry)


def _interior_ops_between_transforms(source_entry, transform_entry):
    return bind(_negate_amount(bind(source_entry, transform_entry)), transform_entry)


def _interior_ops_under_code(source_entry, transform_entry):
    code = "source.filter(source.amount < -15)"
    inner = _negate_amount(bind(source_entry, transform_entry))
    return inner.filter(inner.amount < -15).hashing_tag(CatalogTag.CODE, code=code)


def _edited_transform_step(source_entry, transform_entry):
    """An op inside the transform's step differs from the transform entry's."""
    bound = bind(source_entry, transform_entry)
    (step_filter,) = walk_nodes(ops.Filter, bound)
    edited = step_filter.to_expr().limit(1).op()
    return replace_nodes(
        lambda node, kwargs: (
            edited
            if node is step_filter
            else node.__recreate__(kwargs)
            if kwargs
            else node
        ),
        bound,
    ).to_expr()


@pytest.fixture
def signed_catalog(tmp_path):
    """A source and a transform that keeps every row whatever its sign."""
    repo = Catalog.init_repo_path(tmp_path / "signed-repo")
    catalog = Catalog(backend=GitBackend(repo=repo))
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    source_entry = catalog.add(source_expr, aliases=("my-source",))
    unbound = ops.UnboundTable(name="p", schema=source_expr.schema()).to_expr()
    transform_entry = catalog.add(
        unbound.filter(unbound.user_id > 0).select("user_id", "amount"),
        aliases=("my-transform",),
    )
    return catalog, source_entry, transform_entry


@pytest.mark.parametrize(
    "compose",
    (
        _interior_ops,
        _interior_ops_over_into_backend,
        _interior_ops_between_transforms,
        _interior_ops_under_code,
        _edited_transform_step,
    ),
)
def test_rebuild_keeps_ops_the_recipe_does_not_name(
    signed_catalog, target_path, compose
):
    catalog, source_entry, transform_entry = signed_catalog
    entry = catalog.add(compose(source_entry, transform_entry), aliases=("composed",))
    expected = entry.load_expr().execute().sort_values("user_id", ignore_index=True)
    plain = bind(source_entry, transform_entry).execute()
    assert not expected.equals(plain.sort_values("user_id", ignore_index=True))

    target = _replay_rebuild(catalog, target_path)
    rebuilt = target.get_catalog_entry("composed", maybe_alias=True)
    actual = rebuilt.load_expr().execute().sort_values("user_id", ignore_index=True)
    pd.testing.assert_frame_equal(actual, expected)
    assert rebuilt.name == entry.name


def test_rebuild_composition_over_a_composed_entry(source_catalog, target_path):
    """The source entry is itself composed, so its own catalog tags sit under
    the outer source tag."""
    catalog, _source, _transform, bound_entry = source_catalog
    unbound = ops.UnboundTable(
        name="p", schema=bound_entry.lazy_expr.schema()
    ).to_expr()
    doubled = catalog.add(
        unbound.mutate(doubled=unbound.amount * 2), aliases=("doubled",)
    )
    entry = catalog.add(bind(bound_entry, doubled), aliases=("nested",))

    target = _replay_rebuild(catalog, target_path)
    rebuilt = target.get_catalog_entry("nested", maybe_alias=True)
    assert rebuilt.name == entry.name
    assert {c["entry_name"] for c in rebuilt.composed_from} <= set(target.list())
    pd.testing.assert_frame_equal(
        rebuilt.load_expr().execute(), entry.load_expr().execute()
    )


def _catalog_entry_names(expr):
    return {
        ht.metadata["entry_name"]
        for ht in walk_nodes(HashingTag, expr)
        if ht.metadata.get("tag") in frozenset(CatalogTag)
        and ht.metadata.get("entry_name")
    }


def _sorted_rows(expr):
    return sorted(expr.execute().itertuples(index=False, name=None))


def _register_threshold_handler(threshold, override=False):
    def reemit(tag_node, rebuild_subexpr):
        inner = rebuild_subexpr(tag_node.parent.to_expr())
        return inner.filter(inner.amount > threshold)

    register_tag_handler(
        TagHandler(
            tag_names=("threshold_handler",),
            extract_metadata=lambda tag_node: {"type": "threshold_handler"},
            reemit=reemit,
        ),
        override=override,
    )


def _compose_two(source, transform, _outer):
    return bind(source, transform)


def _compose_with_code(source, transform, _outer):
    code = "source.mutate(tripled=source.amount * 3)"
    return ExprComposer(source=source, transforms=(transform,), code=code).expr


def _compose_code_over_composed(source, transform, outer):
    composed = source.catalog.add(bind(source, transform), aliases=("inner",))
    code = "source.mutate(tripled=source.doubled * 3)"
    return ExprComposer(source=composed, transforms=(outer,), code=code).expr


@pytest.mark.parametrize("changed", ("source", "transform"))
@pytest.mark.parametrize(
    "compose", (_compose_two, _compose_with_code, _compose_code_over_composed)
)
def test_rebuild_carries_a_changed_entry_into_a_composition(
    tmp_path, saved_registry, compose, changed
):
    """The entry's own rebuild changes its rows and its name; the composition
    over it must follow in both."""
    _register_threshold_handler(0)
    catalog = Catalog.from_repo_path(tmp_path / "src", init=True)
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    unbound = ops.UnboundTable(name="p", schema=source_expr.schema()).to_expr()
    outer = catalog.add(unbound.mutate(doubled=unbound.amount * 2), aliases=("outer",))
    tagged = {"source": source_expr, "transform": unbound}
    tagged[changed] = tagged[changed].tag("threshold_handler")
    source = catalog.add(tagged["source"], aliases=("s",))
    transform = catalog.add(
        tagged["transform"].select("user_id", "amount"), aliases=("t",)
    )
    entry = catalog.add(compose(source, transform, outer), aliases=("composed",))
    assert len(_sorted_rows(entry.load_expr())) == 3

    _register_threshold_handler(15, override=True)
    target = _replay_rebuild(catalog, tmp_path / "tgt")
    rebuilt = target.get_catalog_entry("composed", maybe_alias=True)

    assert [row[0] for row in _sorted_rows(rebuilt.load_expr())] == [2, 3]
    old_name = {"source": source, "transform": transform}[changed].name
    assert old_name not in target.list()
    names = _catalog_entry_names(rebuilt.lazy_expr)
    assert names and names <= set(target.list())
    assert {c["entry_name"] for c in rebuilt.composed_from} <= set(target.list())


def _own_connection(_path):
    return None


def _in_memory_connection(_path):
    return xo.connect()


def _same_file_connection(path):
    """Another connection of the entry's own profile."""
    return xo.duckdb.connect(str(path))


@pytest.mark.parametrize(
    "make_con, n_connections",
    (
        (_own_connection, 1),
        (_in_memory_connection, 2),
        (_same_file_connection, 2),
    ),
)
def test_rebuild_keeps_the_connections_of_a_composition(
    tmp_path, make_con, n_connections
):
    # a name per case: pytest reuses tmp_path's, and duckdb keeps the first
    # case's database open in this process
    path = tmp_path / f"t-{make_con.__name__}.duckdb"
    con = xo.duckdb.connect(str(path))
    con.create_table("t", pd.DataFrame({"amount": [10.0, 20.0]}))
    # closing writes the file, which moves the table's cache key: do it first
    con.disconnect()
    table = xo.duckdb.connect(str(path)).table("t")
    catalog = Catalog.from_repo_path(tmp_path / "src", init=True)
    source = catalog.add(table, aliases=("s",))
    unbound = ops.UnboundTable(name="p", schema=table.schema()).to_expr()
    transform = catalog.add(unbound.filter(unbound.amount > 15), aliases=("t",))
    bound = bind(source, transform, con=make_con(path))
    entry = catalog.add(bound, aliases=("c",))

    target = _replay_rebuild(catalog, tmp_path / "tgt")
    rebuilt = target.get_catalog_entry("c", maybe_alias=True)
    assert rebuilt.name == entry.name
    loaded = rebuilt.load_expr()
    assert len({id(source) for source in find_all_sources(loaded)}) == n_connections
    assert _sorted_rows(loaded.ls.fused) == [(20.0,)]


def test_rebuild_source_tag_over_no_remote_table(tmp_path):
    """A source tag written by hand, without the RemoteTable ``bind`` adds."""
    catalog = Catalog.from_repo_path(tmp_path / "src", init=True)
    expr = xo.memtable({"amount": [10.0, 20.0]})
    source = catalog.add(expr, aliases=("s",))
    tagged = expr.hashing_tag(CatalogTag.SOURCE, entry_name=source.name, alias="s")
    catalog.add(tagged, aliases=("tagged",))

    target = _replay_rebuild(catalog, tmp_path / "tgt")
    rebuilt = target.get_catalog_entry("tagged", maybe_alias=True)
    assert _sorted_rows(rebuilt.load_expr()) == [(10.0,), (20.0,)]


def test_rebuild_keeps_a_plain_entry_lazy(tmp_path, monkeypatch):
    """A plain entry is rebuilt without connecting to its backend."""
    path = tmp_path / "t.duckdb"
    con = xo.duckdb.connect(str(path))
    con.create_table("t", pd.DataFrame({"amount": [10.0, 20.0]}))
    con.disconnect()
    catalog = Catalog.from_repo_path(tmp_path / "src", init=True)
    catalog.add(xo.duckdb.connect(str(path)).table("t"), aliases=("s",))
    lazy_args = []
    get_con = Profile.get_con

    def recording_get_con(self, lazy=False, **kwargs):
        lazy_args.append(lazy)
        return get_con(self, lazy=lazy, **kwargs)

    monkeypatch.setattr(Profile, "get_con", recording_get_con)
    _replay_rebuild(catalog, tmp_path / "tgt")
    assert lazy_args and all(lazy_args)


def test_rebuild_keeps_the_alias_a_source_was_loaded_under(signed_catalog, target_path):
    catalog, source_entry, transform_entry = signed_catalog
    catalog.add_alias(source_entry.name, "my-source-2")
    loaded = catalog.load("my-source-2")
    entry = catalog.add(bind(_negate_amount(loaded), transform_entry), aliases=("c",))

    target = _replay_rebuild(catalog, target_path)
    assert target.get_catalog_entry("c", maybe_alias=True).name == entry.name


def _two_steps(loaded, transform):
    return bind(loaded, transform), bind(_negate_amount(loaded), transform)


def _source_and_a_step(loaded, transform):
    return loaded, bind(_negate_amount(loaded), transform)


def _two_into_backends(loaded, _transform):
    con = xo.connect()
    return loaded.into_backend(con), _negate_amount(loaded).into_backend(con)


def _two_caches(loaded, _transform):
    return loaded.cache(), _negate_amount(loaded).cache()


def _a_step_and_a_step_over_it(loaded, transform):
    step = bind(loaded, transform)
    return step, bind(_negate_amount(step), transform)


@pytest.mark.parametrize(
    "split",
    (
        _two_steps,
        _source_and_a_step,
        _two_into_backends,
        _two_caches,
        _a_step_and_a_step_over_it,
    ),
)
def test_rebuild_rebuilds_every_use_of_a_shared_source(tmp_path, saved_registry, split):
    """One loaded source reached twice, whose own rebuild drops a row: every
    use must take the rebuilt source, or the left join keeps the dropped row."""
    _register_threshold_handler(0)
    catalog = Catalog.from_repo_path(tmp_path / "src", init=True)
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    catalog.add(source_expr.tag("threshold_handler"), aliases=("s",))
    unbound = ops.UnboundTable(name="p", schema=source_expr.schema()).to_expr()
    transform = catalog.add(
        unbound.filter(unbound.user_id > 0).select("user_id", "amount"),
        aliases=("t",),
    )
    plain, negated = split(catalog.load("s"), transform)
    plain = plain.rename(amount2="amount")
    catalog.add(plain.join(negated, "user_id", how="left"), aliases=("c",))

    _register_threshold_handler(15, override=True)
    target = _replay_rebuild(catalog, tmp_path / "tgt")
    rebuilt = target.get_catalog_entry("c", maybe_alias=True)
    assert _catalog_entry_names(rebuilt.lazy_expr) <= set(target.list())
    assert {c["entry_name"] for c in rebuilt.composed_from} <= set(target.list())
    assert sorted(rebuilt.load_expr().execute()["user_id"]) == [2, 3]


@pytest.mark.parametrize("outer_first", (False, True))
def test_rebuild_rebuilds_a_tag_once_however_often_it_occurs(
    tmp_path, saved_registry, monkeypatch, outer_first
):
    """A step used beside a step over it: the inner step occurs twice, and
    in one join order the walk selects it before the step over it."""
    _register_threshold_handler(0)
    catalog = Catalog.from_repo_path(tmp_path / "src", init=True)
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    catalog.add(source_expr.tag("threshold_handler"), aliases=("s",))
    unbound = ops.UnboundTable(name="p", schema=source_expr.schema()).to_expr()
    transform = catalog.add(
        unbound.filter(unbound.user_id > 0).select("user_id", "amount"),
        aliases=("t",),
    )
    plain, negated = _a_step_and_a_step_over_it(catalog.load("s"), transform)
    plain = plain.rename(amount2="amount")
    joined = (
        negated.join(plain, "user_id", how="right")
        if outer_first
        else plain.join(negated, "user_id", how="left")
    )
    catalog.add(joined, aliases=("c",))
    rebuilt_tags = []
    rebuild_catalog_tag = replay._rebuild_catalog_tag

    def recording_rebuild_catalog_tag(tag, **kwargs):
        rebuilt_tags.append(tag)
        return rebuild_catalog_tag(tag, **kwargs)

    monkeypatch.setattr(replay, "_rebuild_catalog_tag", recording_rebuild_catalog_tag)
    _replay_rebuild(catalog, tmp_path / "tgt")
    assert rebuilt_tags
    assert len(set(rebuilt_tags)) == len(rebuilt_tags)


def _register_passthrough_handler():
    def reemit(tag_node, rebuild_subexpr):
        return rebuild_subexpr(tag_node.parent.to_expr()).tag("passthrough")

    register_tag_handler(
        TagHandler(
            tag_names=("passthrough",),
            extract_metadata=lambda tag_node: {"type": "passthrough"},
            reemit=reemit,
        )
    )


@pytest.mark.parametrize("tagged_first", (False, True))
def test_rebuild_a_source_under_a_builder_tag_and_beside_it(
    tmp_path, saved_registry, tagged_first
):
    """Which of the two the walk reaches first depends on the join's order."""
    _register_threshold_handler(0)
    _register_passthrough_handler()
    catalog = Catalog.from_repo_path(tmp_path / "src", init=True)
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    catalog.add(source_expr.tag("threshold_handler"), aliases=("s",))
    loaded = catalog.load("s")
    tagged = _negate_amount(loaded).tag("passthrough")
    plain = loaded.rename(amount2="amount")
    joined = (
        tagged.join(plain, "user_id", how="right")
        if tagged_first
        else plain.join(tagged, "user_id", how="left")
    )
    catalog.add(joined, aliases=("c",))

    _register_threshold_handler(15, override=True)
    target = _replay_rebuild(catalog, tmp_path / "tgt")
    rebuilt = target.get_catalog_entry("c", maybe_alias=True)
    assert _catalog_entry_names(rebuilt.lazy_expr) <= set(target.list())
    assert sorted(rebuilt.load_expr().execute()["user_id"]) == [2, 3]


def _join_renamed(left, right, right_first):
    left = left.rename(amount2="amount")
    if right_first:
        return right.join(left, "user_id", how="right")
    return left.join(right, "user_id", how="left")


@pytest.mark.parametrize("inner_right_first", (False, True))
def test_rebuild_splices_a_tag_an_earlier_step_rebuilt(
    tmp_path: Path, saved_registry: None, inner_right_first: bool
) -> None:
    """A step over the source joined to a step over the source and a step
    over it: the source the first step's rebuild put in the memo must also
    replace the copy the walk finds only inside the later step's sibling."""
    _register_threshold_handler(0)
    catalog = Catalog.from_repo_path(tmp_path / "src", init=True)
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    catalog.add(source_expr.tag("threshold_handler"), aliases=("s",))
    unbound = ops.UnboundTable(name="p", schema=source_expr.schema()).to_expr()
    transform = catalog.add(
        unbound.filter(unbound.user_id > 0).select("user_id", "amount"),
        aliases=("t",),
    )
    loaded = catalog.load("s")
    plain = bind(loaded, transform)
    step = bind(_negate_amount(loaded), transform)
    inner = _join_renamed(loaded, step, inner_right_first).select("user_id", "amount")
    catalog.add(_join_renamed(plain, bind(inner, transform), True), aliases=("c",))

    _register_threshold_handler(15, override=True)
    target = _replay_rebuild(catalog, tmp_path / "tgt")
    rebuilt = target.get_catalog_entry("c", maybe_alias=True)
    assert _catalog_entry_names(rebuilt.lazy_expr) <= set(target.list())
    assert {c["entry_name"] for c in rebuilt.composed_from} <= set(target.list())
    assert sorted(set(rebuilt.load_expr().execute()["user_id"])) == [2, 3]


def test_rebuild_skips_a_tag_only_inside_a_selected_source(
    tmp_path: Path, saved_registry: None
) -> None:
    """A builder tag with no rebuild protocol, stored only inside a loaded
    source: replaying its own entry warns once, and the composition over the
    source must not select it again (a second warning) once the SOURCE tag
    above it is selected."""

    class Bare:
        pass

    register_tag_handler(
        TagHandler(tag_names=("test_bare",), from_tag_node=lambda tag_node: Bare())
    )
    catalog = Catalog.from_repo_path(tmp_path / "src", init=True)
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    catalog.add(source_expr.tag("test_bare"), aliases=("s",))
    loaded = catalog.load("s")
    catalog.add(loaded.filter(loaded.user_id > 1), aliases=("c",))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _replay_rebuild(catalog, tmp_path / "tgt", on_unrebuilt_builder="warn")
    messages = [
        str(w.message) for w in caught if "'test_bare' has no rebuild" in str(w.message)
    ]
    assert len(messages) == 1


def test_rebuild_preserves_outer_builder_wrapping(
    tmp_path: Path, saved_registry: None
) -> None:
    register_tag_handler(
        TagHandler(
            tag_names=("test_rebuild_builder",),
            extract_metadata=lambda tag_node: {"type": "test_rebuild_builder"},
        )
    )

    # Build a fresh catalog that has no pre-existing bound entry. Tag is
    # transparent to dask.tokenize, so composed.tag(...) and composed hash
    # to the same entry name; if bound were pre-added, the Tag-wrapped
    # expression would collide.
    repo = Catalog.init_repo_path(tmp_path / "src")
    catalog = Catalog(backend=GitBackend(repo=repo))
    source_expr = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    source_entry = catalog.add(source_expr, aliases=("my-source",))
    unbound = ops.UnboundTable(name="p", schema=source_expr.schema()).to_expr()
    transform_entry = catalog.add(
        unbound.filter(unbound.amount > 0).select("user_id", "amount"),
        aliases=("my-transform",),
    )
    composed = bind(source_entry, transform_entry)
    builder_expr = composed.tag("test_rebuild_builder")
    catalog.add(builder_expr, aliases=("builder1",))

    target = _replay_rebuild(catalog, tmp_path / "tgt", on_unrebuilt_builder="warn")
    new_builder = target.get_catalog_entry("builder1", maybe_alias=True)
    new_source = target.get_catalog_entry("my-source", maybe_alias=True)
    new_transform = target.get_catalog_entry("my-transform", maybe_alias=True)

    # Outer wrapping preserved.
    assert new_builder.kind == ExprKind.ExprBuilder
    outer = new_builder.lazy_expr.op()
    assert isinstance(outer, Tag)
    assert outer.metadata["tag"] == "test_rebuild_builder"

    # Inner catalog refs translated. Recover recipe from the inner
    # composition subtree.
    inner_root = next(
        ht
        for ht in walk_nodes(HashingTag, new_builder.lazy_expr)
        if ht.metadata.get("tag") in frozenset(CatalogTag)
    )
    recovered = ExprComposer.from_expr(inner_root.to_expr(), target)
    assert recovered.source.name == new_source.name
    assert tuple(t.name for t in recovered.transforms) == (new_transform.name,)


def test_rebuild_pure_builder_without_catalog_refs(tmpdir, saved_registry):
    from xorq.common.utils.dasher import tokenize  # noqa: PLC0415

    register_tag_handler(
        TagHandler(
            tag_names=("test_pure_builder",),
            extract_metadata=lambda tag_node: {"type": "test_pure_builder"},
        )
    )

    repo = Catalog.init_repo_path(Path(tmpdir).joinpath("src"))
    catalog = Catalog(backend=GitBackend(repo=repo))
    # Pure builder: no catalog refs anywhere.
    raw = xo.memtable({"x": [1, 2, 3]}).tag("test_pure_builder")
    catalog.add(raw, aliases=("pure",))

    target = _replay_rebuild(
        catalog, Path(tmpdir).joinpath("tgt"), on_unrebuilt_builder="warn"
    )
    new_pure = target.get_catalog_entry("pure", maybe_alias=True)
    src_entry = catalog.get_catalog_entry("pure", maybe_alias=True)
    # Same content hash: no catalog-tag rewrite should have run.
    assert tokenize(new_pure.lazy_expr) == tokenize(src_entry.lazy_expr)
    assert new_pure.name == src_entry.name


def test_rebuild_handles_dag_shared_catalog_tag(source_catalog, target_path):
    """Same catalog-tagged subexpression reached via multiple paths in one
    rebuild input. ``walk_nodes`` dedupes by node equality, and the splice
    replaces every occurrence by equality, so both converge on the same node.

    Note: when source/transform content is unchanged, the rebuilt entry
    hashes equal the originals (content-addressing). So we can't assert
    "old names absent"; we assert "every catalog tag in the rebuilt
    expression resolves to a real target entry, with no orphans."
    """

    catalog, *_ = source_catalog
    _, _, _, bound_entry = source_catalog
    target = _replay_rebuild(catalog, target_path)

    src_to_tgt = {
        catalog.get_catalog_entry(
            alias, maybe_alias=True
        ).name: target.get_catalog_entry(alias, maybe_alias=True).name
        for alias in ("my-source", "my-transform", "bound1")
    }

    # Reference the same loaded bound expression twice so the catalog tag is
    # reached by both children of the union.
    bound = bound_entry.lazy_expr
    shared = bound.filter(bound.amount > 0).union(bound.filter(bound.amount > 1))

    ctx = RebuildContext(rebuild=True, remap=src_to_tgt)
    rebuilt = _rebuild_subexpr(shared, to_catalog=target, ctx=ctx)

    rebuilt_tag_names = {
        ht.metadata.get("entry_name")
        for ht in walk_nodes(HashingTag, rebuilt)
        if ht.metadata.get("tag") in frozenset(CatalogTag)
        and ht.metadata.get("entry_name")
    }
    assert rebuilt_tag_names, "expected at least one catalog tag in rebuilt expr"
    # Every catalog tag in the rebuilt expression points at a real target
    # entry — no orphan references.
    assert rebuilt_tag_names <= set(target.list())
    # The rebuilt expression must still execute (proves no half-spliced state).
    rebuilt.execute()


def test_rebuild_raises_when_recipe_references_unknown_target_entry(
    source_catalog, target_path
):

    catalog, _source, _transform, bound_entry = source_catalog
    target = Catalog.from_repo_path(target_path, init=True)

    op = AddEntry(entry_hash=bound_entry.name, aliases=("bound1",))
    with pytest.raises(RuntimeError, match="not been rebuilt in target"):
        op.do(catalog, target, RebuildContext(rebuild=True))


def test_rebuild_raises_when_a_transform_was_not_rebuilt_in_target(
    source_catalog, target_path
):
    """The source is in the target and the transform is not."""
    catalog, source_entry, _transform, bound_entry = source_catalog
    target = Catalog.from_repo_path(target_path, init=True)
    ctx = RebuildContext(rebuild=True)
    AddEntry(entry_hash=source_entry.name, aliases=("my-source",)).do(
        catalog, target, ctx
    )

    op = AddEntry(entry_hash=bound_entry.name, aliases=("bound1",))
    with pytest.raises(RuntimeError, match="not been rebuilt in target"):
        op.do(catalog, target, ctx)


def test_rebuild_preserves_aliases(source_catalog, target_path):
    catalog, *_ = source_catalog
    target = _replay_rebuild(catalog, target_path)

    for alias in ("my-source", "my-transform", "bound1"):
        target_entry = target.get_catalog_entry(alias, maybe_alias=True)
        assert target_entry.exists()
        assert target_entry.name in target.list()


def test_replay_fetches_cached_pointer_content_before_copying(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XORQ_CONTENT_CACHE_MAX_BYTES", str(10**9))
    source = Catalog.from_repo_path(
        tmp_path / "source",
        init=True,
        content_store_config=directory_store_config(tmp_path / "source-store"),
    )
    entry = source.add(xo.memtable({"value": [1, 2, 3]}), aliases=("source",))
    sha256, _size = parse_pointer(source.backend._pointer_path(entry.catalog_path))
    key = compute_content_key(source.backend.catalog_id, sha256)
    source.backend.cache.put(key, entry.catalog_path)
    entry.catalog_path.unlink()

    assert source.backend.cache.contains(key)
    assert not entry.is_content_local

    target = Catalog.from_repo_path(tmp_path / "target", init=True)
    AddEntry(entry_hash=entry.name, aliases=("replayed",)).do(
        source,
        target,
        RebuildContext(),
    )

    assert entry.catalog_path.exists()
    replayed = target.get_catalog_entry("replayed", maybe_alias=True)
    assert replayed.exists()
    assert replayed.catalog_path.exists()


def test_remove_entry_translates_via_remap(tmpdir):

    src_repo = Catalog.init_repo_path(Path(tmpdir).joinpath("src"))
    src = Catalog(backend=GitBackend(repo=src_repo))
    tgt_repo = Catalog.init_repo_path(Path(tmpdir).joinpath("tgt"))
    tgt = Catalog(backend=GitBackend(repo=tgt_repo))
    entry = tgt.add(xo.memtable({"a": [1]}))

    op = RemoveEntry(entry_name="OLD_HASH", aliases=())
    op.do(src, tgt, RebuildContext(rebuild=True, remap={"OLD_HASH": entry.name}))
    assert entry.name not in tgt.list()


def test_add_alias_translates_via_remap(tmpdir):

    src_repo = Catalog.init_repo_path(Path(tmpdir).joinpath("src"))
    src = Catalog(backend=GitBackend(repo=src_repo))
    tgt_repo = Catalog.init_repo_path(Path(tmpdir).joinpath("tgt"))
    tgt = Catalog(backend=GitBackend(repo=tgt_repo))
    entry = tgt.add(xo.memtable({"a": [1]}))

    op = AddAlias(alias="my-alias", entry_name="OLD_HASH")
    op.do(src, tgt, RebuildContext(rebuild=True, remap={"OLD_HASH": entry.name}))
    resolved = tgt.get_catalog_entry("my-alias", maybe_alias=True)
    assert resolved.name == entry.name


def test_rebuild_preserves_commit_metadata(source_catalog, target_path):
    catalog, *_ = source_catalog
    target = _replay_rebuild(catalog, target_path)

    src_commits = list(catalog.repo.iter_commits(reverse=True))
    tgt_commits = list(target.repo.iter_commits(reverse=True))
    assert len(src_commits) == len(tgt_commits)
    for s, t in zip(src_commits, tgt_commits):
        assert s.author.name == t.author.name
        assert s.author.email == t.author.email
        assert s.authored_date == t.authored_date


def test_rebuild_raises_on_unknown_op_touching_catalog_paths(tmpdir):
    repo = Catalog.init_repo_path(Path(tmpdir).joinpath("src"))
    catalog = Catalog(backend=GitBackend(repo=repo))
    stray = Path(repo.working_dir) / "entries" / "fake.zip"
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_text("corrupt")
    repo.index.add(["entries/fake.zip"])
    repo.index.commit("not a catalog op")

    target_path = Path(tmpdir).joinpath("target")
    target = Catalog.from_repo_path(target_path, init=True)
    replayer = Replayer(from_catalog=catalog, rebuild=True, verify=False)
    with pytest.raises(RuntimeError, match="rebuild: cannot rebuild unknown op"):
        replayer.replay(target)


def test_rebuild_applies_non_catalog_unknown_op(tmpdir):

    repo = Catalog.init_repo_path(Path(tmpdir).joinpath("src"))
    catalog = Catalog(backend=GitBackend(repo=repo))
    (Path(repo.working_dir) / "README.md").write_text("hello")
    repo.index.add(["README.md"])
    commit = repo.index.commit("add readme")

    target_path = Path(tmpdir).joinpath("target")
    target = Catalog.from_repo_path(target_path, init=True)
    op = UnknownOp(
        message="add readme",
        hexsha=commit.hexsha,
    )
    op.do(catalog, target, RebuildContext(rebuild=True))
    assert (Path(target.repo.working_dir) / "README.md").read_text() == "hello"


def test_replay_refuses_non_pristine_target(source_catalog, tmpdir):
    """Replaying into a target that already has its own catalog history would
    cause `_rewrite_noop_commits` to overwrite unrelated commits with the
    source's init metadata. Replayer must refuse before any rewriting runs.
    """
    catalog, *_ = source_catalog
    target_path = Path(tmpdir).joinpath("target-with-history")
    target = Catalog.from_repo_path(target_path, init=True)
    # Add a real entry to the target so it's no longer pristine.
    target.add(xo.memtable({"x": [1]}), aliases=("preexisting",))

    with pytest.raises(RuntimeError, match="not pristine"):
        Replayer(from_catalog=catalog).replay(target)


def test_rebuild_applies_changed_reemit(tmpdir, saved_registry):
    """Simulate a code change between catalog.add and replay --rebuild: swap
    the handler's reemit so it produces a different (but schema-compatible)
    expression. Asserts (a) the rebuilt entry has a new hash, (b) ``remap``
    records the old → new translation, (c) the rebuilt entry executes with
    the v2 behavior. This is the only test where rebuild is not a no-op.
    """

    # v1 handler: reemit keeps every row with amount > 0.
    def reemit_v1(tag_node, rebuild_subexpr):
        inner = tag_node.parent.to_expr()
        return inner.filter(inner.amount > 0)

    register_tag_handler(
        TagHandler(
            tag_names=("cc_handler",),
            extract_metadata=lambda tag_node: {"type": "cc_handler"},
            reemit=reemit_v1,
        )
    )

    repo = Catalog.init_repo_path(Path(tmpdir).joinpath("src"))
    catalog = Catalog(backend=GitBackend(repo=repo))
    raw = xo.memtable({"user_id": [1, 2, 3], "amount": [-5.0, 10.0, 20.0]})
    src_entry = catalog.add(raw.tag("cc_handler"), aliases=("cc",))

    # Swap to v2: same schema, different filter (> 15 instead of > 0).
    def reemit_v2(tag_node, rebuild_subexpr):
        inner = tag_node.parent.to_expr()
        return inner.filter(inner.amount > 15)

    register_tag_handler(
        TagHandler(
            tag_names=("cc_handler",),
            extract_metadata=lambda tag_node: {"type": "cc_handler"},
            reemit=reemit_v2,
        ),
        override=True,
    )

    # Drive replay manually so we can inspect the remap built during rebuild.

    target_path = Path(tmpdir).joinpath("tgt")
    target = Catalog.from_repo_path(target_path, init=True)
    replayer = Replayer(from_catalog=catalog, rebuild=True)
    ctx = RebuildContext(rebuild=True)
    for op in replayer.ops:
        op.do(catalog, target, ctx)
    target.assert_consistency()

    tgt_entry = target.get_catalog_entry("cc", maybe_alias=True)

    # (a) Entry hash changed: the rebuilt zip encodes v2's filter expression,
    #     not the stored tag wrapper, so md5sum differs from source.
    assert tgt_entry.name != src_entry.name

    # (b) Remap records the translation, and the translated name is in target.
    assert ctx.remap.get(src_entry.name) == tgt_entry.name
    assert tgt_entry.name in target.list()

    # (c) Execution reflects v2 behavior: only the single row with amount > 15.
    result = tgt_entry.expr.execute().reset_index(drop=True)
    assert list(result["amount"]) == [20.0]


def test_cli_replay_rebuild_smoke(source_catalog, tmpdir):
    catalog, *_ = source_catalog
    target = str(Path(tmpdir).joinpath("cli-target"))
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["--path", str(catalog.repo_path), "replay", target, "--rebuild"],
    )
    assert result.exit_code == 0, result.output
    target_catalog = Catalog.from_repo_path(target, init=False)
    target_catalog.assert_consistency()
    assert set(target_catalog.list_aliases()) == set(catalog.list_aliases())


def test_cli_replay_rebuild_is_not_silently_ignored(tmpdir, saved_registry):
    """Discriminating CLI test: if ``--rebuild`` were silently dropped, plain
    replay would copy the source zip byte-for-byte and the target entry's
    executed output would still match v1 behavior. Rebuild must re-emit the
    expression under the v2 handler, so the target executes with v2 rows.
    """

    def reemit_v1(tag_node, rebuild_subexpr):
        inner = tag_node.parent.to_expr()
        return inner.filter(inner.amount > 0)

    register_tag_handler(
        TagHandler(
            tag_names=("cli_cc_handler",),
            extract_metadata=lambda tag_node: {"type": "cli_cc_handler"},
            reemit=reemit_v1,
        )
    )

    repo = Catalog.init_repo_path(Path(tmpdir).joinpath("src"))
    source = Catalog(backend=GitBackend(repo=repo))
    raw = xo.memtable({"user_id": [1, 2, 3], "amount": [-5.0, 10.0, 20.0]})
    src_entry = source.add(raw.tag("cli_cc_handler"), aliases=("cli_cc",))

    def reemit_v2(tag_node, rebuild_subexpr):
        inner = tag_node.parent.to_expr()
        return inner.filter(inner.amount > 15)

    register_tag_handler(
        TagHandler(
            tag_names=("cli_cc_handler",),
            extract_metadata=lambda tag_node: {"type": "cli_cc_handler"},
            reemit=reemit_v2,
        ),
        override=True,
    )

    target_path = str(Path(tmpdir).joinpath("cli-target"))
    result = CliRunner().invoke(
        cli,
        ["--path", str(source.repo_path), "replay", target_path, "--rebuild"],
    )
    assert result.exit_code == 0, result.output

    target_catalog = Catalog.from_repo_path(target_path, init=False)
    tgt_entry = target_catalog.get_catalog_entry("cli_cc", maybe_alias=True)

    # Under plain replay the target zip equals the source zip, so the target
    # entry would have src_entry.name. Rebuild must have produced a new zip.
    assert tgt_entry.name != src_entry.name

    # Execution reflects v2 (amount > 15), not v1 (amount > 0): one row, 20.0.
    rows = tgt_entry.expr.execute()["amount"].tolist()
    assert rows == [20.0]


def test_rebuild_collision_records_remap_to_existing_entry(tmpdir, saved_registry):
    """A code change that collapses two source entries to the same content
    must not crash rebuild and must leave both remap entries pointing at the
    one surviving target entry. Without the fix, the second AddEntry's
    `to_catalog.add(...)` returned None and `new_entry.name` raised
    AttributeError; even patched, an unrecorded remap would break any later
    AddAlias for the colliding source."""

    # v1 reemit preserves the parent expression, so distinct source data
    # produces distinct rebuilt content.
    def reemit_v1(tag_node, rebuild_subexpr):
        return tag_node.parent.to_expr()

    register_tag_handler(
        TagHandler(
            tag_names=("collide_handler",),
            extract_metadata=lambda tag_node: {"type": "collide_handler"},
            reemit=reemit_v1,
        )
    )

    repo = Catalog.init_repo_path(Path(tmpdir).joinpath("src"))
    catalog = Catalog(backend=GitBackend(repo=repo))
    raw_a = xo.memtable({"user_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
    raw_b = xo.memtable({"user_id": [4, 5, 6], "amount": [40.0, 50.0, 60.0]})
    src_a = catalog.add(raw_a.tag("collide_handler"), aliases=("ca",))
    src_b = catalog.add(raw_b.tag("collide_handler"), aliases=("cb",))
    assert src_a.name != src_b.name  # distinct under v1

    # v2 reemit collapses every input to the same canonical literal. Both
    # rebuilt entries now share the same content hash.
    canonical = xo.memtable({"user_id": [0], "amount": [0.0]})

    def reemit_v2(tag_node, rebuild_subexpr):
        return canonical

    register_tag_handler(
        TagHandler(
            tag_names=("collide_handler",),
            extract_metadata=lambda tag_node: {"type": "collide_handler"},
            reemit=reemit_v2,
        ),
        override=True,
    )

    # Drive replay manually so we can inspect the remap.

    target_path = Path(tmpdir).joinpath("tgt")
    target = Catalog.from_repo_path(target_path, init=True)
    replayer = Replayer(from_catalog=catalog, rebuild=True)
    ctx = RebuildContext(rebuild=True)
    for op in replayer.ops:
        op.do(catalog, target, ctx)
    target.assert_consistency()

    tgt_a = target.get_catalog_entry("ca", maybe_alias=True)
    tgt_b = target.get_catalog_entry("cb", maybe_alias=True)
    assert tgt_a.name == tgt_b.name
    assert ctx.remap[src_a.name] == tgt_a.name
    assert ctx.remap[src_b.name] == tgt_b.name
    assert {"ca", "cb"} <= set(target.list_aliases())


def _register_filter_handler(threshold, override=False):
    def reemit(tag_node, rebuild_subexpr):
        inner = tag_node.parent.to_expr()
        return inner.filter(inner.a > threshold)

    register_tag_handler(
        TagHandler(
            tag_names=("rebased_handler",),
            extract_metadata=lambda tag_node: {"type": "rebased_handler"},
            reemit=reemit,
        ),
        override=override,
    )


@pytest.fixture
def rebased_catalog(tmp_path, saved_registry):
    # The ancestor rebuilds to a new hash (its handler changes before replay),
    # so a correct stamp must name the ancestor's target hash, not its source one.
    _register_filter_handler(0)
    catalog = Catalog(backend=GitBackend(repo=Catalog.init_repo_path(tmp_path / "src")))
    ancestor = catalog.add(
        xo.memtable({"a": [1, 2]}).tag("rebased_handler"), aliases=("old",)
    )
    with build_expr_context(xo.memtable({"a": [1, 2, 3]})) as build_path:
        stamp_rebased_from(build_path, ancestor.name)
        catalog.add(build_path, aliases=("new",))
    _register_filter_handler(1, override=True)
    return catalog


def test_rebuild_keeps_rebased_from(rebased_catalog, target_path):
    target = _replay_rebuild(rebased_catalog, target_path)

    rebased = target.get_catalog_entry("new", maybe_alias=True)
    ancestor = target.get_catalog_entry("old", maybe_alias=True)
    source_ancestor = rebased_catalog.get_catalog_entry("old", maybe_alias=True)
    assert ancestor.name != source_ancestor.name
    assert rebased.rebased_from == ancestor.name


def test_rebuild_warns_on_unreplayed_ancestor(tmp_path, target_path):
    catalog = Catalog(backend=GitBackend(repo=Catalog.init_repo_path(tmp_path / "src")))
    with build_expr_context(xo.memtable({"a": [1]})) as build_path:
        stamp_rebased_from(build_path, "not-in-this-catalog")
        catalog.add(build_path, aliases=("new",))

    descendant = catalog.get_catalog_entry("new", maybe_alias=True)
    with pytest.warns(UserWarning, match=f"{descendant.name}.*not-in-this-catalog"):
        target = _replay_rebuild(catalog, target_path)

    rebased = target.get_catalog_entry("new", maybe_alias=True)
    assert rebased.rebased_from == "not-in-this-catalog"


def test_rebuild_maps_rebased_from_through_remap(rebased_catalog, target_path):
    target = Catalog.from_repo_path(target_path, init=True)
    moved = target.add(xo.memtable({"b": [1]}))
    source = rebased_catalog.get_catalog_entry("new", maybe_alias=True)
    remap = {source.rebased_from: moved.name}

    AddEntry(entry_hash=source.name, aliases=("new",)).do(
        rebased_catalog, target, RebuildContext(rebuild=True, remap=remap)
    )

    rebased = target.get_catalog_entry("new", maybe_alias=True)
    assert rebased.rebased_from == moved.name


def test_rebuild_keeps_swapped_sources(tmp_path, target_path):
    swap = SwappedSource(SourceAt("t1", "p1"), SourceAt("t2", "p2"))
    catalog = Catalog(backend=GitBackend(repo=Catalog.init_repo_path(tmp_path / "src")))
    ancestor = catalog.add(xo.memtable({"a": [1]}), aliases=("old",))
    with build_expr_context(xo.memtable({"a": [1, 2]})) as build_path:
        stamp_rebased_from(build_path, ancestor.name, swaps=(swap,))
        catalog.add(build_path, aliases=("new",))

    target = _replay_rebuild(catalog, target_path)

    rebased = target.get_catalog_entry("new", maybe_alias=True)
    assert rebased.swapped_sources == (swap,)


def test_rebuild_names_the_entry_when_add_fails(rebased_catalog, target_path):
    target = Catalog.from_repo_path(target_path, init=True)
    source = rebased_catalog.get_catalog_entry("new", maybe_alias=True)

    with pytest.raises(RuntimeError, match=f"failed to rebuild entry '{source.name}'"):
        AddEntry(entry_hash=source.name, aliases=("a/b",)).do(
            rebased_catalog, target, RebuildContext(rebuild=True)
        )


def test_rebuild_does_not_warn_when_the_target_holds_the_ancestor(
    tmp_path, target_path
):
    target = Catalog.from_repo_path(target_path, init=True)
    ancestor = target.add(xo.memtable({"a": [1]}))
    catalog = Catalog(backend=GitBackend(repo=Catalog.init_repo_path(tmp_path / "src")))
    with build_expr_context(xo.memtable({"a": [1, 2]})) as build_path:
        stamp_rebased_from(build_path, ancestor.name)
        source = catalog.add(build_path, aliases=("new",))

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="rebuild:")
        AddEntry(entry_hash=source.name, aliases=("new",)).do(
            catalog, target, RebuildContext(rebuild=True)
        )

    rebased = target.get_catalog_entry("new", maybe_alias=True)
    assert rebased.rebased_from == ancestor.name
