"""Parse a catalog's git log into structured operations and optionally replay them.

Parses the four commit-message formats produced by xorq's Catalog API:
  - "add: {hash} (aliases {a1}, {a2}, ...)"
  - "add alias: {alias} -> {entry}"
  - "rm: {hash} (aliases {a1}, {a2}, ...)"
  - "rm alias: {alias}"

The :class:`Replayer` replays these operations in order against a target
catalog, reproducing the source catalog's state.

Rebuild mode (``rebuild=True``) re-executes each ``AddEntry`` against the
target catalog under the current code. Entries whose expression contains no
rebuildable tags are re-added from their stored ``lazy_expr``. Entries
containing rebuildable tags walk outermost-first: a ``CatalogTag`` (SOURCE /
TRANSFORM / CODE) goes through :func:`_rebuild_catalog_tag`; any other tag
registered via a ``TagHandler`` goes through the handler's rebuild protocol.
The fresh subtree is spliced back under any outer wrapping.

Rebuild protocols (see ``xorq.expr.builders.get_rebuild_dispatch``):
  1. Handler-level ``reemit`` callable on the ``TagHandler``.
  2. Domain-object ``reemit(tag_node, rebuild_subexpr)`` method
     (multi-output builders like ``FittedPipeline``).
  3. Domain-object ``with_inputs_translated(remap, to_catalog)`` +
     ``expr`` (single-output builders). No builder in xorq implements it
     now; only a test's fake builder does.
"""

from __future__ import annotations

import os
import re
import tempfile
import warnings
from contextlib import contextmanager, nullcontext
from functools import cached_property, partial

from attr import field, frozen
from attr.validators import deep_iterable, instance_of, optional

from xorq.catalog.catalog import stamp_rebased_from
from xorq.catalog.constants import CATALOG_YAML_NAME
from xorq.catalog.enums import CatalogInfix, CatalogTag, OnUnrebuiltBuilder
from xorq.catalog.expr_utils import build_expr_context


@frozen
class RebuildContext:
    """Per-replay rebuild parameters threaded through ``CatalogOp.do()``.

    A default-constructed context (``rebuild=False``, empty ``remap``) is
    what plain replay uses; rebuild mode constructs one with
    ``rebuild=True``. ``remap`` is a mutable dict: ``AddEntry`` writes
    ``old_hash -> new_hash`` entries into it during rebuild, and
    ``AddAlias`` / ``RemoveEntry`` read from it via :func:`_translate`.

    Each call to ``Replayer.replay`` constructs its own context so the
    ``remap`` dict is not shared across replays.
    """

    rebuild: bool = field(default=False, validator=instance_of(bool))
    on_unrebuilt_builder: OnUnrebuiltBuilder = field(
        default=OnUnrebuiltBuilder.RAISE,
        converter=OnUnrebuiltBuilder,
        validator=instance_of(OnUnrebuiltBuilder),
    )
    remap: dict = field(factory=dict, validator=instance_of(dict))


def _translate(name, remap):
    """Translate an old catalog name through *remap*, falling back to identity.

    Lax by design: callers that pass the result to ``to_catalog.add_alias`` /
    ``to_catalog.remove`` rely on those mutators to surface "no such entry"
    errors with full provenance. The strict equivalent on the recipe-rebuild
    path is :func:`_translated_entry`.
    """
    return remap.get(name, name)


def _translate_ancestor(descendant, ancestor, remap, to_catalog):
    """Translate *descendant*'s ``rebased_from`` *ancestor* through *remap*,
    warning when the target holds neither it nor its replayed copy: the stamp
    then keeps the source catalog's name.
    """
    translated = _translate(ancestor, remap)
    if not to_catalog.contains(translated):
        warnings.warn(
            f"rebuild: {descendant!r} was rebased from {ancestor!r}, which is "
            "not in the target; the stamp keeps its source name",
            stacklevel=2,
        )
    return translated


@contextmanager
def _tempfile_patch(patch_text):
    """Write *patch_text* to a temp file and yield its path.

    GitPython's ``repo.git.am(input=...)`` passes ``--input=`` as a flag
    instead of piping to stdin, so we write to a file and pass the path.
    """
    fd, path = tempfile.mkstemp(suffix=".patch")
    try:
        try:
            os.write(fd, patch_text.encode())
        finally:
            os.close(fd)
        yield path
    finally:
        os.unlink(path)


def _rebuild_expr_for_target(source_entry, to_catalog, ctx):
    """Return an expression for re-adding *source_entry* into *to_catalog*.

    Thin wrapper around :func:`_rebuild_subexpr` over *source_entry*'s
    ``lazy_expr``. Only tests call it: ``AddEntry.do`` loads a composition
    non-lazily instead.
    """
    return _rebuild_subexpr(
        source_entry.lazy_expr,
        to_catalog=to_catalog,
        ctx=ctx,
    )


def _translated_entry(old_name, *, remap, to_catalog):
    """The entry of *to_catalog* that *old_name* was rebuilt as."""
    new_name = _translate(old_name, remap)
    if new_name not in to_catalog.list():
        raise RuntimeError(
            f"rebuild: recipe references {old_name!r} which has not been "
            f"rebuilt in target (translated to {new_name!r}). This indicates "
            f"a reference to an entry outside the source catalog, or — "
            f"less commonly — a non-topological op ordering."
        )
    return to_catalog.get_catalog_entry(new_name)


def _source_connection(tag):
    """The ``con`` and ``con_cache`` to load the entry under SOURCE *tag* with.

    ``con`` is the connection ``bind`` put the source on, which the steps above
    it keep and which need not be the entry's own. Where it is the entry's own,
    ``con_cache`` hands it to the load: a fresh one would leave the rebuilt
    entry with two connections of one profile, so two logins.
    """
    from xorq.common.utils.graph_utils import find_all_sources  # noqa: PLC0415
    from xorq.expr.relations import RemoteTable  # noqa: PLC0415
    from xorq.ibis_yaml.compiler import profile_content_key  # noqa: PLC0415

    if not isinstance(tag.parent, RemoteTable):
        return None, None
    con = tag.parent.source
    if not any(con is source for source in find_all_sources(tag.parent.remote_expr)):
        return con, None
    profile = con._profile  # xorq-style: disable=protected-access
    # The cache alone would give the load this same con; test_replay_rebuild.py
    # does not tell the two apart.
    return con, {profile_content_key(profile): con}


def _rebuild_catalog_tag(tag, *, rebuild_subexpr, to_catalog, ctx):
    """Rebuild the subtree under a catalog tag against *to_catalog*'s entries.

    A SOURCE is loaded afresh from the entry it was rebuilt as, whatever that
    entry holds (its own compositions included). A TRANSFORM or CODE step keeps
    the ops stored under its tag, rebuilt inside, and has only its entry name
    translated. The ops are not derived again from the entry or the code the
    tag names: a step can hold ops neither has, such as a ``mutate`` between a
    loaded entry and ``bind``, and the tags do not show it.
    """
    from xorq.catalog.bind import _make_source_expr  # noqa: PLC0415

    lookup = partial(_translated_entry, remap=ctx.remap, to_catalog=to_catalog)
    metadata = dict(tag.metadata)
    match metadata.pop("tag"):
        case CatalogTag.SOURCE:
            con, con_cache = _source_connection(tag)
            return _make_source_expr(
                lookup(metadata["entry_name"]),
                con=con,
                alias=metadata.get("alias"),
                con_cache=con_cache,
            )
        case CatalogTag.TRANSFORM:
            entry = lookup(metadata["entry_name"])
            # bind() takes only unbound_expr transform entries (bind.py), so for
            # a tag bind() wrote this refresh changes nothing a test can see.
            metadata |= {"entry_name": entry.name, "kind": str(entry.kind)}
            return rebuild_subexpr(tag.parent.to_expr()).hashing_tag(
                CatalogTag.TRANSFORM, **metadata
            )
        case CatalogTag.CODE:
            return rebuild_subexpr(tag.parent.to_expr()).hashing_tag(
                CatalogTag.CODE, **metadata
            )
        case other:
            # Unreachable, and untested, while CatalogTag has only the three
            # members above: _rebuild_subexpr passes only CatalogTag tags.
            raise RuntimeError(f"rebuild: unknown catalog tag {other!r}")


def _rebuild_subexpr(expr, *, to_catalog, ctx, rebuilt=None):
    """Rebuild every outermost rebuildable tag in *expr* under current code.

    Walks tags and collects each rebuildable tag not inside one already
    selected (the walk yields a shared tag once, so one also reached inside
    a selected tag may be selected beside it). Each is rebuilt once and
    every copy of it spliced back, so parallel rebuildable
    subtrees (e.g., a ``FittedPipeline``'s training subtree reached via
    fit UDF, and its predict-input subtree reached via the direct tree
    path) all get rebuilt in one pass.

    - Catalog tag (``ExprKind.Composed``): see :func:`_rebuild_catalog_tag`.
    - Registered builder tag (``ExprKind.ExprBuilder``): dispatches via
      the handler protocol. The handler's ``reemit`` recursively
      rebuilds its own inputs via the ``rebuild_subexpr`` closure
      passed in; outer processing selects no tag found only inside it.

    *rebuilt* maps each tag rebuilt so far, under this call and the calls
    it makes, to its rebuild; a tag is rebuilt once however often it occurs.

    Returns *expr* unchanged when no rebuildable tag is found.
    """
    from xorq.common.utils.graph_utils import walk_nodes  # noqa: PLC0415
    from xorq.expr.builders import (  # noqa: PLC0415
        _get_from_tag_node_registry,
        get_rebuild_dispatch,
    )
    from xorq.expr.relations import HashingTag, Tag  # noqa: PLC0415

    catalog_tags = frozenset(CatalogTag)
    rebuilt = {} if rebuilt is None else rebuilt
    rebuild_subexpr = partial(
        _rebuild_subexpr,
        to_catalog=to_catalog,
        ctx=ctx,
        rebuilt=rebuilt,
    )

    def _is_catalog_tag(node):
        return isinstance(node, HashingTag) and node.metadata.get("tag") in catalog_tags

    def _rebuild_tag(tag):
        if tag not in rebuilt:
            fresh = _rebuild_tag_once(tag)
            # None only from a dispatch that returns None; no test has one.
            if fresh is not None:
                _assert_schema_preserved(tag, fresh)
            rebuilt[tag] = None if fresh is None else fresh.op()
        return rebuilt[tag]

    def _rebuild_tag_once(tag):
        if _is_catalog_tag(tag):
            return _rebuild_catalog_tag(
                tag, rebuild_subexpr=rebuild_subexpr, to_catalog=to_catalog, ctx=ctx
            )
        dispatch = get_rebuild_dispatch(tag)
        if dispatch is None:
            return None
        return dispatch(rebuild_subexpr, ctx.remap, to_catalog)

    # Collect outermost rebuildable tags. When a tag is selected we add its
    # whole subtree to `claimed`, so a descendant tag encountered later is
    # skipped. walk_nodes yields a node once, so a tag reached both inside a
    # selected tag and beside it can be yielded before that ancestor, and
    # then both are selected: the memo rebuilds it once, and the splice
    # replaces every copy of each. A tag yielded only inside a selected tag
    # is not selected here, so a copy of it beside that tag is replaced only
    # when the selected tag's rebuild went through rebuild_subexpr, which
    # records it in the memo. Where that rebuild does not, the copy keeps its
    # stored subtree: under a SOURCE tag, which is loaded afresh rather than
    # recursed into, or a builder on the with_inputs_translated protocol (no
    # builder in xorq is). Through catalog.load, a tag inside a loaded entry is
    # not equal to one beside it (expr.yaml names twin RemoteTables apart);
    # the copy is reached by taking a tag out of a loaded entry and reusing it.
    outermost = []
    claimed = set()
    for tag in walk_nodes((Tag, HashingTag), expr):
        if id(tag) in claimed:
            continue
        if not (_is_catalog_tag(tag) or get_rebuild_dispatch(tag) is not None):
            tag_name = tag.metadata.get("tag")
            if tag_name and tag_name in _get_from_tag_node_registry():
                msg = (
                    f"rebuild: handler for tag {tag_name!r} has no rebuild "
                    "protocol (handler.reemit, object.reemit, or "
                    "object.with_inputs_translated)"
                )
                if ctx.on_unrebuilt_builder is OnUnrebuiltBuilder.RAISE:
                    raise RuntimeError(msg)
                warnings.warn(msg, stacklevel=2)
            continue
        outermost.append(tag)
        for descendant in walk_nodes((Tag, HashingTag), tag.to_expr()):
            claimed.add(id(descendant))

    fresh = [_rebuild_tag(tag) for tag in outermost]
    if all(new is None for new in fresh):
        return expr
    # One splice, matching by equality, with every tag rebuilt so far: a loaded
    # entry holds equal but distinct copies of a tag (one per opaque
    # sub-expression), and walk_nodes yields only one of them, possibly one
    # inside a step whose own rebuild then hides it from this level. (The None
    # filter is redundant: _splice treats a None value as absent.)
    return _splice(expr, {old: new for old, new in rebuilt.items() if new is not None})


def _assert_schema_preserved(tag_node, fresh):
    """Raise ``RuntimeError`` if *fresh* has a different schema than *tag_node*'s subtree.

    Splice precondition: parents of the tag (e.g. outer builder tags that
    pre-computed schema-dependent metadata) are rebuilt by ``replace_nodes``
    on substitution, so a schema-incompatible replacement would either be
    rejected by parent validators or silently produce wrong metadata.
    """
    old_schema = tag_node.to_expr().schema()
    new_schema = fresh.schema()
    if old_schema != new_schema:
        raise RuntimeError(
            f"rebuild: schema changed for tag {tag_node.metadata.get('tag')!r}; "
            f"old: {dict(old_schema.items())}, new: {dict(new_schema.items())}. "
            "Remove and re-add the entry manually under current code."
        )


def _splice(expr, replacements):
    """Return expr with each node in *replacements* replaced, rebuilding parents.

    *replacements* maps each old node to its new one; a node is matched by
    equality, so every copy of an old node is replaced, in one
    ``replace_nodes`` walk.

    PRECONDITION: each `new` must have the same schema and node type as its
    `old`. `replace_nodes` rebuilds every parent of `old` with `new` as its
    child, so any parent validator that checks schema/type compatibility
    (e.g. builder tags that pre-computed schema-dependent metadata) will
    reject a mismatched substitution. Schema preservation is enforced by
    :func:`_assert_schema_preserved` before calling this function.
    """
    from xorq.common.utils.graph_utils import replace_nodes  # noqa: PLC0415

    # replace_nodes would replace the root through the replacer as well; this
    # only skips the walk, and no test tells the two apart.
    if (root := replacements.get(expr.op())) is not None:
        return root.to_expr()

    def replacer(node, kwargs):
        if (new := replacements.get(node)) is not None:
            return new
        if kwargs:
            return node.__recreate__(kwargs)
        return node

    return replace_nodes(replacer, expr).to_expr()


# -- Commit metadata ----------------------------------------------------------


@frozen
class CommitMetadata:
    sha: str = field(validator=instance_of(str))
    author_name: str = field(validator=instance_of(str))
    author_email: str = field(validator=instance_of(str))
    authored_date: str = field(validator=instance_of(str))
    committed_date: str = field(validator=instance_of(str))

    @contextmanager
    def git_env(self):
        """Temporarily override git author/committer env vars."""
        env_vars = {
            "GIT_AUTHOR_NAME": self.author_name,
            "GIT_AUTHOR_EMAIL": self.author_email,
            "GIT_COMMITTER_NAME": self.author_name,
            "GIT_COMMITTER_EMAIL": self.author_email,
            "GIT_AUTHOR_DATE": self.authored_date,
            "GIT_COMMITTER_DATE": self.committed_date,
        }
        old = {k: os.environ.get(k) for k in env_vars}
        os.environ.update(env_vars)
        try:
            yield
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    @staticmethod
    def _git_date(unix_ts, tz_offset_seconds):
        """Format as git-internal date: '<unix_ts> <+/-HHMM>'.

        GitPython's tz_offset is seconds west of UTC (positive = behind UTC),
        but git's date format uses the opposite convention (negative = behind).
        """
        sign = "+" if tz_offset_seconds < 0 else "-"
        total_minutes = abs(tz_offset_seconds) // 60
        hours, minutes = divmod(total_minutes, 60)
        return f"{unix_ts} {sign}{hours:02d}{minutes:02d}"

    @classmethod
    def from_commit(cls, commit):
        return cls(
            sha=str(commit.hexsha),
            author_name=str(commit.author),
            author_email=commit.author.email,
            authored_date=cls._git_date(commit.authored_date, commit.author_tz_offset),
            committed_date=cls._git_date(
                commit.committed_date, commit.committer_tz_offset
            ),
        )


# -- Operation types ----------------------------------------------------------

_ADD_RE = re.compile(r"^add: (?P<hash>[a-f0-9]+)(?:\s+\(aliases\s+(?P<aliases>.+)\))?$")
_ADD_ALIAS_RE = re.compile(r"^add alias: (?P<alias>.+?) -> (?P<entry>.+)$")
_RM_RE = re.compile(r"^rm: (?P<hash>[a-f0-9]+)(?:\s+\(aliases\s+(?P<aliases>.+)\))?$")
_RM_ALIAS_RE = re.compile(r"^rm alias: (?P<alias>.+)$")


def _make_commit_metadata_field():
    return field(
        default=None,
        validator=optional(instance_of(CommitMetadata)),
    )


def _parse_aliases(raw):
    if raw:
        return tuple(a.strip() for a in raw.split(","))
    return ()


def _changed_paths(commit):
    """Return the set of file paths changed by a commit."""
    if not commit.parents:
        # initial commit: all files are new
        return {item.path for item in commit.tree.traverse()}
    parent = commit.parents[0]
    return {diff.b_path or diff.a_path for diff in parent.diff(commit)}


_CATALOG_PREFIXES = tuple(f"{infix.value}/" for infix in CatalogInfix)


def _is_catalog_path(path):
    """True iff *path* is a catalog-managed path (catalog.yaml or under a catalog infix)."""
    if path == CATALOG_YAML_NAME:
        return True
    return any(path.startswith(prefix) for prefix in _CATALOG_PREFIXES)


@frozen
class InitCatalog:
    """First commit: bare repo initialization."""

    message: str = field(validator=instance_of(str))
    commit_metadata: CommitMetadata | None = _make_commit_metadata_field()

    def __str__(self):
        sha = self.commit_metadata.sha[:8] if self.commit_metadata else "--------"
        return f"[init]  {sha}  {self.message}"

    def do(self, from_catalog, to_catalog, ctx):
        pass

    @staticmethod
    def verify_commit(commit):
        assert not commit.parents, f"InitCatalog commit {commit.hexsha[:8]} has parents"

    @classmethod
    def from_commit(cls, commit):
        msg = commit.message.strip()
        if msg == "initial commit":
            return cls(message=msg, commit_metadata=CommitMetadata.from_commit(commit))
        return None


@frozen
class AddCatalogYAML:
    """Second commit: catalog.yaml creation."""

    message: str = field(validator=instance_of(str))
    commit_metadata: CommitMetadata | None = _make_commit_metadata_field()

    def __str__(self):
        sha = self.commit_metadata.sha[:8] if self.commit_metadata else "--------"
        return f"[init]  {sha}  {self.message}"

    def do(self, from_catalog, to_catalog, ctx):
        pass

    @staticmethod
    def verify_commit(commit):
        paths = _changed_paths(commit)
        assert any(
            p == CATALOG_YAML_NAME or p.endswith(CATALOG_YAML_NAME) for p in paths
        ), (
            f"AddCatalogYAML commit {commit.hexsha[:8]} did not touch {CATALOG_YAML_NAME}: {paths}"
        )

    @classmethod
    def from_commit(cls, commit):
        msg = commit.message.strip()
        if msg.startswith("add catalog"):
            return cls(message=msg, commit_metadata=CommitMetadata.from_commit(commit))
        return None


@frozen
class AddEntry:
    """catalog.add(build_dir, aliases=(...))"""

    entry_hash: str = field(validator=instance_of(str))
    aliases: tuple[str, ...] = field(
        validator=deep_iterable(
            member_validator=instance_of(str),
            iterable_validator=instance_of(tuple),
        )
    )
    commit_metadata: CommitMetadata | None = _make_commit_metadata_field()

    def __str__(self):
        sha = self.commit_metadata.sha[:8] if self.commit_metadata else "--------"
        alias_str = ", ".join(self.aliases) if self.aliases else "(none)"
        return f"[add]   {sha}  entry={self.entry_hash}  aliases=[{alias_str}]"

    def do(self, from_catalog, to_catalog, ctx):
        if not ctx.rebuild:
            catalog_entry = from_catalog.get_catalog_entry(self.entry_hash)
            if not catalog_entry.is_content_local:
                catalog_entry.fetch()
            to_catalog.add(
                catalog_entry.catalog_path,
                sync=False,
                aliases=self.aliases,
                exist_ok=True,
            )
            return

        source_entry = from_catalog.get_catalog_entry(self.entry_hash)
        try:
            # A composition loads its sources, so it connects anyway. Loaded lazily,
            # its steps would hold a connection's proxy beside the connection
            # itself, and the build would record the two as two profiles.
            expr = _rebuild_subexpr(
                source_entry.load_expr(lazy=not source_entry.composed_from),
                to_catalog=to_catalog,
                ctx=ctx,
            )
            with build_expr_context(expr, relocate_reads=True) as build_path:
                # A fresh build records no ancestor: stamp it, under its target name.
                if (ancestor := source_entry.rebased_from) is not None:
                    stamp_rebased_from(
                        build_path,
                        _translate_ancestor(
                            source_entry.name, ancestor, ctx.remap, to_catalog
                        ),
                        swaps=source_entry.swapped_sources,
                    )
                new_entry = to_catalog.add(
                    build_path,
                    sync=False,
                    aliases=self.aliases,
                    exist_ok=True,
                )
        except Exception as e:
            raise RuntimeError(
                f"rebuild: failed to rebuild entry {source_entry.name!r}: {e}"
            ) from e
        ctx.remap[self.entry_hash] = new_entry.name

    def verify_commit(self, commit):
        paths = _changed_paths(commit)
        entry_prefix = f"{CatalogInfix.ENTRY}/{self.entry_hash}"
        assert any(p.startswith(entry_prefix) for p in paths), (
            f"AddEntry commit {commit.hexsha[:8]} has no changes under {entry_prefix}: {paths}"
        )
        for alias in self.aliases:
            alias_prefix = f"{CatalogInfix.ALIAS}/{alias}"
            assert any(p.startswith(alias_prefix) for p in paths), (
                f"AddEntry commit {commit.hexsha[:8]} missing alias {alias!r} under {alias_prefix}: {paths}"
            )

    @classmethod
    def from_commit(cls, commit):
        msg = commit.message.strip()
        if m := _ADD_RE.match(msg):
            return cls(
                entry_hash=m["hash"],
                aliases=_parse_aliases(m["aliases"]),
                commit_metadata=CommitMetadata.from_commit(commit),
            )
        return None


@frozen
class AddAlias:
    """catalog.add_alias(entry, alias)"""

    alias: str = field(validator=instance_of(str))
    entry_name: str = field(validator=instance_of(str))
    commit_metadata: CommitMetadata | None = _make_commit_metadata_field()

    def __str__(self):
        sha = self.commit_metadata.sha[:8] if self.commit_metadata else "--------"
        return f"[alias] {sha}  {self.alias} -> {self.entry_name}"

    def do(self, from_catalog, to_catalog, ctx):
        # _translate falls through to identity on an empty remap, so the same
        # call works in plain replay (ctx.remap is empty) and rebuild mode.
        to_catalog.add_alias(
            _translate(self.entry_name, ctx.remap), self.alias, sync=False
        )

    def verify_commit(self, commit):
        paths = _changed_paths(commit)
        alias_prefix = f"{CatalogInfix.ALIAS}/{self.alias}"
        assert any(p.startswith(alias_prefix) for p in paths), (
            f"AddAlias commit {commit.hexsha[:8]} missing {alias_prefix}: {paths}"
        )

    @classmethod
    def from_commit(cls, commit):
        msg = commit.message.strip()
        if m := _ADD_ALIAS_RE.match(msg):
            return cls(
                alias=m["alias"],
                entry_name=m["entry"],
                commit_metadata=CommitMetadata.from_commit(commit),
            )
        return None


@frozen
class RemoveEntry:
    """catalog.remove(entry) -- removes entry and its aliases."""

    entry_name: str = field(validator=instance_of(str))
    aliases: tuple[str, ...] = field(
        validator=deep_iterable(
            member_validator=instance_of(str),
            iterable_validator=instance_of(tuple),
        )
    )
    commit_metadata: CommitMetadata | None = _make_commit_metadata_field()

    def __str__(self):
        sha = self.commit_metadata.sha[:8] if self.commit_metadata else "--------"
        alias_str = ", ".join(self.aliases) if self.aliases else "(none)"
        return f"[rm]    {sha}  entry={self.entry_name}  aliases=[{alias_str}]"

    def do(self, from_catalog, to_catalog, ctx):
        to_catalog.remove(_translate(self.entry_name, ctx.remap), sync=False)

    def verify_commit(self, commit):
        paths = _changed_paths(commit)
        entry_prefix = f"{CatalogInfix.ENTRY}/{self.entry_name}"
        assert any(p.startswith(entry_prefix) for p in paths), (
            f"RemoveEntry commit {commit.hexsha[:8]} has no changes under {entry_prefix}: {paths}"
        )

    @classmethod
    def from_commit(cls, commit):
        msg = commit.message.strip()
        if m := _RM_RE.match(msg):
            return cls(
                entry_name=m["hash"],
                aliases=_parse_aliases(m["aliases"]),
                commit_metadata=CommitMetadata.from_commit(commit),
            )
        return None


@frozen
class RemoveAlias:
    """CatalogAlias.remove()"""

    alias: str = field(validator=instance_of(str))
    commit_metadata: CommitMetadata | None = _make_commit_metadata_field()

    def __str__(self):
        sha = self.commit_metadata.sha[:8] if self.commit_metadata else "--------"
        return f"[rm-a]  {sha}  alias={self.alias}"

    def do(self, from_catalog, to_catalog, ctx):
        from xorq.catalog.catalog import CatalogAlias  # noqa: PLC0415

        CatalogAlias.from_name(self.alias, to_catalog).remove()

    def verify_commit(self, commit):
        paths = _changed_paths(commit)
        alias_prefix = f"{CatalogInfix.ALIAS}/{self.alias}"
        assert any(p.startswith(alias_prefix) for p in paths), (
            f"RemoveAlias commit {commit.hexsha[:8]} missing {alias_prefix}: {paths}"
        )

    @classmethod
    def from_commit(cls, commit):
        msg = commit.message.strip()
        if m := _RM_ALIAS_RE.match(msg):
            return cls(
                alias=m["alias"],
                commit_metadata=CommitMetadata.from_commit(commit),
            )
        return None


@frozen
class UnknownOp:
    """Commit that doesn't match any known catalog operation."""

    message: str = field(validator=instance_of(str))
    hexsha: str = field(validator=instance_of(str))
    commit_metadata: CommitMetadata | None = _make_commit_metadata_field()

    def __str__(self):
        sha = self.commit_metadata.sha[:8] if self.commit_metadata else "--------"
        return f"[???]   {sha}  {self.message}"

    def do(self, from_catalog, to_catalog, ctx):
        if ctx.rebuild:
            commit = from_catalog.repo.commit(self.hexsha)
            if any(_is_catalog_path(p) for p in _changed_paths(commit)):
                raise RuntimeError(
                    f"rebuild: cannot rebuild unknown op at commit "
                    f"{self.hexsha[:8]}: {self.message!r}. Rebuild requires "
                    "all ops be recognized catalog operations."
                )
        patch = from_catalog.repo.git.format_patch("-1", self.hexsha, stdout=True)
        with _tempfile_patch(patch) as path:
            try:
                to_catalog.repo.git.am(path)
            except Exception:
                # `git am` failure leaves .git/rebase-apply behind; abort so
                # the working tree returns to its pre-am state.
                try:
                    to_catalog.repo.git.am("--abort")
                except Exception:
                    pass
                raise

    def verify_commit(self, commit):
        pass


CatalogOp = (
    InitCatalog
    | AddCatalogYAML
    | AddEntry
    | AddAlias
    | RemoveEntry
    | RemoveAlias
    | UnknownOp
)

_OP_TYPES = (InitCatalog, AddCatalogYAML, AddEntry, AddAlias, RemoveEntry, RemoveAlias)


def parse_commit(commit, *, verify=True) -> CatalogOp:
    msg = commit.message.strip()
    for op_type in _OP_TYPES:
        if (op := op_type.from_commit(commit)) is not None:
            if verify:
                op.verify_commit(commit)
            return op
    return UnknownOp(
        message=msg,
        hexsha=commit.hexsha,
        commit_metadata=CommitMetadata.from_commit(commit),
    )


# -- Replayer -----------------------------------------------------------------


def _assert_target_pristine(to_catalog):
    """Refuse to replay into a catalog that already contains real history.

    `_rewrite_noop_commits` assumes the first N commits of the target are the
    InitCatalog/AddCatalogYAML pair created by ``Catalog.from_repo_path``;
    if the target already has prior commits, those would get rewritten with
    the source's init metadata, corrupting unrelated history. The previous
    CLI used ``init=True`` (which raised on any existing path) to enforce
    this; now we enforce it directly so library callers and reused targets
    cannot bypass it.
    """
    ops = _parse_catalog_ops(to_catalog, verify=False)
    if not all(isinstance(op, (InitCatalog, AddCatalogYAML)) for op in ops):
        raise RuntimeError(
            "replay target is not pristine: it already contains catalog "
            "history beyond the initial commit + catalog.yaml. Replay into "
            "a fresh target (or an empty directory) instead."
        )


def _rewrite_noop_commits(repo, noop_ops):
    """Rewrite the first N commits so their timestamps match the source catalog.

    InitCatalog and AddCatalogYAML are no-ops during replay because
    Catalog.from_repo_path(init=True) already created those commits.
    This function rewrites them with the correct author/committer metadata
    using ``git commit-tree``, then rebases the remaining history on top.
    """
    all_commits = list(repo.iter_commits(reverse=True))
    n = len(noop_ops)

    prev_sha = None
    for commit, op in zip(all_commits[:n], noop_ops):
        if op.commit_metadata is None:
            prev_sha = commit.hexsha
            continue
        parent_args = ["-p", prev_sha] if prev_sha else []
        with op.commit_metadata.git_env():
            new_sha = repo.git.commit_tree(
                str(commit.tree), *parent_args, m=commit.message.strip()
            )
        prev_sha = new_sha

    if prev_sha is None:
        return

    if n < len(all_commits):
        old_base = all_commits[n - 1].hexsha
        try:
            repo.git.rebase("--onto", prev_sha, old_base)
        except Exception:
            # Leave the working tree clean rather than mid-rebase. The caller
            # gets the original error; the catalog state is unchanged-on-failure
            # rather than half-rewritten.
            try:
                repo.git.rebase("--abort")
            except Exception:
                pass
            raise
    else:
        if repo.head.is_detached:
            raise RuntimeError(
                "replay: cannot rewrite noop commits on a detached HEAD; "
                "check out a branch in the target catalog before replaying."
            )
        repo.git.update_ref(f"refs/heads/{repo.active_branch.name}", prev_sha)


def _parse_catalog_ops(catalog, *, verify=True) -> tuple[CatalogOp, ...]:
    commits = tuple(catalog.repo.iter_commits(reverse=True))
    return tuple(parse_commit(c, verify=verify) for c in commits)


@frozen(hash=False)
class Replayer:
    from_catalog: object = field()  # Catalog; avoid import-time dep.
    verify: bool = field(default=True, validator=instance_of(bool))
    rebuild: bool = field(default=False, validator=instance_of(bool))
    on_unrebuilt_builder: OnUnrebuiltBuilder = field(
        default=OnUnrebuiltBuilder.RAISE,
        converter=OnUnrebuiltBuilder,
        validator=instance_of(OnUnrebuiltBuilder),
    )

    @cached_property
    def ops(self) -> tuple[CatalogOp, ...]:
        return _parse_catalog_ops(self.from_catalog, verify=self.verify)

    @property
    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for op in self.ops:
            key = type(op).__name__
            counts[key] = counts.get(key, 0) + 1
        return counts

    def print_plan(self) -> None:
        header = "--- rebuild plan ---" if self.rebuild else "--- replay plan ---"
        print(header)
        for op in self.ops:
            print(op)
        print("\n--- summary ---")
        for key, count in self.summary.items():
            print(f"  {key}: {count}")
        print(f"  total commits: {len(self.ops)}")

    def replay(self, to_catalog, *, preserve_commits=True) -> None:
        _assert_target_pristine(to_catalog)
        # Each op adds unsynced, which uploads nothing: refuse now, before any
        # archive is read, if the upload at the end cannot succeed.
        to_catalog.backend.preflight_content_write()
        ctx = RebuildContext(
            rebuild=self.rebuild,
            on_unrebuilt_builder=self.on_unrebuilt_builder,
        )
        noop_ops: list[CatalogOp] = []
        for op in self.ops:
            commit_env = (
                op.commit_metadata.git_env()
                if preserve_commits and op.commit_metadata is not None
                else nullcontext()
            )
            with commit_env:
                op.do(self.from_catalog, to_catalog, ctx)
            if isinstance(op, (InitCatalog, AddCatalogYAML)) and preserve_commits:
                noop_ops.append(op)
        if noop_ops:
            _rewrite_noop_commits(to_catalog.repo, noop_ops)
        to_catalog.assert_consistency()
        # The target was pristine, so every entry at HEAD is the replay's: upload
        # them all before a caller pushes the target with plain git.
        to_catalog.backend.upload_unpushed_content(None)
