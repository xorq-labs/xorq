from __future__ import annotations

import datetime
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from functools import cache, partial, reduce
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import attr
import click

from xorq.catalog import constants as catalog_constants


if TYPE_CHECKING:
    from git import Remote
    from opentelemetry.trace import Span

    from xorq.api import Expr
    from xorq.caching import Cache
    from xorq.catalog.aliases import AliasOutcome
    from xorq.catalog.catalog import Catalog, CatalogEntry
    from xorq.catalog.content_store import (
        ContentStoreConfig,
        PresignedContentStoreConfig,
    )
    from xorq.catalog.enums import Verdict
    from xorq.common.utils.lineage_utils import LineageDAG
    from xorq.common.utils.logging_utils import RunLogger, _NullRunLogger
    from xorq.ibis_yaml.compiler import SessionPool
    from xorq.ibis_yaml.packager import JointBundle

from xorq.cli import (
    CLICK_PASSTHROUGH,
    _get_cache_dir,
    _lazy_span,
    apply_pin_transform,
    raise_for_missing_relocation_source,
)
from xorq.cli_options import (
    _F,
    apply_in_help_order,
    cache_dir_option,
    cache_strategy_options,
    code_option,
    content_store_option,
    ensure_materialized_option,
    env_options,
    fuse_option,
    gcs_option,
    ignore_venv_mismatch_option,
    join_predicate_options,
    json_option,
    limit_option,
    output_options,
    params_option,
    rebind_backends_option,
    relocate_reads_option,
    rename_params_option,
    serve_options,
    share_sessions_option,
    sync_option,
    unbind_options,
)
from xorq.ibis_yaml.enums import DumpFiles, ExprKind


def error_text(e: Exception) -> str:
    """``e``'s message, then each note added to it on the way out."""
    return "\n".join((str(e), *getattr(e, "__notes__", ())))


def click_handler(e: Exception) -> None:
    raise click.ClickException(error_text(e)) from e


def _init_hint(ctx):
    """Return the `xorq catalog ... init` command the user should run."""
    group_ctx = ctx.parent or ctx
    match (group_ctx.params.get("name"), group_ctx.params.get("path")):
        case (str() as name, _):
            return f"xorq catalog --name {name} init"
        case (_, str() as path):
            return f"xorq catalog --path {path} init"
        case _:
            return "xorq catalog init"


def _pdb_active(ctx):
    """Return True when --pdb was passed to the top-level CLI group."""
    return ctx.find_root().params.get("use_pdb", False)


@contextmanager
def click_context(ctx: click.Context, *typs: type[Exception]) -> Iterator[None]:
    try:
        yield
    except CLICK_PASSTHROUGH:
        raise
    except typs as e:
        if _pdb_active(ctx):
            raise
        click_handler(e)


UNPUSHED_HINT = (
    "the local catalog has a commit its remote lacks; `xorq catalog sync` pushes it"
)


@contextmanager
def saying_unpushed(catalog: Catalog, sync: bool) -> Iterator[None]:
    """Note, on whatever a synced command raises, a commit left to push: a
    merge the sync's pull made, say, before a refusal stopped the push."""
    try:
        yield
    except Exception as e:
        if sync and catalog.unpushed():
            e.add_note(UNPUSHED_HINT)
        raise


@contextmanager
def click_context_catalog(ctx: click.Context) -> Iterator[None]:
    from git import NoSuchPathError  # noqa: PLC0415

    try:
        yield
    except CLICK_PASSTHROUGH:
        raise
    except NoSuchPathError as e:
        hint = _init_hint(ctx)
        raise click.ClickException(
            f"Catalog not found: {e}\nRun `{hint}` to create it."
        ) from e
    except Exception as e:
        from xorq.catalog.exceptions import RebaseError  # noqa: PLC0415

        if isinstance(e, RebaseError):
            # A refusal, not a failure: its message bare, and the exit code
            # of its `RebaseFailure`, which `click_handler` would collapse to 1.
            click.echo(error_text(e), err=True)
            ctx.exit(e.exit_code)
        if _pdb_active(ctx):
            raise
        click_handler(e)


def click_context_default(ctx):
    return click_context(ctx, AssertionError, Exception)


@cache
def _make_catalog_for_completion(ctx):
    from xorq.catalog.catalog import Catalog  # noqa: PLC0415

    catalog_ctx = ctx.parent
    return Catalog.from_kwargs(
        name=catalog_ctx.params.get("name"),
        path=catalog_ctx.params.get("path"),
        url=catalog_ctx.params.get("url"),
        root_repo=catalog_ctx.params.get("root_repo"),
        init=False,
    )


def _complete_entry_names(ctx, param, incomplete):
    from click.shell_completion import CompletionItem  # noqa: PLC0415

    try:
        catalog = _make_catalog_for_completion(ctx)
        return [CompletionItem(n) for n in catalog.list() if n.startswith(incomplete)]
    except Exception:
        return []


def _complete_alias_names(ctx, param, incomplete):
    from click.shell_completion import CompletionItem  # noqa: PLC0415

    try:
        catalog = _make_catalog_for_completion(ctx)
        return [
            CompletionItem(a)
            for a in catalog.list_aliases()
            if a.startswith(incomplete)
        ]
    except Exception:
        return []


def _complete_entry_or_alias_names(ctx, param, incomplete):
    try:
        return sorted(
            _complete_entry_names(ctx, param, incomplete)
            + _complete_alias_names(ctx, param, incomplete)
        )
    except Exception:
        return []


@click.group(invoke_without_command=True)
@click.option(
    "-n", "--name", default=None, help="Catalog name (mutually exclusive with --path)."
)
@click.option(
    "-p",
    "--path",
    default=None,
    type=click.Path(file_okay=False),
    help="Catalog repo path (mutually exclusive with --name).",
)
@click.option(
    "-u",
    "--url",
    default=None,
    help="Remote repo URL to clone.",
)
@click.option(
    "-r",
    "--root-repo",
    default=None,
    type=click.Path(file_okay=False, exists=True),
    help="Repo root to add this catalog to as a submodule.",
)
@click.option(
    "--init/--no-init",
    default=None,
    show_default="auto",
    help="Initialize the repo.",
)
@click.pass_context
def cli(ctx, name, path, url, root_repo, init):
    """Manage Xorq build-artifact catalogs.

    A catalog is a versioned store of named, sharable, executable
    expressions: a git repository with optional external content storage.
    Group options select which catalog a subcommand targets and precede the
    subcommand name (for example, `xorq catalog -n analytics info`).
    """
    from xorq.catalog.catalog import Catalog  # noqa: PLC0415

    ctx.obj = SimpleNamespace(
        make_catalog=partial(
            Catalog.from_kwargs,
            name=name,
            path=path,
            url=url,
            root_repo=root_repo,
            init=init,
        )
    )
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.command()
@click.option(
    "--refresh",
    default=10,
    type=float,
    show_default=True,
    help="Refresh interval in seconds.",
)
@click.pass_context
def tui(ctx, refresh):
    """Browse the catalog interactively in a terminal UI.

    Shows entries, aliases, schemas, and metadata, refreshing on an
    interval. The TUI exits on `q` or `Ctrl+C`.

    \b
    Examples:
      # Browse the default catalog
      xorq catalog tui
      # Browse a named catalog with a faster refresh
      xorq catalog --name analytics tui --refresh 2
    """
    with click_context_catalog(ctx):
        ctx.obj.make_catalog(init=False)  # validate catalog exists
    from xorq.catalog.tui import CatalogTUI  # noqa: PLC0415

    app = CatalogTUI(
        partial(ctx.obj.make_catalog, init=False), refresh_interval=refresh
    )
    app.run()


def _resolve_annex_option(env_file, env_prefix, gcs):
    """Return a RemoteConfig from CLI options, or None for plain git."""
    if env_file and env_prefix:
        raise click.UsageError("--env-file and --env-prefix are mutually exclusive.")
    if env_file:
        from xorq.catalog.annex import remote_config_from_env_file  # noqa: PLC0415

        return remote_config_from_env_file(env_file, gcs=gcs)
    elif env_prefix:
        from xorq.catalog.annex import remote_config_from_prefix  # noqa: PLC0415

        return remote_config_from_prefix(env_prefix, gcs=gcs)
    return None


def _resolve_content_store_option(
    content_store_type: str | None, gcs: bool
) -> ContentStoreConfig | None:
    """Return a ContentStoreConfig from CLI options, or None."""
    from xorq.catalog.content_store import (  # noqa: PLC0415
        DirectoryContentStoreConfig,
        PresignedContentStoreConfig,
        S3ContentStoreConfig,
    )

    match content_store_type:
        case None:
            return None
        case "s3":
            if gcs:
                return S3ContentStoreConfig.from_env_gcs()
            return S3ContentStoreConfig.from_env()
        case "directory":
            return DirectoryContentStoreConfig.from_env()
        case "presigned":
            if gcs:
                raise click.UsageError(
                    "--gcs cannot be combined with --content-store presigned."
                )
            return PresignedContentStoreConfig.from_env()
        case _:
            raise click.UsageError(
                f"unknown content store type: {content_store_type!r}"
            )


def _hosted_config(
    content_store_config: ContentStoreConfig | None,
) -> PresignedContentStoreConfig | None:
    """Return *content_store_config* when it is the hosted one, else None.

    Callers need the config's type, not the CLI spelling: only the hosted
    config carries ``validate_remote_url``.
    """
    from xorq.catalog.content_store import (  # noqa: PLC0415
        PresignedContentStoreConfig,
    )

    if isinstance(content_store_config, PresignedContentStoreConfig):
        return content_store_config
    return None


def _require_hosted_remote_url(
    content_store_type: str | None, remote_url: str | None
) -> None:
    """Refuse a hosted store without --remote-url, before reading any setting.

    Checked on the option rather than the resolved config so that a usage
    error (exit 2) wins over a missing hosted environment setting.
    """
    from xorq.catalog.enums import ContentStoreType  # noqa: PLC0415

    if content_store_type == ContentStoreType.PRESIGNED and remote_url is None:
        raise click.UsageError(
            f"--remote-url is required with --content-store {ContentStoreType.PRESIGNED}."
        )


def _checked_hosted_config(
    content_store_config: ContentStoreConfig | None, remote_url: str | None
) -> PresignedContentStoreConfig | None:
    """The hosted config, if any, after checking the remote it requires."""
    hosted = _hosted_config(content_store_config)
    if hosted is not None:
        hosted.validate_remote_url(remote_url)
    return hosted


def _set_catalog_remote(
    catalog: Catalog, remote_url: str, hosted: PresignedContentStoreConfig | None
) -> Remote:
    """Set the catalog's remote; for a hosted catalog, validate the binding.

    The effective URL can differ from *remote_url* (``insteadOf`` rewrites),
    so the hosted binding is checked again once the remote exists.
    """
    remote = catalog.set_remote(catalog_constants.DEFAULT_REMOTE, remote_url)
    if hosted is not None:
        _ = catalog.backend.content_store
    return remote


def _check_backend_exclusive_cli(
    content_store_config: object | None, annex: object | None
) -> None:
    if content_store_config is not None and annex is not None:
        raise click.UsageError(
            "--content-store and annex options (--env-file/--env-prefix) "
            "are mutually exclusive."
        )


@cli.command()
@env_options
@gcs_option
@content_store_option
@click.option(
    "--remote-url",
    default=None,
    help="Git remote URL (sets origin).",
)
@click.pass_context
def init(
    ctx: click.Context,
    env_file: str | None,
    env_prefix: str | None,
    gcs: bool,
    content_store_type: str | None,
    remote_url: str | None,
) -> None:
    """Create a new catalog repository.

    The destination comes from the catalog group's selectors (`-n/--name`
    or `-p/--path`), supplied before the `init` subcommand. The command
    refuses to overwrite an existing catalog at the target path.

    \b
    Examples:
      # Create a catalog at the default location for the name
      xorq catalog --name analytics init
      # Create at an explicit path with a git remote
      xorq catalog --path ./catalogs/analytics init --remote-url git@github.com:acme/analytics-catalog.git
      # Create with an S3-backed annex remote sourced from an env file
      xorq catalog --name analytics init --env-file .env.catalog.s3
      # Create a hosted pointer catalog using its service-provided ID and URL
      xorq catalog --name analytics init --content-store presigned --remote-url https://catalog.example/acme/analytics.git
    """
    with click_context_catalog(ctx):
        _require_hosted_remote_url(content_store_type, remote_url)
        annex = _resolve_annex_option(env_file, env_prefix, gcs)
        content_store_config = _resolve_content_store_option(content_store_type, gcs)
        _check_backend_exclusive_cli(content_store_config, annex)
        hosted = _checked_hosted_config(content_store_config, remote_url)
        try:
            catalog = ctx.obj.make_catalog(
                init=True, annex=annex, content_store_config=content_store_config
            )
        except FileExistsError as err:
            probe = ctx.obj.make_catalog(init=False)
            raise click.ClickException(
                f"Catalog already exists at {probe.repo_path}"
            ) from err
        if remote_url:
            # Before reporting success, so a hosted binding is checked first.
            remote = _set_catalog_remote(catalog, remote_url, hosted)
        click.echo(f"Initialized catalog at {catalog.repo_path}")
        if remote_url:
            click.echo(f"Set remote {remote.name} -> {remote_url}")


@cli.command()
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
@sync_option
@click.option(
    "-a",
    "--alias",
    "aliases",
    multiple=True,
    help="Alias to assign to each added entry (repeatable).",
)
@click.pass_context
def add(ctx, paths, sync, aliases):
    """Add entries from build directories or archive files.

    \b
    Arguments:
      PATHS  One or more paths; each is a build directory (typically
             produced by `xorq build`) or an archive file (.zip).

    \b
    Examples:
      # Add a single build directory
      xorq catalog add builds/f02d28198715
      # Add multiple builds in one invocation
      xorq catalog add builds/f02d28198715 builds/c5a981ab43cd
      # Assign aliases at add time (applied to each added entry)
      xorq catalog add builds/f02d28198715 -a penguins-prod -a current
      # Defer the push to a later `xorq catalog push`
      xorq catalog add builds/f02d28198715 --no-sync
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        with catalog.maybe_synchronizing(sync):
            for path in map(Path, paths):
                entry = catalog.add(path, sync=False, aliases=aliases)
                click.echo(f"Added {entry.name}")


@cli.command()
@click.argument("names", nargs=-1, required=True, shell_complete=_complete_entry_names)
@sync_option
@click.pass_context
def remove(ctx, names, sync):
    """Remove entries by name.

    \b
    Arguments:
      NAMES  One or more entry names; use `xorq catalog list` to see
             available names.

    \b
    Examples:
      # Remove a single entry
      xorq catalog remove f02d28198715
      # Remove multiple entries in a single commit
      xorq catalog remove f02d28198715 c5a981ab43cd
      # Remove without syncing to the remote
      xorq catalog remove f02d28198715 --no-sync
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        with catalog.maybe_synchronizing(sync):
            for name in names:
                entry = catalog.remove(name, sync=False)
                click.echo(f"Removed {entry.name}")


@cli.command("add-alias")
@click.argument("name", shell_complete=_complete_entry_names)
@click.argument("alias")
@sync_option
@click.pass_context
def add_alias(ctx, name, alias, sync):
    """Attach an alias to an existing entry.

    Aliases are stable, human-readable names accepted anywhere an entry
    name is. To assign an alias at the same time you add an entry, use
    `xorq catalog add -a`.

    \b
    Arguments:
      NAME   The existing entry's name.
      ALIAS  The alias to register.

    \b
    Examples:
      xorq catalog add-alias f02d28198715 penguins-prod
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        catalog_alias = catalog.add_alias(name, alias, sync=sync)
        click.echo(f"Added alias {catalog_alias.alias!r} -> {name}")


def _stage_entry_bundle(catalog_entry: CatalogEntry, build_path: Path) -> None:
    """Copy the entry's own wheels and requirements into ``build_path``.

    ``catalog.add`` then packages nothing from the cwd, which need not be a
    project, as rebase's ``stage_bundle`` has it. An archive lacking either
    stages neither: ``catalog.add`` then builds both from the cwd's project,
    as it did before. No test builds such an archive, so that guard's two
    halves are unpinned.

    The build is this process's, so an entry recorded on another Python
    minor is refused rather than given a bundle that would not fit it, as
    rebase refuses one. An entry that records no minor is staged as before.
    Neither check covers the entry's Xorq version.
    """
    from xorq.catalog.rebase import recorded_python_minor  # noqa: PLC0415
    from xorq.catalog.zip_utils import (  # noqa: PLC0415
        bundle_members,
        harvest_entry_from_zip,
    )

    with zipfile.ZipFile(catalog_entry.catalog_path) as zf:
        wheels, requirements, _ = bundle_members(zf)
        if wheels and requirements is not None:
            recorded = recorded_python_minor(catalog_entry)
            running = tuple(sys.version_info[:2])
            if recorded is not None and recorded != running:
                raise click.ClickException(
                    f"{catalog_entry.name} was built on Python "
                    f"{'.'.join(map(str, recorded))}, this is "
                    f"{'.'.join(map(str, running))}: its wheels and requirements "
                    "would not fit a build made here; run without "
                    "--use-this-venv to run it in its own environment"
                )
            harvest_entry_from_zip(zf, build_path)
            (build_path / DumpFiles.requirements).write_bytes(zf.read(requirements))


@_lazy_span("catalog.pin_command")
def _catalog_pin_command(
    ctx: click.Context,
    entry: str,
    *,
    do_pin: bool,
    sync: bool,
    cache_dir: str | None,
    alias: str | None,
    move_aliases: bool,
    ensure_materialized: bool = False,
    relocate_reads: bool = True,
) -> None:
    # Resolve up front (like the build-level pin_command) so the load path and
    # the internal-dir classification below agree; a None default cache dir would
    # drop out of internal_dirs and mislabel a missing cache artifact as a source.
    cache_dir = _get_cache_dir(cache_dir)
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        catalog_entry = _get_catalog_entry(catalog, entry)
        entry_alias = _given_alias(catalog, entry)
        # `load_expr` pins the entry's temp extract dir to the loaded expr's
        # lifetime (weakref.finalize in load_expr_from_zip). The pinned/unpinned
        # result keeps relocatable reads pointing into that dir, so we must hold
        # `loaded` alive until the new entry is fully built -- otherwise it is
        # GC'd, the extract dir is swept, and a relocating rebuild can't find the
        # bundled reads.
        loaded = catalog_entry.load_expr(cache_dir=cache_dir)
        expr = apply_pin_transform(
            loaded,
            do_pin=do_pin,
            ensure_materialized=ensure_materialized,
            cold_cache_hint="Execute the entry first or pass --ensure-materialized/-e.",
        )
        from xorq.catalog.aliases import AliasPlan, add_with_aliases  # noqa: PLC0415
        from xorq.catalog.expr_utils import build_expr_context  # noqa: PLC0415

        with ExitStack() as stack:
            # Built first: the alias plan needs the new entry's name, which is
            # the build's.
            try:
                build = stack.enter_context(
                    build_expr_context(expr, relocate_reads=relocate_reads)
                )
            except FileNotFoundError as err:
                # a relocating rebuild bundles local reads by opening them, so a
                # missing source surfaces the same clean hint the build-level
                # pin/unpin gives instead of a raw traceback. The loaded entry's
                # extract dirs hold its already-bundled reads; a miss there is a
                # vanished internal artifact, not a user source, so they join
                # cache_dir as internal (temp is otherwise treated as source).
                # Only the build: a file the sync's pull or the add misses is
                # not a read that could not be bundled.
                from xorq.catalog.expr_utils import _live_extract_dirs  # noqa: PLC0415

                raise_for_missing_relocation_source(
                    err,
                    relocate_reads=relocate_reads,
                    internal_dirs=(cache_dir, *_live_extract_dirs),
                )
            _stage_entry_bundle(catalog_entry, build)
            plan = AliasPlan.read(
                catalog_entry,
                new=build.name,
                alias=alias,
                move_aliases=move_aliases,
                entry_alias=entry_alias,
            )
            with (
                saying_unpushed(catalog, sync),
                catalog.maybe_synchronizing(sync),
            ):
                new_entry, aliases, _ = add_with_aliases(plan, build, pulled=sync)
        _report_aliases(aliases, catalog_entry.name, new_entry.name, "--move-aliases")
    click.echo(new_entry.name)


def _one_alias(
    ctx: click.Context, param: click.Parameter, aliases: tuple[str, ...]
) -> str | None:
    """Refuse a repeated ``-a``, which Click would otherwise keep only the last of."""
    match aliases:
        case ():
            return None
        case (alias,):
            return alias
        case _:
            raise click.BadParameter(
                f"takes one alias; got {', '.join(map(repr, aliases))}"
            )


one_alias_option = partial(
    click.option, "-a", "--alias", multiple=True, callback=_one_alias
)


# Set on the command `_run_in_entry_env` starts, in place of --use-this-venv:
# a Xorq too old to know that option on pin/unpin/rebase ignores the variable
# and runs the command in-process, which in the entry's environment is right.
# Only pin, unpin and rebase read it; run, run-cached and compose take the
# flag alone.
USE_THIS_VENV_ENVVAR = "XORQ_USE_THIS_VENV"


def _catalog_pin_shared_options(fn: _F) -> _F:
    """Options common to `catalog pin`, `catalog unpin` and `catalog rebase`.

    Each command's own docstring distinguishes its result and what its alias
    options do there, so the help text here stays neutral ("the new entry").
    Every one of them must take each option added here, and every one of them
    handles the alias options alike: one ``AliasPlan`` and one all-or-nothing
    ``add_with_aliases`` (``xorq.catalog.aliases``), one stderr line per alias
    from ``_report_aliases``, and a refusal's exit code from
    ``click_context_catalog``.
    """
    return apply_in_help_order(
        fn,
        click.argument("entry", shell_complete=_complete_entry_or_alias_names),
        sync_option,
        cache_dir_option,
        one_alias_option(help="Register this alias for the new entry."),
        click.option(
            "--move-aliases",
            is_flag=True,
            help="Move all of the source entry's aliases onto the new entry.",
        ),
        click.option(
            "--use-this-venv",
            is_flag=True,
            default=False,
            envvar=USE_THIS_VENV_ENVVAR,
            help=(
                "Run in the current Python environment instead of the entry's "
                "own (its recorded Python, wheels and requirements, through "
                "`uv tool run`). The current environment then needs every "
                "package the entry uses, its backends' extras included."
            ),
        ),
    )


def _run_in_entry_env(
    ctx: click.Context,
    entry: str,
    *,
    exit_2_is_usage: bool = True,
    in_process_without_env: bool = False,
    without_document: Callable[[CatalogEntry, int], int] | None = None,
) -> None:
    """Rerun this command in ENTRY's own environment and exit with its code.

    The environment is the one `catalog run` uses: the Python minor the entry
    recorded, with its wheels and requirements, through `uv tool run`. Its
    output, stdout included, and its exit code pass through (a rerun killed
    by signal N exits 128 + N), but as ``without_document`` says.

    ``exit_2_is_usage`` says the command has no exit 2 of its own, so one
    from the rerun is hinted as a usage error; rebase's exit 2 is an outcome.
    ``in_process_without_env`` returns, for the caller to run in-process, when
    the entry carries no environment to run in, rather than refusing: rebase
    reports that itself, with its own exit code and --json document.
    ``without_document``, given for a --json the command answers with one
    document for every outcome, captures the rerun's stdout: a rerun that
    failed without printing one (uv could not build the environment, or the
    entry's Xorq ended before printing) is handed to it, and the process
    exits with the code it returns.

    The rerun is the entry's Xorq, which may be older than this one: what the
    command does there, its refusals and writes included, is that version's.
    """
    from xorq.ibis_yaml.packager import uv_tool_run  # noqa: PLC0415

    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        # Resolve ENTRY first, so an unknown name is refused as such; past
        # this, an error means the entry carries no environment to run in.
        catalog_entry = _get_catalog_entry(catalog, entry)
        # Top-level options (--pdb) are not forwarded, and uv's own install
        # output goes to stderr, under --json too: stdout stays the child's.
        inner_cmd = (
            "xorq",
            "catalog",
            "--path",
            str(catalog.repo_path),
            ctx.info_name,
            entry,
            *_forward_ctx_params(ctx, exclude={"use_this_venv"}),
        )
        try:
            with _entry_run_bundle(catalog, (entry,)) as bundle:
                result = uv_tool_run(
                    *inner_cmd,
                    python_version=bundle.python_version,
                    with_=bundle.wheel_paths,
                    with_requirements=bundle.requirements_path,
                    check=False,
                    capture_output=False,
                    env_overrides=((USE_THIS_VENV_ENVVAR, "1"),),
                    capture_stdout=without_document is not None,
                )
        except click.ClickException as e:
            # The entry carries no environment to run in (no wheel or no
            # requirements): only this one is left.
            if in_process_without_env:
                return
            raise click.ClickException(
                f"{e.message}; pass --use-this-venv to run in this environment"
            ) from e
    code = result.returncode
    if without_document is not None:
        if result.stdout:
            click.echo(result.stdout, nl=False)
        elif code != 0:
            code = without_document(catalog_entry, code)
    if code == 2 and exit_2_is_usage:
        # This process accepted the arguments, so a usage error there most
        # likely means the entry's Xorq predates this command or an option;
        # uv exits 2 too when it cannot build the environment (no interpreter
        # for the recorded minor, say; an unresolvable requirement exits 1).
        click.echo(
            "hint: if the error above is a usage error, the entry's Xorq may "
            "predate this command or one of its options. Pass "
            "--use-this-venv to run in this environment.",
            err=True,
        )
    # A child killed by signal N reports -N; exit as a shell would, 128 + N.
    ctx.exit(code if code >= 0 else 128 - code)


def _rebase_rerun_document(catalog_entry: CatalogEntry, code: int) -> int:
    """Print rebase's --json document for a rerun that printed none; its code.

    Most often nothing was rebased there: uv could not build the entry's
    environment, or the entry's Xorq ended before an outcome, its error on
    stderr above. A rerun killed after adding the entry but before printing
    reads the same, `unreachable`; the error names the rerun's exit code.
    Any stdout the rerun printed is passed through as its document, JSON or
    not.
    """
    from xorq.catalog.enums import RebaseFailure  # noqa: PLC0415
    from xorq.catalog.exceptions import RebaseError  # noqa: PLC0415
    from xorq.catalog.rebase import rebase_document  # noqa: PLC0415

    error = RebaseError(
        f"{catalog_entry.name}: the rerun in its environment exited {code} "
        "without a document (its error is on stderr); pass --use-this-venv "
        "to rebase in this environment",
        RebaseFailure.UNREACHABLE,
    )
    document = rebase_document(catalog_entry, error)
    click.echo(json.dumps(document, indent=2))
    return document["exit_code"]


@cli.command("pin")
@_catalog_pin_shared_options
@ensure_materialized_option
@relocate_reads_option(noun="entry", include_caches=True)
@click.pass_context
def pin(
    ctx: click.Context,
    entry: str,
    sync: bool,
    cache_dir: str | None,
    alias: str | None,
    move_aliases: bool,
    use_this_venv: bool,
    ensure_materialized: bool,
    relocate_reads: bool,
) -> None:
    """Freeze a catalog entry's caches and persist the result as a new entry.

    Pinning changes the build hash, so it always yields a new content-named
    entry rather than mutating the source. Use --alias to name it, or
    --move-aliases to move every alias (for example, `prod`) from the source
    entry onto the pinned entry. An --alias on another entry is refused, not
    taken; a failed alias move is rolled back, new entry included. What each
    alias did, and which stayed on the source, is said on stderr.

    \b
    Arguments:
      ENTRY  An entry name or alias. An alias the sync's pull moves off the
             source is refused: rerun with the entry's name.

    Pin runs in the entry's own environment: the Python minor it recorded,
    with its wheels and requirements. --use-this-venv runs it here instead.
    Either way the new entry carries the source entry's wheels and
    requirements, so neither needs a Python project in the current directory.
    With --use-this-venv an entry recorded on another Python minor is
    refused: its wheels and requirements would not fit a build made here.

    \b
    Examples:
      xorq catalog pin penguins-prod --alias penguins-pinned
      xorq catalog pin penguins-prod --move-aliases
    """
    if not use_this_venv:
        _run_in_entry_env(ctx, entry)
    _catalog_pin_command(
        ctx,
        entry,
        do_pin=True,
        sync=sync,
        cache_dir=cache_dir,
        alias=alias,
        move_aliases=move_aliases,
        ensure_materialized=ensure_materialized,
        relocate_reads=relocate_reads,
    )


@cli.command("unpin")
@_catalog_pin_shared_options
@relocate_reads_option(noun="entry")
@click.pass_context
def unpin(
    ctx: click.Context,
    entry: str,
    sync: bool,
    cache_dir: str | None,
    alias: str | None,
    move_aliases: bool,
    use_this_venv: bool,
    relocate_reads: bool,
) -> None:
    """Thaw a pinned catalog entry and persist the result as a new entry.

    Inverse of `xorq catalog pin`: rebuilds frozen cache reads back into
    recomputable caches. Like pin, this yields a new content-named entry, and
    handles ENTRY, --alias and --move-aliases as pin does.

    \b
    Arguments:
      ENTRY  An entry name or alias.

    Like pin, unpin runs in the entry's own environment unless
    --use-this-venv says to run here, and refuses there an entry recorded
    on another Python minor.

    \b
    Examples:
      xorq catalog unpin penguins-pinned --move-aliases
    """
    if not use_this_venv:
        _run_in_entry_env(ctx, entry)
    _catalog_pin_command(
        ctx,
        entry,
        do_pin=False,
        sync=sync,
        cache_dir=cache_dir,
        alias=alias,
        move_aliases=move_aliases,
        relocate_reads=relocate_reads,
    )


@cli.command("remove-alias")
@click.argument(
    "aliases", nargs=-1, required=True, shell_complete=_complete_alias_names
)
@sync_option
@click.pass_context
def remove_alias(ctx, aliases, sync):
    """Remove one or more aliases.

    The underlying entries are left untouched—use `xorq catalog remove`
    to remove an entry itself. Unknown aliases produce an error and cancel
    the operation before any change is committed.

    \b
    Arguments:
      ALIASES  One or more alias names; use `xorq catalog list-aliases`
               to see registered aliases.

    \b
    Examples:
      xorq catalog remove-alias penguins-prod
      xorq catalog remove-alias penguins-prod current
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        # Validate every alias up front so an unknown one cancels the whole
        # operation before any change is committed (see docstring).
        known = set(catalog.list_aliases())
        unknown = next((alias for alias in aliases if alias not in known), None)
        if unknown is not None:
            raise click.UsageError(f"Unknown alias: {unknown!r}")
        with catalog.maybe_synchronizing(sync):
            for alias in aliases:
                catalog.remove_alias(alias, sync=False)
                click.echo(f"Removed alias {alias!r}")


@cli.command("list")
@click.option(
    "--kind/--no-kind",
    default=False,
    show_default=True,
    help="Print a second column showing each entry's kind.",
)
@click.pass_context
def list_entries(ctx: click.Context, kind: bool) -> None:
    """List all entries.

    \b
    Examples:
      # Names only (one per line)
      xorq catalog list
      # Names with a kind column (tab-separated)
      xorq catalog list --kind
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)

        if not (entries := catalog.catalog_entries):
            click.echo("No entries.")
            return

        for entry in entries:
            click.echo(f"{entry.name}\t{entry.kind}" if kind else entry.name)


@cli.command("list-aliases")
@click.pass_context
def list_aliases(ctx):
    """List all aliases.

    Prints one alias per line, or `No aliases.` when the catalog has none.
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        aliases = catalog.list_aliases() or ("No aliases.",)
        for alias in aliases:
            click.echo(alias)


@cli.command()
@click.pass_context
def info(ctx):
    """Show catalog summary metadata.

    Prints the filesystem path, current commit, configured remotes, and
    entry and alias counts. For per-entry metadata, use
    `xorq catalog show` or `xorq catalog schema`.

    \b
    Examples:
      # Inspect the default catalog
      xorq catalog info
      # Inspect a specific catalog via the group selectors
      xorq catalog --name my-catalog info
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        click.echo(f"path:    {catalog.repo_path}")
        click.echo(f"commit:  {catalog.repo.head.commit.hexsha[:12]}")
        remotes = tuple(r.name for r in catalog.repo.remotes)
        click.echo(f"remotes: {', '.join(remotes) if remotes else '(none)'}")
        click.echo(f"entries: {len(catalog.list())}")
        click.echo(f"aliases: {len(catalog.list_aliases())}")


@cli.command("default")
@click.option("--set", "set_name", default=None, help="Set the default catalog name.")
@click.option("--unset", is_flag=True, help="Remove the persisted default.")
def default_catalog(set_name, unset):
    """Show or change the persisted default catalog name.

    The default catalog applies when `xorq catalog` invocations supply
    neither `-n/--name` nor `-p/--path`. Without options, prints the
    resolved name and the source that supplied it. `--set` and `--unset`
    are mutually exclusive.

    \b
    Resolution order:
    1. The `XORQ_DEFAULT_CATALOG` environment variable.
    2. The persisted config file (written by `--set`).
    3. The built-in default name (`default`).

    \b
    Examples:
      # Show the current default and where it came from
      xorq catalog default
      # Persist a new default
      xorq catalog default --set analytics
      # Remove the persisted default
      xorq catalog default --unset
    """
    from xorq.catalog.catalog import Catalog  # noqa: PLC0415
    from xorq.catalog.content_store import atomic_write  # noqa: PLC0415
    from xorq.vendor.ibis.config import env_config  # noqa: PLC0415

    if set_name and unset:
        raise click.UsageError("--set and --unset are mutually exclusive.")

    if set_name:
        with atomic_write(catalog_constants.DEFAULT_CATALOG_CONFIG) as tmp:
            tmp.write_text(set_name + "\n")
        click.echo(f"Default catalog set to {set_name!r}")
    elif unset:
        try:
            catalog_constants.DEFAULT_CATALOG_CONFIG.unlink()
            click.echo("Default catalog unset (reverted to 'default')")
        except FileNotFoundError:
            click.echo("No persisted default to unset.")
    else:
        name = Catalog._resolve_default_name()
        if env_config.XORQ_DEFAULT_CATALOG:
            source = "env (XORQ_DEFAULT_CATALOG)"
        elif catalog_constants.DEFAULT_CATALOG_CONFIG.exists():
            source = f"config ({catalog_constants.DEFAULT_CATALOG_CONFIG})"
        else:
            source = "built-in"
        click.echo(f"{name}  (source: {source})")


@cli.command()
@click.argument("name", shell_complete=_complete_entry_names)
@click.option(
    "-o",
    "--output",
    default=None,
    type=click.Path(),
    show_default="current directory",
    help="Destination directory for the archive.",
)
@click.pass_context
def get(ctx, name, output):
    """Export an entry's archive to a directory.

    Writes the entry's zipped build directory to
    `<output_dir>/<name>.zip`, overwriting any existing file at that
    path—useful for shipping an entry to a system without catalog access.
    Re-add an exported archive with `xorq catalog add`.

    \b
    Arguments:
      NAME  Entry name to export.

    \b
    Examples:
      xorq catalog get f02d28198715 -o ./shipped-builds
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        result = catalog.get_zip(name, dir_path=output)
        click.echo(f"Exported to {result}")


@cli.command()
@click.pass_context
def push(ctx):
    """Push the catalog's commits and annex content to its remotes.

    Pair with `--no-sync` on mutating commands (`add`, `remove`,
    `add-alias`, `remove-alias`) when batching changes for a single
    explicit push.

    \b
    Examples:
      xorq catalog add builds/f02d28198715 --no-sync
      xorq catalog add-alias f02d28198715 prod --no-sync
      xorq catalog push
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        catalog.push()
        click.echo("Pushed.")


@cli.command()
@click.pass_context
def pull(ctx):
    """Pull the catalog's commits and annex content from its remotes."""
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        catalog.pull()
        click.echo("Pulled.")


@cli.command()
@click.pass_context
def sync(ctx):
    """Pull then push.

    Equivalent to running `xorq catalog pull` followed by
    `xorq catalog push`.
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        catalog.sync()
        click.echo("Synced.")


@cli.command("set-remote")
@click.argument("url")
@click.option(
    "--name",
    default=None,
    show_default="origin",
    help="Remote name.",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Replace the existing git remote (otherwise this command refuses to overwrite).",
)
@click.pass_context
def set_remote(ctx, url, name, force):
    """Configure the catalog's git remote.

    The catalog supports at most one git remote (ADR-0011). If no git
    remote is configured, this command sets one. If a git remote is
    already configured, this command refuses unless `--force` is passed—
    guarding against typos that would silently delete the configured
    remote.

    \b
    Arguments:
      URL  Git remote URL to configure.

    \b
    Examples:
      # First-time setup
      xorq catalog --path ~/flights-catalog set-remote git@github.com:me/flights-catalog.git
      # Replace an existing remote
      xorq catalog set-remote git@github.com:me/flights-catalog.git --force
    """
    from xorq.catalog.constants import DEFAULT_REMOTE  # noqa: PLC0415
    from xorq.catalog.exceptions import CatalogConfigurationError  # noqa: PLC0415

    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        try:
            remote = catalog.set_remote(name or DEFAULT_REMOTE, url, force=force)
        except CatalogConfigurationError as err:
            raise click.ClickException(str(err)) from err
        click.echo(f"Set remote {remote.name} -> {url}")


@cli.command()
@click.argument("url")
@click.option(
    "-n", "--name", "dest_name", default=None, help="Destination catalog name."
)
@click.option(
    "-p",
    "--path",
    "dest_path",
    default=None,
    type=click.Path(),
    help="Destination repo path.",
)
@click.pass_context
def clone(ctx, url, dest_name, dest_path):
    """Clone an existing catalog from a remote URL.

    `--name` and `--path` are mutually exclusive; with neither, a default
    location derives from the source URL.

    \b
    Arguments:
      URL  The git URL of the source catalog repository.

    \b
    Examples:
      # Clone to the default location
      xorq catalog clone git@github.com:acme/analytics-catalog.git
      # Clone under a specific name
      xorq catalog clone git@github.com:acme/analytics-catalog.git --name analytics
      # Clone to an explicit path
      xorq catalog clone git@github.com:acme/analytics-catalog.git --path ./catalogs/analytics
    """
    from xorq.catalog.catalog import Catalog  # noqa: PLC0415

    with click_context_default(ctx):
        match (dest_path, dest_name):
            case (None, None):
                repo_path = None
            case (_, None):
                repo_path = dest_path
            case (None, _):
                repo_path = Catalog.name_to_repo_path(dest_name)
            case (_, _):
                raise click.UsageError("--name and --path are mutually exclusive.")
        catalog = Catalog.clone_from(url, repo_path)
        click.echo(f"Cloned to {catalog.repo_path}")


@cli.command()
@click.argument("name", shell_complete=_complete_entry_or_alias_names)
@json_option
@click.pass_context
def schema(ctx, name, as_json):
    """Show the schemas for a catalog entry.

    Bound entries print a single output schema; unbound (partial) entries
    print both an input and an output schema.

    \b
    Arguments:
      NAME  Entry name or alias.

    \b
    Examples:
      # Formatted schema view
      xorq catalog schema penguins-prod
      # Machine-readable metadata
      xorq catalog schema penguins-prod --json
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        entry = _get_catalog_entry(catalog, name)

        if as_json:
            click.echo(json.dumps(entry.metadata.to_dict(), indent=2))
            return

        type_label = (
            "Partial (unbound)"
            if entry.kind == ExprKind.UnboundExpr
            else "Source (bound)"
        )
        click.echo(f"Type: {type_label}")

        meta = entry.metadata
        for label, schema in (
            ("Schema In", meta.schema_in),
            ("Schema Out", meta.schema_out),
        ):
            if schema is not None:
                click.echo()
                click.echo(f"{label}:")
                for col, dtype in schema.items():
                    click.echo(f"  {col:<24} {dtype}")


def _echo_entry_sources(catalog_entry, con_cache: dict) -> Verdict | None:
    """Print one entry's leaf reports as they arrive; return its verdict.

    The verdict `--json` reports as the entry's ``state``, so the footer counts
    and the exit code cannot classify an entry differently from the document.
    """
    from xorq.catalog.drift import (  # noqa: PLC0415
        entry_verdict,
        format_error,
        format_leaf_report,
        format_no_external,
        format_unchecked,
        iter_leaf_reports,
        read_record,
    )
    from xorq.catalog.enums import Verdict  # noqa: PLC0415

    # A record we cannot read is a defect in what we read rather than evidence
    # about a backend, so it ranks `unreadable` and leaves `unreachable` to the
    # probes, which are the only thing here that reached a source. A defect in a
    # single leaf stays with that leaf: `iter_leaf_reports` reports it
    # `unreadable` and goes on probing the rest.
    record = read_record(catalog_entry)
    if isinstance(record, Exception):
        click.echo(f"  unreadable: {format_error(record)}")
        # The same verdict a leaf-level defect ranks, so the entry-level and
        # leaf-level codes cannot drift apart.
        return Verdict.UNREADABLE
    reports = []
    for report in iter_leaf_reports(record, con_cache):
        for line in format_leaf_report(report):
            click.echo(line)
        reports.append(report)
    if (unchecked := format_unchecked(record)) is not None:
        click.echo(unchecked)
    elif not reports:
        click.echo(format_no_external(record))
    # The same rule `--json` and `EntryReport` read the entry's state off.
    return entry_verdict(record, tuple(reports))


def _announce_entries(
    named_entries: Iterable[tuple[str, CatalogEntry]],
) -> Iterator[tuple[str, CatalogEntry]]:
    """Pass ``named_entries`` through, naming each on stderr before it is probed."""
    for name, catalog_entry in named_entries:
        click.echo(f"checking {name}", err=True)
        yield name, catalog_entry


@cli.command("check-sources")
@click.argument(
    "names", nargs=-1, required=True, shell_complete=_complete_entry_or_alias_names
)
@json_option
@click.option(
    "--progress/--no-progress",
    default=None,
    help="With --json, name each entry on stderr as its probe starts. "
    "Default: on when stderr is a terminal.",
)
@click.pass_context
def check_sources(
    ctx: click.Context, names: tuple[str, ...], as_json: bool, progress: bool | None
) -> None:
    """Compare each entry's recorded source schemas against the live ones.

    Reports; never repairs and never infers. Bundled and pinned sources are
    exempt: a bundled source's bytes are in the archive, and a pinned source
    reads a frozen cache artifact, which is not checked.

    \b
    Exit codes (the worst leaf wins):
      0  every checked source equal; any leaf this version cannot probe is
         named in the output
      2  a source was unreachable, or a leaf or the entry itself was
         unreadable
      3  a source changed, or its table is missing

    A sweep that never started is not a verdict about any source: a name that
    does not resolve, or a catalog that cannot be opened, exits 1, and a usage
    error exits click's own 2. Neither prints a document, so a consumer reads
    the sweep's verdict off the document rather than off a bare 2.

    With --json the whole sweep is buffered and printed once as a single
    document, so a consumer parses a complete report or none at all. Its shape
    is documented in `xorq.catalog.drift`; the exit code is the same either way.
    A dead source can take tens of seconds to fail, so --progress names each
    entry on stderr as its probe starts; stdout still carries only the document.

    \b
    Arguments:
      NAMES  One or more entry names or aliases.

    \b
    Examples:
      xorq catalog check-sources prod-matches staging
      xorq catalog check-sources prod-matches --json
    """
    # One sweep per name, however many times it was asked for, and before
    # either rendering picks it up: probing a repeat twice pays the probe twice
    # and lets the second verdict replace the first, so a source that changed
    # between the two probes could drop out of the answer the exit code was
    # owed for. Deduped here rather than in `drift_document` alone, or the two
    # renderings would not be sweeping the same names.
    names = tuple(dict.fromkeys(names))
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        entries = tuple(_get_catalog_entry(catalog, name) for name in names)

    from xorq.catalog.drift import (  # noqa: PLC0415
        close_cons,
        drift_document,
        roll_up,
    )
    from xorq.catalog.enums import Verdict  # noqa: PLC0415

    # Probing runs outside the handler above, which would turn an exception
    # raised mid-sweep into a ClickException exiting 1 instead of the verdict's
    # code; the sweep reports per-leaf failures itself.
    con_cache = {}
    try:
        if as_json:
            # Printed after the sweep, not during it: a document cut short by a
            # backend that never answers is worse than no document at all.
            named_entries = tuple(zip(names, entries))
            if progress is None:
                progress = click.get_text_stream("stderr").isatty()
            document = drift_document(
                _announce_entries(named_entries) if progress else named_entries,
                con_cache,
            )
            click.echo(json.dumps(document, indent=2))
            exit_code = document["exit_code"]
        else:
            states = []
            for name, catalog_entry in zip(names, entries):
                click.echo(name)
                states.append(_echo_entry_sources(catalog_entry, con_cache))
            # `changed` and `table-missing` share exit code 3, so they are
            # counted by verdict: a missing source is gone, not drifted.
            counts = Counter(states)
            click.echo()
            click.echo(
                f"{len(states)} entries, {counts[Verdict.CHANGED]} drifted, "
                f"{counts[Verdict.TABLE_MISSING]} missing"
            )
            exit_code = roll_up(filter(None, states)).exit_code
    finally:
        close_cons(con_cache)
    ctx.exit(exit_code)


@cli.command("rebase")
@_catalog_pin_shared_options
@click.option(
    "--only-alias",
    "only_aliases",
    multiple=True,
    help="Move only this alias of the source entry onto the new entry (repeatable).",
)
@ignore_venv_mismatch_option
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report the hash a rebase would produce, and catalog nothing.",
)
@click.option(
    "--add/--no-add",
    default=True,
    show_default=True,
    help="Catalog the rebased build; --no-add only writes its build directory.",
)
@click.option(
    "--builds-dir",
    default=None,
    help="Where --no-add writes the build directory (default: builds); only "
    "with --no-add.",
)
@click.option(
    "--rename",
    "renames",
    nargs=3,
    multiple=True,
    metavar="SOURCE OLD NEW",
    help="Read SOURCE's recorded column OLD from its live column NEW, keeping "
    "the name OLD (repeatable).",
)
@click.option(
    "--swap",
    "swaps",
    nargs=2,
    multiple=True,
    metavar="OLD NEW",
    help="Re-point the source OLD to the table NEW beside it, or an external "
    "read to the path NEW (repeatable).",
)
@click.option(
    "--profile",
    default=None,
    metavar="NAME",
    help="Move every --swap onto the stored profile NAME's connection.",
)
@json_option
@click.pass_context
def rebase(
    ctx: click.Context,
    entry: str,
    sync: bool,
    cache_dir: str | None,
    alias: str | None,
    move_aliases: bool,
    use_this_venv: bool,
    only_aliases: tuple[str, ...],
    ignore_venv_mismatch: bool,
    dry_run: bool,
    add: bool,
    builds_dir: str | None,
    renames: tuple[tuple[str, str, str], ...],
    swaps: tuple[tuple[str, str], ...],
    profile: str | None,
    as_json: bool,
) -> None:
    """Re-derive an entry over its live sources and catalog it as a new entry.

    Run it once `xorq catalog check-sources` reports a changed source. The
    recorded expression is rebuilt over the schemas the sources have now; the
    old entry is never edited or removed. The new entry keeps the old one's
    wheels and requirements; `xorq catalog show` prints its ancestor and each
    --swap. A rebuild already cataloged adds nothing (--json: `created` is
    false). Only a lost column an op reads conflicts, yet the output schema
    can change: check stderr's `Output:` line before moving aliases.

    Rebase runs in the entry's own environment: the Python minor it
    recorded, with its wheels and requirements, through `uv tool run`, as
    `xorq catalog run` does. --use-this-venv runs it in the current
    environment instead, which then needs every package the entry uses.
    When uv cannot build that environment, its error is on stderr and rebase
    exits with uv's code; with --json, the document says so (`state`
    unreachable) and the exit code is 2.

    --dry-run writes nothing to the catalog (it may fetch the entry's archive,
    as any rebase does): it prints the hash a rebase would produce, says what
    it would do to the aliases, and exits 3. It does not run the sync's pull,
    so a synced rebase can still refuse an alias the pull moved. --no-add
    writes the rebased build to BUILDS_DIR/<hash>, bundle and ancestor
    included, and prints its path instead of cataloging it, and exits 3; `xorq
    catalog add` on that directory yields the same hash, as long as the
    directory keeps its name, which add takes as the entry's. A directory
    already at that path is never replaced: the rebase is refused before
    building. It does not sync, and takes no --alias, --move-aliases or
    --only-alias, since there is no entry to name. An interrupted --no-add can
    leave a hidden BUILDS_DIR/.<hash>.* stage, safe to delete. With no drift,
    or no source that can be probed, neither writes anything: both print the
    entry's own name and exit 0.

    No alias moves unless asked. --move-aliases moves every alias the old
    entry has once the sync's pull is in, and names any the pull took off it;
    --only-alias moves just the ones it names, each of which must be on the
    old entry or, after the pull, already on the new one (a rerun after a
    failed push). --alias registers another, and is refused if it points at
    any entry but the old or the new one; one already on the old entry moves.
    Aliases left on the old entry are named on stderr. Alias options apply
    only to a new entry: with no drift nothing is written and they are
    ignored, which stderr says, though --only-alias must still name the old
    entry's aliases. A synced rebase stopped after its pull leaves what the
    pull merged in place; when the local catalog then has a commit its remote
    lacks, stderr says so (with --json, `unpushed` is true), and `xorq
    catalog sync` pushes it.

    Prints the resulting entry name on stdout, and the detail on stderr. With
    no drift that name is the entry's own, and nothing is committed. An entry
    with no source check-sources can probe (it names those it cannot; one
    that is down is unreachable instead) is left alone: its own name is printed, and stderr
    says drift was not ruled out.

    A renamed column is a removed one to rebase, unless --rename says which
    live column it is now: `--rename t a b` reads t's recorded column a from
    its live column b, and every op over t still sees a. SOURCE is a source's
    name as `check-sources` prints it; OLD is a column it recorded, and a later
    rebase of the result keeps following the rename. Rebase never guesses a
    rename; a conflict over a lost column lists what each changed source lost
    and gained. A --rename is refused, every one in a single run, when SOURCE
    names no source, or sources on several connections; when OLD is not
    recorded, or is still live (so also with no drift); when NEW is not live;
    or when no source can be probed. One that renames a column of its source
    twice, maps two to one, or renames one to itself is an invalid option. A
    NEW the source had recorded too is allowed, with a warning: rebase can't
    tell a mistyped NEW from a column dropped and replaced by the renamed one.

    --swap points a table source somewhere else: `--swap t u` reads table u,
    in t's namespace on t's connection, wherever the entry read t. OLD is a
    source's name as `check-sources` prints it, found as --rename finds one;
    u is probed against what t recorded, and the rebase goes on as over
    drift, so a swap is a new entry even with no schema change, and one u
    no longer fits conflicts. A read swaps to one path NEW, read by the
    same method and options; a multi-path read is OLD by its paths joined
    with ", ". A bundled read is OLD by its archive path (reads/<hash>.parquet)
    and stays bundled: the new entry carries NEW's bytes. A --swap is
    refused when OLD names no source, sources on several connections, a
    table pinned to a snapshot, or the table OLD already reads (as `aux.t
    t` does). One that swaps a source to itself, twice or to an empty name
    is an invalid option. A --rename beside it names the swapped source by
    OLD, as recorded, and its conflict hints do too. Once every source is
    probed, a swap is refused beside any source it leaves that changed, is
    gone or could not be probed: rebase without --swap first, so each new
    entry carries one kind of change; a swap of every source never is. A
    source whose table is gone conflicts; --swap it onto its replacement.

    --profile NAME moves every swapped source onto the connection of the
    profile saved as NAME, by `Profile.from_con(con).save(alias=NAME)`
    (`--swap t t --profile prod` reads t there). It needs a --swap; an
    unsaved NAME is an invalid option, and a swap onto its own table on its
    own connection is refused. NAME may be another backend type: the
    rebuilt entry is compiled for each backend it runs on, and an op that
    backend cannot compile conflicts.

    \b
    Exit codes:
      0  no drift, drift not ruled out (no source could be probed), or
         the rebase succeeded
      1  refused, or failed: the name does not resolve, the catalog does
         not open, the entry is pinned, some but not all of its sources
         cannot be probed, with --use-this-venv the entry was built on
         another Python minor or records none (--ignore-venv-mismatch
         overrides it, with a warning), --only-alias names an alias on
         neither the old entry nor the new one (an unregistered one before the probe), --alias
         names an alias on another entry than the old or new one (once
         there is a new entry), ENTRY is an alias the pull moved or
         removed, a --rename or --swap is refused (see above), a probed
         source matched no source of the loaded expression, --no-add found
         its BUILDS_DIR/<hash> taken, or a write failed (the new entry and
         its alias moves are rolled back locally; if that fails too, the
         error names what is left, and --json says rollback-failed)
      2  a source was unreachable or unreadable (a --swap's other
         sources included), its database is missing, or its reads
         disagree on its live schema; the record is unreadable or lacks
         its wheel or requirements; the sync's pull failed; or the options
         were invalid (--move-aliases with --only-alias, --no-add with
         --dry-run or an alias option, --builds-dir without --no-add, a
         second -a, a --rename that repeats a column of its source, maps
         two to one or renames one to itself, a --swap that swaps a source
         to itself (without --profile), twice or to an empty name, a
         --profile with no --swap or no stored profile); nothing written
      3  a rebase was derived but not cataloged: --dry-run printed its
         hash, or --no-add its build directory
      4  conflict: an op no longer fits its new inputs or does not
         compile on its backend, or a source's table is gone; stderr names
         the op (if one failed) and the sources involved, with their
         recorded and live schemas, and any columns each changed source
         lost and gained; nothing written
      5  rebased locally, but the sync's push failed: the new entry is
         printed and its alias moves are kept; `xorq catalog sync`
         (pull, then push) finishes it

    With --json, stdout is one document, printed once the rebase has ended
    and nothing else; its `state` and `exit_code` sit at the root, and the
    exit code is the process's. Every outcome of rebasing a resolved entry
    prints one, a failed write included; a warning the rebase raises goes in
    its `warnings`, not on stderr. A rebase that never started (the name
    does not resolve, the catalog does not open, or the options are invalid)
    prints none, only the error on stderr. Its shape is documented in
    `xorq.catalog.rebase`.

    \b
    Arguments:
      ENTRY  An entry name or alias.

    \b
    Examples:
      xorq catalog rebase prod-matches
      xorq catalog rebase prod-matches --move-aliases
      xorq catalog rebase prod-matches --only-alias prod -a matches-v2
      xorq catalog rebase prod-matches --json
      xorq catalog rebase prod-matches --dry-run
      xorq catalog rebase prod-matches --no-add --builds-dir builds
      xorq catalog rebase prod-matches --rename matches team_id team
      xorq catalog rebase prod-matches --swap matches matches_v2
      xorq catalog rebase prod-matches --swap data/m25.parquet data/m26.parquet
      xorq catalog rebase prod-matches --swap matches matches_v2 \\
          --rename matches team_id team
      xorq catalog rebase prod-matches --swap matches matches \\
          --swap teams teams --profile prod
    """
    from xorq.catalog.drift import format_leaf_report  # noqa: PLC0415
    from xorq.catalog.enums import RebaseStatus, Verdict  # noqa: PLC0415
    from xorq.catalog.exceptions import (  # noqa: PLC0415
        RebaseError,
        RebaseOptionsError,
    )
    from xorq.catalog.rebase import (  # noqa: PLC0415
        RebaseOptions,
        rebase_document,
        rebase_entry,
    )

    # Checked before the entry resolves, so a bad combination is a usage error.
    try:
        RebaseOptions(
            alias=alias,
            move_aliases=move_aliases,
            only_aliases=only_aliases,
            dry_run=dry_run,
            add=add,
            builds_dir=builds_dir,
            renames=renames,
            swaps=swaps,
            profile=profile,
        )
    except RebaseOptionsError as e:
        raise click.UsageError(str(e)) from e
    if not use_this_venv:
        _run_in_entry_env(
            ctx,
            entry,
            exit_2_is_usage=False,
            in_process_without_env=True,
            without_document=_rebase_rerun_document if as_json else None,
        )

    document = None
    # One scope from resolving the entry to printing the document: under --json
    # whatever warns goes in the document, and whatever raises is handled.
    with ExitStack() as stack:
        caught = stack.enter_context(warnings.catch_warnings(record=True))
        if not as_json:
            # Without --json each one goes on stderr as the document words it,
            # not as a source line, and whatever the rebase then raised.
            stack.callback(
                lambda: [
                    click.echo(f"{w.category.__name__}: {w.message}", err=True)
                    for w in caught
                ]
            )
        stack.enter_context(click_context_catalog(ctx))
        catalog = ctx.obj.make_catalog(init=False)
        catalog_entry = _get_catalog_entry(catalog, entry)
        entry_alias = _given_alias(catalog, entry)
        try:
            with saying_unpushed(catalog, sync):
                result = rebase_entry(
                    catalog_entry,
                    alias=alias,
                    move_aliases=move_aliases,
                    only_aliases=only_aliases,
                    sync=sync,
                    ignore_mismatch=ignore_venv_mismatch,
                    cache_dir=_get_cache_dir(cache_dir),
                    entry_alias=entry_alias,
                    dry_run=dry_run,
                    add=add,
                    builds_dir=builds_dir,
                    renames=renames,
                    swaps=swaps,
                    profile=profile,
                )
        except Exception as e:
            # The handler prints an error and no document; with --json, a
            # failure after the entry resolved is an outcome the document
            # reports. `--pdb` takes any other error, which it can inspect; a
            # refusal is no bug to step into.
            if not as_json or (_pdb_active(ctx) and not isinstance(e, RebaseError)):
                raise
            result = e
        if as_json:
            # Printed once the rebase has ended, not during it, and alone: the
            # document carries what stderr would, so nothing else is printed.
            document = rebase_document(catalog_entry, result, caught)
            click.echo(json.dumps(document, indent=2))
    if document is not None:
        # The process exits with the document's own code, as `check-sources`
        # does.
        ctx.exit(document["exit_code"])
    if (conflict := result.conflict) is not None:
        if conflict.op_name is None:
            gone = [r for r in conflict.sources if r.verdict == Verdict.TABLE_MISSING]
            names = ", ".join(f"{r.leaf.kind} {r.leaf.name}" for r in gone)
            verb = "is" if len(gone) == 1 else "are"
            click.echo(
                f"{result.old_entry.name}: conflict: {names} {verb} gone", err=True
            )
        else:
            names = ", ".join(f"{r.leaf.kind} {r.leaf.name}" for r in conflict.sources)
            click.echo(
                f"{result.old_entry.name}: conflict: {conflict.op_name} cannot be "
                f"rebuilt; sources in entry: {names}",
                err=True,
            )
        # One block per source, as `check-sources` prints it.
        for report in conflict.sources:
            for line in format_leaf_report(report):
                click.echo(line, err=True)
        if conflict.op_name is not None:
            # The op's own error; a gone table's blocks already say it all.
            click.echo(conflict.detail, err=True)
        for hint in conflict.hints:
            click.echo(hint, err=True)
        if alias:
            click.echo(f"Alias {alias!r} not added: the rebase conflicted", err=True)
        if move_aliases or only_aliases:
            click.echo("Aliases not moved: the rebase conflicted", err=True)
        ctx.exit(result.status.exit_code)
    for report in result.reports:
        if report.verdict == Verdict.CHANGED:
            for line in format_leaf_report(report):
                click.echo(line, err=True)
    old, new = result.old_entry.name, result.new_entry.name
    for rename in result.renames or ():
        click.echo(f"Renamed {rename}", err=True)
    if result.output_changes is not None:
        # The output's own columns: a source's new type can retype derived ones.
        changes = ", ".join(map(str, result.output_changes)) or "unchanged"
        click.echo(f"Output: {changes}", err=True)
    if result.status in (RebaseStatus.NOOP, RebaseStatus.UNPROBED):
        click.echo(
            f"{old}: no drift"
            if result.status == RebaseStatus.NOOP
            else f"{old}: no source can be probed ({', '.join(result.unprobed)}); "
            "nothing done, drift not ruled out",
            err=True,
        )
        if alias:
            click.echo(f"Alias {alias!r} not added: nothing to rebase", err=True)
        if move_aliases or only_aliases:
            click.echo("Aliases not moved: nothing to rebase", err=True)
    elif result.status == RebaseStatus.PREVIEW:
        click.echo(
            f"Would rebase {old} -> {result.new_hash}; nothing cataloged", err=True
        )
        _report_aliases(
            result.aliases,
            old,
            result.new_hash,
            "--move-aliases or --only-alias",
            would=True,
        )
        click.echo(result.new_hash)
        ctx.exit(result.status.exit_code)
    elif result.status == RebaseStatus.BUILT:
        click.echo(
            f"Built {old} -> {result.new_hash}, not cataloged; "
            f"`xorq catalog add {result.build_path}` adds it",
            err=True,
        )
        click.echo(result.build_path)
        ctx.exit(result.status.exit_code)
    else:
        kept = "" if result.created else " (already cataloged; existing archive kept)"
        if result.push_error is None:
            click.echo(f"Rebased {old} -> {new}{kept}", err=True)
        else:
            click.echo(
                f"Rebased {old} -> {new}{kept} locally; push failed: "
                f"{result.push_message}; {result.sync_hint}",
                err=True,
            )
        _report_aliases(result.aliases, old, new, "--move-aliases or --only-alias")
    click.echo(new)
    ctx.exit(result.status.exit_code)


def _resolve_lineage(dag: LineageDAG, handle: str, name: str) -> tuple[dict, ...]:
    """Nodes a `--node`/`--expand` handle names, or a pointer to the listing."""
    if matches := dag.resolve(handle):
        return matches
    raise click.ClickException(
        f"No lineage node matches {handle!r} — run "
        f"'xorq catalog lineage {name} --level boundaries' to see the "
        f"available ids, kinds and hashes."
    )


def _lineage_boundary_line(node: dict) -> str:
    from xorq.common.utils.lineage_utils import compact_node_label  # noqa: PLC0415

    return f"{node['id']}\t{node['boundary_kind']}\t{compact_node_label(node)}"


def _lineage_boundaries_lines(
    dag: LineageDAG, nodes: tuple[dict, ...], *, capabilities: bool = False
) -> Iterator[str]:
    """One line per boundary: id, kind, and the compact label's facts.

    Non-boundary nodes appear too when selected by handle -- a `--node` query
    should never answer with nothing for a node that exists. Capability lines are
    for that expansion case only: on the full listing they would double the
    output with what the kind column already implies.
    """
    for node in nodes:
        yield _lineage_boundary_line(
            node if node.get("boundary_kind") else {**node, "boundary_kind": "-"}
        )
        if capabilities and (dims := dag.capabilities(node)):
            yield f"# capabilities\t{node['id']}\t{','.join(dims)}"
        if (nested_root := node.get("nested_root")) is not None:
            n_nodes = len(dag.compact(scope=node["id"])["nodes"])
            plural = "" if n_nodes == 1 else "s"
            yield f"# nested\t{node['id']}\t{n_nodes} node{plural}\troot={nested_root}"


@cli.command()
@click.argument("name", shell_complete=_complete_entry_or_alias_names)
@click.option(
    "-l",
    "--level",
    type=click.Choice(("compact", "boundaries", "raw")),
    default="compact",
    show_default=True,
    help="How much lineage detail to print.",
)
@click.option(
    "--node",
    "handle",
    default=None,
    help="Expand one node: a snapshot hash, an @label, a tag value, or a "
    "boundary kind. Scopes every level to the match(es).",
)
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(("text", "mermaid")),
    default="text",
    show_default=True,
    help="Render the graph as a text tree or a mermaid flowchart.",
)
@click.option(
    "--expand",
    "expand_handle",
    default=None,
    help="List this node's columns under it: name and type per field, and both "
    "sides of a Flight boundary's schema change. Same handle forms as --node.",
)
@click.option(
    "-u",
    "--upstreams",
    is_flag=True,
    default=False,
    help="Join in each catalog source's own lineage from its entry's sidecar, "
    "under the source's RemoteTable, down to --upstream-depth entries.",
)
@click.option(
    "--upstream-depth",
    type=click.IntRange(min=1),
    default=3,
    show_default=True,
    help="With --upstreams: how many entry levels to join.",
)
@click.pass_context
def lineage(
    ctx: click.Context,
    name: str,
    level: str,
    handle: str | None,
    fmt: str,
    expand_handle: str | None,
    upstreams: bool,
    upstream_depth: int,
) -> None:
    """Show the lineage recorded in an entry's metadata sidecar.

    The sidecar stores one node table with scope-tagged edges; the compact
    boundary tree is derived from it, so no level re-walks the expression.

    `--level` picks how much detail, `--node` picks how much of the graph,
    `--format` picks the rendering, and `--expand` opens a node up: its columns
    are listed under it in the tree, or inside it in the diagram. With `--node`,
    the compact level prints the subtree feeding that node, including a Flight
    boundary's nested input lineage. A handle matching several nodes (a kind, a
    tag) prints each match in turn.

    The TUI's Lineage panel expands the same way, with `]` and `[` on the node
    under its cursor.

    An entry's lineage stops at its catalog sources: each upstream entry's
    graph is in that entry's own sidecar. `--upstreams` joins them back in,
    each under its source's RemoteTable, to `--upstream-depth` entry levels;
    every level, `--node` and `--expand` then see the joined graph. An upstream
    written by an older xorq already holds its own upstreams, so it is joined as
    written and not descended into. An upstream that is not expanded (not in
    this catalog, past the depth bound, with no lineage or an unreadable
    sidecar) is named on stderr and the rest prints. In the TUI's Lineage
    panel, `u` on a source's row opens its upstream one level at a time.

    \b
    Levels:
    - `compact` (default)—the boundary-only tree, as the TUI renders it.
    - `boundaries`—one tab-separated line per boundary: id, kind, label.
    - `raw`—the stored lineage as JSON; pipe it to `jq`.

    \b
    Formats:
    - `text` (default)—the level's own format: a tree, a listing, or JSON.
    - `mermaid`—a `flowchart TD` to paste into docs or an issue. Edges point
      downstream, so sources sit at the top, and a Flight boundary's nested
      input lineage becomes a `subgraph`. With `--level compact` it draws the
      boundary graph; with `--level raw`, the expanded one, where the runs
      collapsed into `via` become real nodes. `--level boundaries` has no graph
      to draw and is rejected. A `--node` handle matching several nodes emits
      one `flowchart` block per match—paste them one at a time.

    \b
    Arguments:
      NAME  Entry name or alias.

    \b
    Examples:
      # The tree the TUI shows
      xorq catalog lineage penguins-prod
      # Grep-able boundary list
      xorq catalog lineage penguins-prod --level boundaries
      # Every stored field, for jq
      xorq catalog lineage penguins-prod --level raw | jq '.nodes[0]'
      # What feeds one node, addressed by its content hash
      xorq catalog lineage penguins-prod --node 8f3a91c2e4
      # Every UDXF's stored facts, addressed by kind
      xorq catalog lineage penguins-prod --node flight_udxf --level raw
      # A catalog-tagged source, addressed by tag value
      xorq catalog lineage penguins-prod --node catalog-source
      # A mermaid diagram, whole graph or one node's upstream
      xorq catalog lineage penguins-prod --format mermaid
      xorq catalog lineage penguins-prod --node flight_udxf -f mermaid
      # The same diagram expanded to every op, not just the boundaries
      xorq catalog lineage penguins-prod --level raw --format mermaid
      # What flows through one node: its columns, in the tree or in the diagram
      xorq catalog lineage penguins-prod --expand @cached_node_14
      xorq catalog lineage penguins-prod -f mermaid --expand @cached_node_14
      # The graph through its catalog sources, two entries deep
      xorq catalog lineage penguins-prod --upstreams --upstream-depth 2
    """
    from xorq.common.utils.lineage_utils import (  # noqa: PLC0415
        LineageDAG,
        format_compact_lineage,
        format_mermaid_lineage,
        join_upstream_lineage,
    )

    if fmt == "mermaid" and level == "boundaries":
        raise click.UsageError(
            "--format mermaid renders a graph; 'boundaries' is a flat listing. "
            "Use --level compact for the boundary graph or --level raw for the "
            "expanded one."
        )
    # --expand lists a node's columns inside a rendered tree or diagram. The flat
    # listing and the raw JSON already carry every stored schema, so there is
    # nothing there for it to add.
    if expand_handle is not None and not (fmt == "mermaid" or level == "compact"):
        raise click.UsageError(
            f"--expand lists a node's columns in the rendered tree or diagram, "
            f"which --level {level} with --format text does not draw "
            f"(--level raw already prints every stored field as JSON). "
            f"Use --level compact, or --format mermaid."
        )

    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        entry = _get_catalog_entry(catalog, name)

        dag = entry.metadata.lineage
        if dag is None or not dag.nodes:
            # A sidecar written before lineage existed, or an expression with none.
            raise click.ClickException(
                f"Entry {name!r} has no lineage in its metadata sidecar — "
                f"rebuild it with a current xorq to record one."
            )
        if upstreams:

            def lineage_of(entry_name: str) -> LineageDAG | None:
                try:
                    upstream = catalog.get_catalog_entry(entry_name)
                except ValueError:
                    return None
                # An entry whose sidecar records no lineage is present, with
                # nothing to splice -- not absent.
                return upstream.metadata.lineage or LineageDAG(
                    nodes=(), edges=(), root=""
                )

            joined = join_upstream_lineage(dag, lineage_of, upstream_depth)
            dag = joined.dag
            # stderr, so --level raw stays one JSON document on stdout
            for note in joined.notes:
                click.echo(f"# upstreams: {note}", err=True)

        selected = dag.nodes if handle is None else _resolve_lineage(dag, handle, name)
        expand_ids = (
            ()
            if expand_handle is None
            else tuple(n["id"] for n in _resolve_lineage(dag, expand_handle, name))
        )

        if fmt == "mermaid":
            # `--level raw` is the stored graph: the same diagram with the runs
            # that compact() folds into `via` drawn as real nodes. --expand is the
            # other axis -- what flows through a node, not what surrounds it.
            def render(dag: LineageDAG, root: str | None = None) -> str:
                return format_mermaid_lineage(
                    dag, root=root, raw=level == "raw", expand_columns=expand_ids
                )
        else:

            def render(dag: LineageDAG, root: str | None = None) -> str:
                return format_compact_lineage(dag, root=root, expand_columns=expand_ids)

        # `--format mermaid` renders a graph at every level it accepts, so it
        # takes precedence over the level's own listing format.
        match (level if fmt == "text" else "graph", handle):
            case ("raw", None):
                click.echo(json.dumps(dag.to_dict(), indent=2, default=str))
            case ("raw", _):
                click.echo(json.dumps(list(selected), indent=2, default=str))
            case ("boundaries", None):
                for line in _lineage_boundaries_lines(dag, dag.boundaries()):
                    click.echo(line)
            case ("boundaries", _):
                for line in _lineage_boundaries_lines(dag, selected, capabilities=True):
                    click.echo(line)
            case (_, None):
                click.echo(render(dag))
            case _:
                # One subtree per match, blank-line separated.
                for i, node in enumerate(selected):
                    if i:
                        click.echo()
                    click.echo(render(dag, root=node["id"]))


@cli.command()
@click.argument("name", shell_complete=_complete_entry_or_alias_names)
@json_option
@click.option(
    "--raw",
    "as_raw",
    is_flag=True,
    default=False,
    help="Print the metadata sidecar file as-is (YAML).",
)
@click.pass_context
def show(ctx: click.Context, name: str, as_json: bool, as_raw: bool) -> None:
    """Show full metadata for a catalog entry.

    Prints name, aliases, kind, backends, the entry it was rebased from,
    schemas, parameters, builders, cache key, and more. `--json` and `--raw`
    are mutually exclusive.

    \b
    Arguments:
      NAME  Entry name or alias.

    \b
    Examples:
      # Human-readable metadata
      xorq catalog show penguins-prod
      # Structured sidecar metadata as JSON
      xorq catalog show penguins-prod --json
    """
    if as_json and as_raw:
        raise click.UsageError("--json and --raw are mutually exclusive.")

    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        entry = _get_catalog_entry(catalog, name)

        if as_raw:
            click.echo(entry.metadata_path.read_text(), nl=False)
            return

        if as_json:
            data = dict(entry.sidecar_metadata)
            if "expr_metadata" in data:
                # normalize through the parser so legacy sidecars present the
                # same sql_queries shape as `schema --json`; --raw stays verbatim
                data["expr_metadata"] = entry.metadata.to_dict()
            click.echo(json.dumps(data, indent=2, default=str))
            return

        meta = entry.metadata
        type_label = {
            ExprKind.UnboundExpr: "Partial (unbound)",
            ExprKind.Source: "Source (bound)",
            ExprKind.Expr: "Expression",
            ExprKind.Composed: "Composed",
            ExprKind.ExprBuilder: "Expression Builder",
        }.get(entry.kind, str(entry.kind))
        click.echo(f"{'Name:':<15} {entry.name}")
        aliases = tuple(a.alias for a in entry.aliases)
        if aliases:
            click.echo(f"{'Aliases:':<15} {', '.join(aliases)}")
        click.echo(f"{'Type:':<15} {type_label}")
        if meta.root_tag:
            click.echo(f"{'Root tag:':<15} {meta.root_tag}")
        backends = entry.backends
        if backends:
            click.echo(f"{'Backends:':<15} {', '.join(backends)}")
        click.echo(
            f"{'Content local:':<15} {'yes' if entry.is_content_local else 'no'}"
        )
        if entry.rebased_from:
            click.echo(f"{'Rebased from:':<15} {entry.rebased_from}")
        for swapped in entry.swapped_sources:
            click.echo(f"{'Swapped:':<15} {swapped}")
        if meta.composed_from:
            click.echo(f"{'Composed from:':<15} {len(meta.composed_from)}")
        if meta.projected_cache_key and meta.projected_cache_key.key:
            click.echo(f"{'Cache key:':<15} {meta.projected_cache_key.key}")
        if meta.params:
            click.echo()
            click.echo("Params:")
            for p in meta.params:
                tail = f" = {p['default']!r}" if "default" in p else ""
                click.echo(f"  {p['param_name']:<24} {p['type']}{tail}")
        if meta.builders:
            click.echo()
            click.echo("Builders:")
            for builder in meta.builders:
                click.echo(f"  Type: {builder.get('type', 'unknown')}")
                for key, value in builder.items():
                    if key == "type":
                        continue
                    if isinstance(value, (list, tuple)):
                        if value:
                            click.echo(f"    {key}: {', '.join(str(v) for v in value)}")
                    elif value is not None:
                        click.echo(f"    {key}: {value}")
        for label, schema in (
            ("Schema In", meta.schema_in),
            ("Schema Out", meta.schema_out),
        ):
            if schema is not None:
                click.echo()
                click.echo(f"{label}:")
                for col, dtype in schema.items():
                    click.echo(f"  {col:<24} {dtype}")


@cli.command()
@click.pass_context
def check(ctx):
    """Validate the catalog for consistency.

    Verifies that entries declared in the catalog manifest are present on
    disk, that aliases point to existing entries, and that recorded
    metadata matches actual content. Prints `OK` on success; otherwise
    exits non-zero with a description of the inconsistency.
    """
    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        catalog.assert_consistency()
        click.echo("OK")


@cli.command()
@click.option(
    "--dry-run/--no-dry-run", default=True, help="List orphans without deleting."
)
@click.pass_context
def gc(ctx: click.Context, dry_run: bool) -> None:
    """Remove local pointer-store orphans; hosted GC is server-owned."""
    from xorq.catalog.backend import GitPointerBackend  # noqa: PLC0415

    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        if not isinstance(catalog.backend, GitPointerBackend):
            raise click.ClickException(
                "gc is only supported for pointer-backend catalogs"
            )
        orphans = catalog.backend.gc_content_store(dry_run=dry_run)
        if not orphans:
            click.echo("No orphaned content store objects found.")
        else:
            action = "Would delete" if dry_run else "Deleted"
            for key in orphans:
                click.echo(f"  {action}: {key}")
            click.echo(
                f"\n{len(orphans)} orphan(s) {'found' if dry_run else 'deleted'}."
            )


@cli.command()
@json_option
@click.pass_context
def log(ctx: click.Context, as_json: bool) -> None:
    """Show the catalog's history as structured operations.

    These are the same operations `xorq catalog replay` consumes when
    copying a catalog.

    \b
    Examples:
      xorq catalog log
      xorq catalog log --json | jq '.[] | select(.type == "Add")'
    """

    from xorq.catalog.replay import Replayer  # noqa: PLC0415

    with click_context_catalog(ctx):
        catalog = ctx.obj.make_catalog(init=False)
        replayer = Replayer(from_catalog=catalog)
        if as_json:
            click.echo(
                json.dumps(
                    [
                        {"type": type(op).__name__, **attr.asdict(op)}
                        for op in replayer.ops
                    ],
                    indent=2,
                )
            )
        else:
            replayer.print_plan()


@cli.command()
@click.argument("target_path", type=click.Path(file_okay=False))
@env_options
@gcs_option
@content_store_option
@click.option(
    "--remote-url",
    default=None,
    help="Git remote URL for the target catalog (sets origin and pushes).",
)
@click.option(
    "--preserve-commits/--no-preserve-commits",
    default=True,
    show_default=True,
    help="Preserve original commit authors and timestamps.",
)
@click.option("--force", is_flag=True, help="Force-push to the remote.")
@click.option(
    "--dry-run", is_flag=True, help="Show what would be replayed without executing."
)
@click.option(
    "--rebuild",
    is_flag=True,
    help="Rebuild each entry under current code (refreshes build_metadata and entry hashes).",
)
@click.pass_context
def replay(
    ctx,
    target_path,
    env_file,
    env_prefix,
    gcs,
    content_store_type,
    remote_url,
    preserve_commits,
    force,
    dry_run,
    rebuild,
):
    """Replay the catalog's operation log into a target catalog.

    Useful for mirroring a catalog with a different remote backend, or
    for migrating between storage providers.

    With `--rebuild`, each entry is re-added under current code: entries
    with no catalog references are re-added from their stored expression;
    entries containing catalog references (Composed, or ExprBuilder
    wrapping a composition) have each catalog source loaded again from its
    already-rebuilt entry in the target catalog, under the operations the
    entry stored (`--code` is not evaluated again). Outer builder
    wrappings pass through untouched.

    \b
    Arguments:
      TARGET_PATH  Filesystem path where the target catalog is initialized.

    \b
    Examples:
      # Preview the operations that would be replayed
      xorq catalog replay ./mirrored-catalog --dry-run
      # Replay into a new catalog and push to a fresh remote
      xorq catalog replay ./mirrored-catalog --env-file .env.target.s3 --remote-url git@github.com:acme/mirror-catalog.git
      # Replay into a hosted catalog (the remote is required before uploads)
      xorq catalog replay ./hosted-catalog --content-store presigned --remote-url https://catalog.example/acme/mirror.git
    """
    from xorq.catalog.catalog import Catalog, _format_push_failures  # noqa: PLC0415
    from xorq.catalog.exceptions import CatalogPushError  # noqa: PLC0415
    from xorq.catalog.replay import Replayer  # noqa: PLC0415

    with click_context_catalog(ctx):
        source = ctx.obj.make_catalog(init=False)
        replayer = Replayer(from_catalog=source, rebuild=rebuild)
        if dry_run:
            replayer.print_plan()
            return
        _require_hosted_remote_url(content_store_type, remote_url)
        annex = _resolve_annex_option(env_file, env_prefix, gcs)
        content_store_config = _resolve_content_store_option(content_store_type, gcs)
        _check_backend_exclusive_cli(content_store_config, annex)
        hosted = _checked_hosted_config(content_store_config, remote_url)
        target = Catalog.from_repo_path(
            target_path, annex=annex, content_store_config=content_store_config
        )
        # A hosted binding is validated before replay uploads anything.
        origin = (
            _set_catalog_remote(target, remote_url, hosted)
            if hosted is not None
            else None
        )
        replayer.replay(target, preserve_commits=preserve_commits)
        click.echo(f"Replayed {len(replayer.ops)} operations into {target_path}")
        if remote_url and origin is None:
            origin = target.set_remote(catalog_constants.DEFAULT_REMOTE, remote_url)
        if origin is not None:
            main_branch = catalog_constants.MAIN_BRANCH
            annex_branch = catalog_constants.ANNEX_BRANCH
            refspec_prefix = "+" if force else ""
            push_failures = list(
                _format_push_failures(
                    origin.push(f"{refspec_prefix}{main_branch}:{main_branch}"),
                    origin.name,
                )
            )
            if annex_branch in target.repo.heads:
                push_failures.extend(
                    _format_push_failures(
                        origin.push(f"{refspec_prefix}{annex_branch}:{annex_branch}"),
                        origin.name,
                    )
                )
            if push_failures:
                raise CatalogPushError(f"push failed: {'; '.join(push_failures)}")
            origin.fetch()
            target.repo.heads[main_branch].set_tracking_branch(origin.refs[main_branch])
            if annex_branch in target.repo.heads:
                target.repo.heads[annex_branch].set_tracking_branch(
                    origin.refs[annex_branch]
                )
            click.echo(f"Pushed to {remote_url}")


@cli.command("embed-readonly")
@env_options
@gcs_option
@click.pass_context
def embed_readonly(ctx, env_file, env_prefix, gcs):
    """Embed read-only S3 credentials into the catalog's git-annex branch.

    Lets consumers cloning the catalog fetch annexed content without
    supplying credentials of their own. One of `--env-file` or
    `--env-prefix` is required.

    Before embedding, the command probes the bucket by initiating (and
    canceling) a multipart upload with the supplied credentials. If that
    write succeeds, the credentials aren't read-only and the command
    raises an error instead of embedding them. Embedding sets
    `embedcreds=yes` on the S3 remote config and writes the result to
    `remote.log` on the git-annex branch.

    \b
    Examples:
      xorq catalog embed-readonly --env-file .env.catalog.readonly
      xorq catalog embed-readonly --env-prefix XORQ_CATALOG_RO_
    """
    with click_context_catalog(ctx):
        ro_config = _resolve_annex_option(env_file, env_prefix, gcs)
        if ro_config is None:
            raise click.UsageError(
                "Provide --env-file or --env-prefix for the read-only credentials."
            )
        catalog = ctx.obj.make_catalog(init=False)
        catalog.embed_readonly(ro_config)
        click.echo(f"Embedded read-only credentials into {catalog.repo_path}")


def _get_catalog_entry(catalog, name):
    """Look up an entry by name or alias, raising a helpful ClickException."""
    try:
        return catalog.get_catalog_entry(name, maybe_alias=True)
    except (ValueError, AssertionError) as err:
        raise click.ClickException(
            f"Entry {name!r} not found — run 'xorq catalog list' "
            f"or 'xorq catalog list-aliases' to see available entries and aliases."
        ) from err


def _given_alias(catalog: Catalog, entry: str) -> str | None:
    """``entry`` if it names an alias: resolved before a pull, which may move it."""
    return entry if entry in catalog.list_aliases() else None


def _report_aliases(
    aliases: AliasOutcome, old: str, new: str, move_hint: str, *, would: bool = False
) -> None:
    """One stderr line per alias named, or seen on ``old``, for the entry derived
    from it; ``move_hint`` names the command's options that move what was left.
    ``would`` reports a plan not carried out, as a preview's."""
    moved, added, left = (
        ("Would move", "Would add", "would stay")
        if would
        else ("Moved", "Added", "left")
    )
    for name in aliases.moved:
        click.echo(f"{moved} alias {name!r} -> {new}", err=True)
    for name in aliases.added:
        click.echo(f"{added} alias {name!r} -> {new}", err=True)
    for name in aliases.already:
        click.echo(f"Alias {name!r} already on {new}", err=True)
    for name in aliases.unmoved:
        click.echo(
            f"Alias {name!r} not moved: no longer on {old} after the pull", err=True
        )
    # 0.4.5's rebase moved every alias by default; what stays behind is said.
    if aliases.left:
        click.echo(
            f"Aliases {left} on {old}: {', '.join(aliases.left)}; pass {move_hint} "
            "to move them",
            err=True,
        )


def _eval_entry(catalog_entry, code, instream=None, cache_dir=None, con_cache=None):
    """Evaluate a single catalog entry to an expression.

    ``con_cache`` (a dict or a ``SessionPool``) hydrates the entry's
    connections; ``None`` connects each profile anew.
    """
    from xorq.catalog.bind import _eval_code, _make_source_expr  # noqa: PLC0415

    match catalog_entry.kind:
        case ExprKind.UnboundExpr:
            import pyarrow as pa  # noqa: PLC0415

            from xorq.common.utils.graph_utils import replace_unbound  # noqa: PLC0415
            from xorq.common.utils.io_utils import maybe_open  # noqa: PLC0415
            from xorq.expr.api import read_pyarrow_stream  # noqa: PLC0415

            loaded_expr = catalog_entry.load_expr(
                cache_dir=cache_dir, con_cache=con_cache
            )
            try:
                with maybe_open(instream, "rb") as stream:
                    input_expr = read_pyarrow_stream(stream)
            except (pa.ArrowInvalid, pa.ArrowException) as err:
                raise click.ClickException(
                    f"Entry {catalog_entry.name!r} is an unbound expression — "
                    f"pipe Arrow data into it or pass a source entry: "
                    f"'xorq catalog run SOURCE {catalog_entry.name} -o - -f csv'."
                ) from err
            expr = replace_unbound(loaded_expr, input_expr.op())
        case ExprKind.Source | ExprKind.Expr | ExprKind.Composed | ExprKind.ExprBuilder:
            expr = _make_source_expr(
                catalog_entry, cache_dir=cache_dir, con_cache=con_cache
            )
        case _:
            raise click.ClickException(
                f"Unsupported entry kind {catalog_entry.kind!r} for 'run'."
            )

    if code is not None:
        expr = _eval_code(code, expr)

    return expr


def _parse_rename_params(raw_rename_params):
    """Parse repeatable ``--rename-params entry,old,new`` strings.

    Returns ``{entry_name: {old_label: new_label}}``.
    """
    result = {}
    errors = []
    for spec in raw_rename_params:
        parts = tuple(p.strip() for p in spec.split(","))
        if len(parts) != 3:
            errors.append(f"Expected 'entry,old_name,new_name', got {spec!r}")
            continue
        entry_name, old, new = parts
        result.setdefault(entry_name, {})[old] = new
    if errors:
        raise click.BadParameter("\n".join(errors))
    return result


def _compose_expr(
    catalog, entries, code, rename_map=None, cache_dir=None, con_cache=None
):
    """Build a composed expression from catalog entries and/or inline code.

    ``con_cache`` hydrates the source entry's connections, as in
    ``_eval_entry``.
    """

    from xorq.catalog.bind import (  # noqa: PLC0415
        _eval_code,
        _resolve_source,
    )
    from xorq.common.utils.graph_utils import rename_params  # noqa: PLC0415

    if not entries:
        raise click.UsageError("At least one entry is required.")

    rename_map = rename_map or {}

    catalog_entries = {
        name: catalog.get_catalog_entry(name, maybe_alias=True) for name in entries
    }

    unknown = set(rename_map) - set(catalog_entries)
    if unknown:
        raise click.BadParameter(
            f"Unknown entry name(s) in --rename-params: {', '.join(sorted(unknown))}"
        )

    source_entry, *transform_entries = catalog_entries.values()

    source_name, *transform_names = entries

    # Fast path: delegate to ExprComposer when no per-entry transformations are needed
    if not rename_map and cache_dir is None:
        from xorq.catalog.composer import ExprComposer  # noqa: PLC0415

        return ExprComposer(
            source=source_entry,
            transforms=transform_entries,
            code=code,
            con_cache=con_cache,
        ).expr

    def _load(entry):
        return entry.load_expr(cache_dir=cache_dir, con_cache=con_cache)

    if source_name in rename_map:
        source_expr = rename_params(_load(source_entry), rename_map[source_name])
    else:
        source_expr = _load(source_entry)

    source_tagged, resolved_con = _resolve_source(source_expr, None, None)

    if transform_entries:
        from xorq.catalog.bind import _ensure_remote  # noqa: PLC0415
        from xorq.common.utils.graph_utils import replace_unbound  # noqa: PLC0415
        from xorq.expr.relations import RemoteTable, gen_name  # noqa: PLC0415

        def _bind_one_with_rename(current_expr, entry_and_name):
            entry, name = entry_and_name
            if name in rename_map:
                transform_expr = rename_params(_load(entry), rename_map[name])
            else:
                transform_expr = _load(entry)
            source_node = _ensure_remote(current_expr.op(), resolved_con, current_expr)
            composed_expr = replace_unbound(transform_expr, source_node)
            return RemoteTable(
                name=gen_name(),
                schema=composed_expr.as_table().schema(),
                source=resolved_con,
                remote_expr=composed_expr,
            ).to_expr()

        current = reduce(
            _bind_one_with_rename,
            zip(transform_entries, transform_names),
            source_tagged,
        )
    else:
        current = source_tagged

    if code is not None:
        current = _eval_code(code, current)

    return current


def _normalize_requirements(content):
    return content.replace(b"\r\n", b"\n").strip() + b"\n"


def _assert_requirements_identical(entry_reqs):
    distinct = {_normalize_requirements(content) for _, content in entry_reqs}
    if len(distinct) <= 1:
        return
    names = ", ".join(repr(name) for name, _ in entry_reqs)
    raise click.ClickException(
        "requirements.txt differs across entries; all entries must share an "
        f"identical requirements.txt. Mismatched entries: {names}."
    )


def _stage_bundle_into_build(bundle, build_path):
    for w in bundle.wheel_paths:
        dst = build_path / w.name
        if not dst.exists():
            shutil.copy2(w, dst)
    shutil.copy2(bundle.requirements_path, build_path / DumpFiles.requirements)


@contextmanager
def _entry_run_bundle(
    catalog: "Catalog", entries: tuple[str, ...], *, ignore_mismatch: bool = False
) -> Iterator["JointBundle"]:
    from xorq.catalog.exceptions import WheelCollisionError  # noqa: PLC0415
    from xorq.catalog.zip_utils import harvest_entry_from_zip  # noqa: PLC0415
    from xorq.common.utils.otel_utils import tracer  # noqa: PLC0415
    from xorq.ibis_yaml.packager import JointBundle  # noqa: PLC0415

    if not entries:
        raise click.ClickException("at least one entry is required")

    if len(entries) > 1:
        click.echo(f"Composing wheels from {len(entries)} entries...", err=True)

    with tempfile.TemporaryDirectory() as harvest_str:
        harvest_dir = Path(harvest_str)

        with tracer.start_as_current_span("catalog.compose_bundle") as span:
            span.set_attribute("entries", entries)
            seen_wheels: dict[str, tuple[int, int]] = {}
            all_wheel_paths = []
            req_contents = []
            python_pins = []

            for entry in entries:
                ce = _get_catalog_entry(catalog, entry)
                if not ce.is_content_local:
                    ce.fetch()
                with zipfile.ZipFile(ce.catalog_path) as zf:
                    try:
                        wp, req_bytes, py_pin = harvest_entry_from_zip(
                            zf, harvest_dir, entry, seen_wheels
                        )
                    except WheelCollisionError as e:
                        raise click.ClickException(str(e)) from e
                    all_wheel_paths.extend(wp)
                    if req_bytes is None:
                        raise click.ClickException(
                            f"entry {entry!r} has no requirements.txt"
                        )
                    req_contents.append((entry, req_bytes))
                    python_pins.append((entry, py_pin))

            if not all_wheel_paths:
                raise click.ClickException("no wheels found in entries")
            if not ignore_mismatch:
                _assert_requirements_identical(req_contents)
            req_path = harvest_dir / DumpFiles.requirements
            req_path.write_bytes(_normalize_requirements(req_contents[0][1]))

            distinct_pins = {pin for _, pin in python_pins if pin is not None}
            unpinned = [e for e, pin in python_pins if pin is None]
            if len(distinct_pins) > 1:
                detail = ", ".join(f"{e!r}={pin}" for e, pin in python_pins)
                if not ignore_mismatch:
                    raise click.ClickException(
                        f"entries built on different Python minors: {detail}"
                    )
                # Fall back to the first entry that actually has a pin, not
                # just the first entry overall -- python_pins[0] could be
                # unpinned, which previously collapsed distinct_pins to
                # {None}: a truthy set that made the unpinned-entries warning
                # below claim "running under None" and left JointBundle with
                # no real pin, silently dropping both recorded Python minors
                # in favor of whatever Python happened to be ambient.
                fallback_entry, fallback_pin = next(
                    (e, pin) for e, pin in python_pins if pin is not None
                )
                click.echo(
                    f"WARNING: ignoring Python-minor mismatch ({detail}); "
                    f"using {fallback_entry!r}'s environment.",
                    err=True,
                )
                distinct_pins = {fallback_pin}
            if distinct_pins and unpinned:
                joint = next(iter(distinct_pins))
                click.echo(
                    f"WARNING: entries {unpinned} lack a Python minor pin; "
                    f"running under {joint} but cloudpickled UDFs in those "
                    f"archives may SIGSEGV if built on a different minor.",
                    err=True,
                )
            joint_python = next(iter(distinct_pins), None)
            span.set_attribute("wheel_count", len(all_wheel_paths))
            span.set_attribute("python_version", joint_python or "")
            yield JointBundle(
                wheel_paths=tuple(all_wheel_paths),
                requirements_path=req_path,
                python_version=joint_python,
            )


def _combine_and_catalog(
    catalog: "Catalog",
    entries: tuple[str, ...],
    make_expr: Callable[[], "Expr"],
    *,
    cache_dir: str | Path | None,
    sync: bool,
    alias: str | None,
    ignore_mismatch: bool,
    span: "Span",
) -> str:
    """Validate compatibility, build+stage the combined expr, and catalog it.

    Shared tail for `catalog join`/`catalog union`. Enters `_entry_run_bundle`
    (and therefore its wheel/Python-minor mismatch check) *before* calling
    `make_expr`/`build_expr`, so a mismatch fails before the expensive
    load/build work runs rather than after.
    """
    from xorq.ibis_yaml.compiler import build_expr  # noqa: PLC0415

    with _entry_run_bundle(catalog, entries, ignore_mismatch=ignore_mismatch) as bundle:
        expr = make_expr()
        build_kwargs = {} if cache_dir is None else {"cache_dir": Path(cache_dir)}
        build_path = build_expr(expr, **build_kwargs)
        _stage_bundle_into_build(bundle, build_path)

    entry_name = build_path.name
    aliases = (alias,) if alias else ()
    catalog.add(build_path, sync=sync, aliases=aliases, exist_ok=True)
    label = alias or entry_name
    click.echo(f"Cataloged as {label!r}", err=True)
    span.set_attribute("cataloged", label)
    return label


@contextmanager
def _uv_reinvoke_xorq_cli(catalog, entries, *inner_args, **uv_kwargs):
    from xorq.ibis_yaml.packager import uv_tool_run  # noqa: PLC0415

    uv_kwargs.setdefault("capture_output", False)
    with _entry_run_bundle(catalog, entries) as bundle:
        result = uv_tool_run(
            *inner_args,
            python_version=bundle.python_version,
            with_=bundle.wheel_paths,
            with_requirements=bundle.requirements_path,
            **uv_kwargs,
        )
        yield result, bundle


def _pinned_xorq_pool_absence(
    catalog: "Catalog", entries: tuple[str, ...]
) -> str | None:
    """Why the entries' pinned xorq cannot pool, or ``None`` when it can.

    One ``xorq catalog run --help`` call in that env, as the packager probes
    the inner ``xorq build``: the pool is there when the help lists
    ``--share-sessions``. A probe that fails says so rather than reading as
    no pool. The version string cannot decide this: unreleased builds carry
    the last release's."""
    with _uv_reinvoke_xorq_cli(
        catalog,
        entries,
        *("xorq", "catalog", "run", "--help"),
        capture_output=True,
        check=False,
    ) as (result, _):
        match result.returncode:
            case 0 if "--share-sessions" in result.stdout:
                return None
            case 0:
                return (
                    "the entry's pinned xorq has no session pool; rebuild the "
                    "entry on a xorq that has it, or pass --use-this-venv"
                )
            case rc:
                detail = (result.stderr or "").strip().splitlines()[-1:]
                return (
                    "could not tell whether the entry's pinned xorq has a "
                    f"session pool (its `xorq catalog run --help` exited {rc}"
                    + "".join(f": {line}" for line in detail)
                    + "); it runs from its archive without the pool"
                )


def _forward_ctx_params(ctx, *, exclude=frozenset()):
    """Serialize non-default Click params back to CLI args.

    New options added to the command are automatically forwarded;
    only params in exclude (Python names) are suppressed.

    Handles bool flags, File options, and plain scalar/multiple options.
    Does not handle click.Choice(case_sensitive=False) or count params.
    """

    def _param_to_args(param):
        if param.name in exclude or isinstance(param, click.Argument):
            return
        value = ctx.params.get(param.name)
        if value is None:
            return
        if param.is_flag:
            if value != param.default:
                opts = param.opts if value else param.secondary_opts
                if opts:
                    yield opts[0]
            return
        if isinstance(param.type, click.File):
            name = getattr(value, "name", None)
            if not name or name == param.default or name.startswith("<"):
                return
            yield param.opts[0]
            yield str(Path(name).resolve())
            return
        if value == param.default:
            return
        opt = next((o for o in param.opts if o.startswith("--")), param.opts[0])
        # A multiple option whose callback collapses it to one value (such as
        # --alias, which takes one) is forwarded as that one value.
        many = param.multiple and isinstance(value, (tuple, list))
        for v in value if many else (value,):
            yield opt
            yield from (map(str, v) if param.nargs > 1 else (str(v),))

    return tuple(
        itertools.chain.from_iterable(_param_to_args(p) for p in ctx.command.params)
    )


def _compose_via_reinvoke(ctx, catalog, entries):
    dry_run = ctx.params.get("dry_run", False)
    forwarded = _forward_ctx_params(
        ctx, exclude={"use_this_venv", "emit_build_path_to", "alias"}
    )
    build_path_out_fd, build_path_out = tempfile.mkstemp(
        prefix="xorq-compose-build-path-", suffix=".txt"
    )
    os.close(build_path_out_fd)
    try:
        inner_cmd = (
            "xorq",
            "catalog",
            "--path",
            str(catalog.repo_path),
            "compose",
            *entries,
            *forwarded,
            "--use-this-venv",
            "--emit-build-path-to",
            build_path_out,
        )
        try:
            with _uv_reinvoke_xorq_cli(
                catalog, entries, *inner_cmd, capture_output=True
            ) as (result, bundle):
                if dry_run:
                    click.echo(result.stdout, nl=False)
                    return None
                build_path_str = Path(build_path_out).read_text().strip()
                if not build_path_str:
                    raise click.ClickException(
                        f"inner compose did not write a build_path; "
                        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
                    )
                build_path = Path(build_path_str)
                if not build_path.exists():
                    raise click.ClickException(
                        f"inner compose returned nonexistent build_path "
                        f"{build_path!r}; stdout:\n{result.stdout}"
                    )
                _stage_bundle_into_build(bundle, build_path)
                return build_path
        except subprocess.CalledProcessError as e:
            raise click.ClickException(
                f"inner compose failed (exit {e.returncode});\n"
                f"stdout:\n{e.stdout}\nstderr:\n{e.stderr}"
            ) from e
    finally:
        Path(build_path_out).unlink(missing_ok=True)


@cli.command("compose")
@click.argument("entries", nargs=-1, shell_complete=_complete_entry_or_alias_names)
@sync_option
@code_option
@one_alias_option(help="Also register this alias for the cataloged entry.")
@cache_dir_option
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Show composition plan without building.",
)
@rename_params_option
@click.option(
    "--use-this-venv/--no-use-this-venv",
    default=False,
    help=(
        "Load and build the expression in the current Python environment "
        "instead of spawning `uv tool run` on the entries' joint bundle. "
        "Faster (no subprocess), but only correct when the calling venv "
        "already has every package each entry's wheel depends on. Default "
        "is the isolated `uv tool run` path."
    ),
)
@click.option(
    "--emit-build-path-to",
    type=click.Path(),
    default=None,
    hidden=True,
    help=(
        "Internal: after build_expr, write the build_path to the given file "
        "and exit without merging wheels or cataloging."
    ),
)
@click.pass_context
def compose(
    ctx,
    entries,
    sync,
    code,
    alias,
    cache_dir,
    dry_run,
    raw_rename_params,
    use_this_venv,
    emit_build_path_to,
):
    """Compose entries into a new expression and persist it to the catalog.

    Assembles one or more catalog entries (and optionally inline Ibis
    code) into a new expression, builds it, and always catalogs the
    result. To execute a composed expression for data output without
    persisting, use `xorq catalog run` instead.

    \b
    Arguments:
      ENTRIES  One or more entries (names or aliases); the first is the
               source and subsequent entries apply as transforms.

    \b
    Examples:
      # Compose source + transform and catalog the result
      xorq catalog compose source-table transform-step --alias prod-pipeline
      # Add inline transformation code
      xorq catalog compose source-table -c "source.filter(source.amount > 100)" --alias high-value
      # Preview without building
      xorq catalog compose source-table transform-step --dry-run
      # Rename a parameter on one entry of the composition
      xorq catalog compose src trn --rename-params trn,threshold,cutoff
    """
    from xorq.common.utils.otel_utils import tracer  # noqa: PLC0415

    with tracer.start_as_current_span("catalog.compose") as span:
        span.set_attributes({"entries": entries, "has_code": code is not None})
        with click_context_catalog(ctx):
            catalog = ctx.obj.make_catalog(init=False)
            if not entries:
                raise click.UsageError("At least one entry is required.")

            if not use_this_venv:
                span.set_attribute("path", "uv-reinvoke")
                build_path = _compose_via_reinvoke(ctx, catalog, entries)
                if build_path is None:
                    return
            else:
                span.set_attribute("path", "in-process")
                rename_map = (
                    _parse_rename_params(raw_rename_params)
                    if raw_rename_params
                    else None
                )
                expr = _compose_expr(catalog, entries, code, rename_map=rename_map)

                if dry_run:
                    click.echo("Dry run — composition plan:")
                    click.echo(f"  Entries: {' -> '.join(entries)}")
                    if code:
                        click.echo(f"  Code: {code}")
                    sch = expr.schema()
                    click.echo("  Schema:")
                    for col, dtype in sch.items():
                        click.echo(f"    {col:<24} {dtype}")
                    return

                from xorq.ibis_yaml.compiler import build_expr  # noqa: PLC0415

                build_kwargs = (
                    {} if cache_dir is None else {"cache_dir": Path(cache_dir)}
                )
                build_path = build_expr(expr, **build_kwargs)

                if emit_build_path_to:
                    Path(emit_build_path_to).write_text(str(build_path))
                    return

                with _entry_run_bundle(catalog, entries) as bundle:
                    _stage_bundle_into_build(bundle, build_path)
            entry_name = build_path.name
            aliases = (alias,) if alias else ()
            alias_existed = alias and catalog.catalog_yaml.contains_alias(alias)
            entry_existed = catalog.contains(entry_name)
            catalog.add(build_path, sync=sync, aliases=aliases, exist_ok=True)
            label = alias or entry_name
            if entry_existed:
                if alias and not alias_existed:
                    click.echo(
                        f"Entry {entry_name!r} already exists; alias {alias!r} added",
                        err=True,
                    )
                elif alias:
                    click.echo(
                        f"Entry {entry_name!r} already exists;"
                        f" alias {alias!r} already set",
                        err=True,
                    )
                else:
                    click.echo(f"Entry {entry_name!r} already exists", err=True)
            else:
                click.echo(f"Cataloged as {label!r}", err=True)
            span.set_attribute("cataloged", label)


@cli.command("join")
@click.argument("left_entry", shell_complete=_complete_entry_or_alias_names)
@click.argument("right_entry", shell_complete=_complete_entry_or_alias_names)
@join_predicate_options(noun="entry")
@sync_option
@one_alias_option(help="Also register this alias for the cataloged entry.")
@cache_dir_option
@ignore_venv_mismatch_option
@rebind_backends_option
@click.pass_context
def join(
    ctx: click.Context,
    left_entry: str,
    right_entry: str,
    on: str | None,
    left_on: str | None,
    right_on: str | None,
    how: str,
    lname: str,
    rname: str,
    sync: bool,
    alias: str | None,
    cache_dir: str | None,
    ignore_venv_mismatch: bool,
    rebind_backends: bool,
) -> None:
    """Join two catalog entries into a new cataloged entry.

    Resolves both entries to expressions, joins them, builds the result,
    and registers it in the catalog.

    \b
    Arguments:
      LEFT_ENTRY   Name or alias of the left catalog entry.
      RIGHT_ENTRY  Name or alias of the right catalog entry.

    \b
    Examples:
      # Inner-join two entries on a shared column and alias the result
      xorq catalog join orders customers --on customer_id --alias enriched-orders
    """
    from xorq.common.utils.otel_utils import tracer  # noqa: PLC0415
    from xorq.ibis_yaml.combine import combine_errors, join_exprs  # noqa: PLC0415

    def make_expr():
        # Shared so a same-profile connection between the two entries is one
        # object from the moment each loads, not two independently-constructed
        # ones that join_exprs's rebind then has to reconcile after the fact.
        # Gated on rebind_backends so --no-rebind-backends still gets fully
        # isolated connections, matching join_builds/union_builds.
        con_cache = {} if rebind_backends else None
        left_expr = _get_catalog_entry(catalog, left_entry).load_expr(
            cache_dir=cache_dir, con_cache=con_cache
        )
        right_expr = _get_catalog_entry(catalog, right_entry).load_expr(
            cache_dir=cache_dir, con_cache=con_cache
        )
        return join_exprs(
            left_expr,
            right_expr,
            on=on,
            left_on=left_on,
            right_on=right_on,
            how=how,
            lname=lname,
            rname=rname,
            rebind_backends=rebind_backends,
        )

    with tracer.start_as_current_span("catalog.join") as span:
        span.set_attributes({"left_entry": left_entry, "right_entry": right_entry})
        with click_context_catalog(ctx):
            catalog = ctx.obj.make_catalog(init=False)
            with combine_errors():
                _combine_and_catalog(
                    catalog,
                    (left_entry, right_entry),
                    make_expr,
                    cache_dir=cache_dir,
                    sync=sync,
                    alias=alias,
                    ignore_mismatch=ignore_venv_mismatch,
                    span=span,
                )


@cli.command("union")
@click.argument("entries", nargs=-1, shell_complete=_complete_entry_or_alias_names)
@click.option(
    "--distinct",
    is_flag=True,
    default=False,
    help="Deduplicate rows (default is union-all).",
)
@sync_option
@one_alias_option(help="Also register this alias for the cataloged entry.")
@cache_dir_option
@ignore_venv_mismatch_option
@rebind_backends_option
@click.pass_context
def union(
    ctx: click.Context,
    entries: tuple[str, ...],
    distinct: bool,
    sync: bool,
    alias: str | None,
    cache_dir: str | None,
    ignore_venv_mismatch: bool,
    rebind_backends: bool,
) -> None:
    """Union two-or-more catalog entries into a new cataloged entry.

    Resolves all entries to expressions, unions them (they must share an
    identical schema), builds the result, and registers it in the catalog.

    \b
    Arguments:
      ENTRIES  Two or more entries (names or aliases) to union.

    \b
    Examples:
      # Union-all (the default) two entries and alias the result
      xorq catalog union orders-jan orders-feb --alias orders-q1
    """
    if len(entries) < 2:
        raise click.UsageError("At least two entries are required.")

    from xorq.common.utils.otel_utils import tracer  # noqa: PLC0415
    from xorq.ibis_yaml.combine import combine_errors, union_exprs  # noqa: PLC0415

    def make_expr():
        con_cache = {} if rebind_backends else None
        exprs = [
            _get_catalog_entry(catalog, name).load_expr(
                cache_dir=cache_dir, con_cache=con_cache
            )
            for name in entries
        ]
        return union_exprs(*exprs, distinct=distinct, rebind_backends=rebind_backends)

    with tracer.start_as_current_span("catalog.union") as span:
        span.set_attribute("entries", entries)
        with click_context_catalog(ctx):
            catalog = ctx.obj.make_catalog(init=False)
            with combine_errors():
                _combine_and_catalog(
                    catalog,
                    entries,
                    make_expr,
                    cache_dir=cache_dir,
                    sync=sync,
                    alias=alias,
                    ignore_mismatch=ignore_venv_mismatch,
                    span=span,
                )


def _resolve_single_entry(
    catalog, entry, code, instream, rename_map, span, cache_dir=None, con_cache=None
):
    """Resolve a single catalog entry to an expression."""
    catalog_entry = _get_catalog_entry(catalog, entry)

    span.set_attribute("kind", str(catalog_entry.kind))
    expr = _eval_entry(
        catalog_entry, code, instream, cache_dir=cache_dir, con_cache=con_cache
    )

    if rename_map and entry in rename_map:
        from xorq.common.utils.graph_utils import rename_params  # noqa: PLC0415

        expr = rename_params(expr, rename_map[entry])

    if catalog_entry.kind is ExprKind.UnboundExpr:
        span.set_attribute("piped_stdin", True)

    return expr


def _load_bare_entry(
    catalog: Catalog,
    entry: str,
    rename_map: dict | None,
    span: Span,
    cache_dir: Path | None = None,
    con_cache: dict | SessionPool | None = None,
) -> Expr | None:
    """The entry as ``CatalogEntry.load_expr`` returns it, or None for an
    unbound entry.

    Unlike :func:`_resolve_single_entry` this adds no ``RemoteTable`` and
    source tag around the load, so it keys as the entry's recorded
    ``cache_keys`` does. Nor does it warn, as that path does under
    --share-sessions, that an in-memory duckdb entry's session is not shared.
    """
    catalog_entry = _get_catalog_entry(catalog, entry)
    if catalog_entry.kind is ExprKind.UnboundExpr:
        return None
    span.set_attribute("kind", str(catalog_entry.kind))
    expr = catalog_entry.load_expr(cache_dir=cache_dir, con_cache=con_cache)
    if rename_map and entry in rename_map:
        from xorq.common.utils.graph_utils import rename_params  # noqa: PLC0415

        expr = rename_params(expr, rename_map[entry])
    return expr


_EXPR_MODIFYING_PARAMS = frozenset({"code", "limit", "raw_params", "raw_rename_params"})


def _has_expr_modifications(ctx):
    """True when the user passed flags that modify the expression."""
    p = ctx.params
    if not p.get("fuse", True):
        return True
    if p.get("limit") is not None:
        return True
    return bool(p.get("code") or p.get("raw_params") or p.get("raw_rename_params"))


def _log_run_metrics(rl, span, prefix, elapsed, output_format, output_path):
    from xorq.common.utils.logging_utils import RunLogger  # noqa: PLC0415

    rl.log_span_event(
        span,
        f"{prefix}.done",
        {"elapsed_s": round(elapsed, 3), "output_format": str(output_format)},
    )
    file_metrics = RunLogger._compute_file_metrics(output_format, output_path)
    if file_metrics:
        rl.log_span_event(span, f"{prefix}.output_written", file_metrics)


def _share_sessions_env(ctx) -> tuple[tuple[str, str], ...]:
    """The ``--share-sessions`` choice for a re-invoked process, as an
    environment override: ``XORQ_SESSION_POOL=1`` or ``=0`` when the flag or
    the variable chose, nothing when neither did.

    Never a flag: the entry's pinned xorq may predate the option and would
    exit on it, while it ignores the variable (and runs without the pool).
    """
    match (
        ctx.get_parameter_source("share_sessions"),
        ctx.params.get("share_sessions"),
    ):
        case (
            click.core.ParameterSource.COMMANDLINE
            | click.core.ParameterSource.ENVIRONMENT,
            bool(chosen),
        ):
            return (("XORQ_SESSION_POOL", "1" if chosen else "0"),)
        case _:
            return ()


def _record_catalog(rl, catalog, entries):
    """Record which catalog the run read and the build hash each entry named
    resolved to, in the order given. Bookkeeping only, so it never fails the
    run: an entry that does not resolve, for whatever reason, is left to the
    run itself to report, and the hashes are then not recorded.
    """
    rl.record(catalog_path=str(catalog.repo_path))
    try:
        hashes = tuple(
            catalog.get_catalog_entry(entry, maybe_alias=True).name for entry in entries
        )
    except Exception:
        return
    rl.record(entry_hashes=list(hashes))


def _reinvoke_and_log(ctx, catalog, entries, span, rl):
    """Reinvoke the current Click command in the entries' pinned env and log metrics."""
    from xorq.common.utils.profile_utils import timed  # noqa: PLC0415

    # The outer span sets no ``kind`` on this path; the re-invoked process's
    # span carries it for a single entry.
    span.set_attribute("path", "uv-reinvoke")
    forwarded = _forward_ctx_params(ctx, exclude={"use_this_venv", "share_sessions"})
    inner_cmd = (
        "xorq",
        "catalog",
        "--path",
        str(catalog.repo_path),
        ctx.info_name,
        *entries,
        *forwarded,
        "--use-this-venv",
    )
    # the child records this run as its parent; what it finds (the cache
    # fields included) stays in its own record
    with (
        timed() as get_elapsed,
        _uv_reinvoke_xorq_cli(
            catalog,
            entries,
            *inner_cmd,
            env_overrides=(*_share_sessions_env(ctx), *rl.child_env()),
        ),
    ):
        pass

    span_prefix = f"catalog_{ctx.info_name.replace('-', '_')}"
    _log_run_metrics(
        rl,
        span,
        span_prefix,
        get_elapsed(),
        ctx.params.get("output_format"),
        ctx.params.get("output_path"),
    )


def _resolve_and_execute(
    ctx: click.Context,
    catalog: Catalog,
    span: Span,
    rl: RunLogger | _NullRunLogger,
    span_prefix: str,
    *,
    expr_transform: Callable[[Expr], Expr] | None = None,
    cache_dir: Path | None = None,
    keyed_cache: Callable[[Expr, bool], Expr] | None = None,
) -> None:
    """Load the entries, apply the run's options, and write the result.

    *keyed_cache*, when given, takes the expression with params applied and
    the run's fuse choice, and returns what to write; it replaces the fuse
    and *expr_transform* steps. A single bound entry without ``-c`` then
    reaches it as the entry loads, not wrapped for composition.
    """
    from xorq.cli import _apply_cli_params, arbitrate_output_format  # noqa: PLC0415
    from xorq.common.utils.profile_utils import timed  # noqa: PLC0415
    from xorq.ibis_yaml.compiler import SessionPool  # noqa: PLC0415

    p = ctx.params
    entries = p["entries"]
    code = p.get("code")
    instream = p.get("instream")
    fuse = p.get("fuse", True)
    raw_rename_params = p.get("raw_rename_params", ())
    raw_params = p.get("raw_params", ())
    limit = p.get("limit")
    output_path = p.get("output_path")
    output_format = p.get("output_format")
    share_sessions = p.get("share_sessions", False)

    rename_map = _parse_rename_params(raw_rename_params) if raw_rename_params else None

    span.set_attribute("path", "in-process")
    span.set_attribute("share_sessions", share_sessions)
    # The run owns the pool: its connections live from the first load to the
    # end of execution and close once, here. Off, every load connects anew.
    with SessionPool() if share_sessions else nullcontext() as pool:
        with timed() as get_elapsed:
            if len(entries) > 1:
                expr = _compose_expr(
                    catalog,
                    entries,
                    code,
                    rename_map=rename_map,
                    cache_dir=cache_dir,
                    con_cache=pool,
                )
            else:
                (entry,) = entries
                expr = (
                    _load_bare_entry(
                        catalog,
                        entry,
                        rename_map,
                        span,
                        cache_dir=cache_dir,
                        con_cache=pool,
                    )
                    if keyed_cache is not None and code is None
                    else None
                )
                if expr is None:
                    expr = _resolve_single_entry(
                        catalog,
                        entry,
                        code,
                        instream,
                        rename_map,
                        span,
                        cache_dir=cache_dir,
                        con_cache=pool,
                    )
            rl.log_span_event(
                span,
                f"{span_prefix}.expr_loaded",
                {"elapsed_s": round(get_elapsed(), 3)},
            )

        expr = _apply_cli_params(expr, raw_params)

        if keyed_cache is None:
            # transform before fusing: a cache the transform places keys on
            # the unfused expression, as it does under --no-fuse
            if expr_transform is not None:
                expr = expr_transform(expr)
            if fuse:
                expr = expr.ls.fused
        # timed from here: a keyed snapshot computes and writes on a miss
        # before the output is written
        with timed() as get_elapsed:
            if keyed_cache is not None:
                expr = keyed_cache(expr, fuse)
            if limit is not None:
                expr = expr.limit(limit)
            arbitrate_output_format(expr, output_path, output_format)

    _log_run_metrics(rl, span, span_prefix, get_elapsed(), output_format, output_path)


@cli.command("run")
@click.argument("entries", nargs=-1, shell_complete=_complete_entry_or_alias_names)
@code_option
@output_options
@limit_option
@click.option(
    "-i",
    "--instream",
    type=click.File("rb"),
    default="-",
    show_default="stdin",
    help="Stream to read Arrow IPC record batches from.",
)
@fuse_option
@share_sessions_option
@rename_params_option
@params_option
@cache_dir_option
@click.option(
    "--use-this-venv/--no-use-this-venv",
    default=False,
    help=(
        "Execute in the current Python environment instead of spawning "
        "`uv tool run` on the entry's pinned env. Faster (no subprocess + "
        "uv venv lookup) but only correct when the calling venv already has "
        "every package the expression needs (Xorq itself plus any UDFs "
        "from the entries' wheels). Default is the isolated `uv tool run` "
        "path."
    ),
)
@click.pass_context
def run(
    ctx,
    entries,
    code,
    output_path,
    output_format,
    limit,
    instream,
    fuse,
    share_sessions,
    raw_rename_params,
    raw_params,
    cache_dir,
    use_this_venv,
):
    """Compose and execute catalog entries, writing data to disk or stdout.

    A single entry runs directly; multiple entries compose as
    source + transforms. Unbound entries can have their input streamed in
    over Arrow IPC. To persist a composed expression back to the catalog
    instead of executing it, use `xorq catalog compose`.

    \b
    Arguments:
      ENTRIES  One or more entry names or aliases; multiple entries
               compose as source + transforms.

    \b
    Examples:
      # Run a single entry directly
      xorq catalog run src -o - -f csv
      # Compose source + transform and execute
      xorq catalog run src trn -o - -f csv
      # Add inline transformation code
      xorq catalog run src trn -c "source.filter(source.amount > 100)" -o - -f csv
      # Pipe Arrow data into an unbound entry
      xorq catalog run src -o - -f arrow | xorq catalog run trn -o - -f csv
      # Override an expression parameter
      xorq catalog run pipeline -p threshold=0.5 -o results.parquet
    """
    from xorq.cli import _get_cache_dir  # noqa: PLC0415
    from xorq.common.utils.logging_utils import RunLogger  # noqa: PLC0415
    from xorq.common.utils.otel_utils import tracer  # noqa: PLC0415
    from xorq.common.utils.profile_utils import timed  # noqa: PLC0415

    cache_dir = _get_cache_dir(cache_dir)

    with tracer.start_as_current_span("catalog.run") as span:
        span.set_attributes({"entries": entries, "has_code": code is not None})
        with click_context_catalog(ctx):
            if not entries:
                raise click.UsageError("At least one entry is required.")

            expr_hash = "+".join(entries)
            run_params = (
                ("expr_hash", expr_hash),
                ("entries", ",".join(entries)),
                ("has_code", str(code is not None)),
                ("output_format", str(output_format)),
                ("output_path", str(output_path)),
                ("fuse", str(fuse)),
                ("limit", limit),
                ("params", ",".join(raw_params)),
            )

            with RunLogger.from_expr_hash(
                expr_hash, params_tuple=run_params, span=span
            ) as rl:
                rl.log_span_event(span, "catalog_run.start", dict(run_params))

                catalog = ctx.obj.make_catalog(init=False)
                _record_catalog(rl, catalog, entries)

                # Fast path: single unmodified entry run from archive. Not
                # when the pool is chosen and the pinned xorq has it:
                # ``xorq run <build dir>`` has no pool, so that run re-invokes
                # in the pinned env below. Otherwise the archive path runs the
                # built expression unfused, and warns why it did not pool. An
                # unbound entry always re-invokes, so it is not probed.
                if (
                    not use_this_venv
                    and len(entries) == 1
                    and not _has_expr_modifications(ctx)
                ):
                    from xorq.catalog.zip_utils import (  # noqa: PLC0415
                        extract_build_zip_context,
                    )
                    from xorq.ibis_yaml.packager import (  # noqa: PLC0415
                        PackagedRunner,
                    )

                    catalog_entry = _get_catalog_entry(catalog, entries[0])
                    is_bound = catalog_entry.kind is not ExprKind.UnboundExpr
                    pool_absence = (
                        _pinned_xorq_pool_absence(catalog, entries)
                        if is_bound and share_sessions
                        else None
                    )
                    if is_bound and not (share_sessions and pool_absence is None):
                        if not catalog_entry.is_content_local:
                            catalog_entry.fetch()
                        span.set_attribute("kind", str(catalog_entry.kind))
                        span.set_attribute("path", "archive")
                        if share_sessions:
                            click.echo(
                                "warning: --share-sessions / XORQ_SESSION_POOL "
                                f"has no effect: {pool_absence}",
                                err=True,
                            )
                        with (
                            timed() as get_elapsed,
                            extract_build_zip_context(
                                catalog_entry.catalog_path
                            ) as build_path,
                        ):
                            PackagedRunner(
                                build_path,
                                cache_dir=cache_dir,
                                output_path=output_path,
                                output_format=output_format,
                            ).run()
                        _log_run_metrics(
                            rl,
                            span,
                            "catalog_run",
                            get_elapsed(),
                            output_format,
                            output_path,
                        )
                        return

                if not use_this_venv:
                    _reinvoke_and_log(ctx, catalog, entries, span, rl)
                    return

                _resolve_and_execute(
                    ctx, catalog, span, rl, "catalog_run", cache_dir=cache_dir
                )


def _snapshot_key_and_cache(
    expr: Expr, cache_dir: Path, ttl: datetime.timedelta | None
) -> tuple[Expr, Cache]:
    """The expression a snapshot ``run-cached`` keys, and the cache it keys with.

    An entry that ends in its own parquet snapshot cache keeps it: the load
    relocated it to *cache_dir*, and keying under it writes the one parquet
    its recorded key names instead of stacking a second cache on top. Found
    by type, since the loaded cache does not equal a new one (its storage
    holds the entry's own backend). A ``--ttl`` gives that cache the run's
    time-to-live; the key does not change. Any other expression gets a new
    snapshot cache, or a TTL one, at *cache_dir*.
    """
    from xorq.caching import (  # noqa: PLC0415
        ParquetSnapshotCache,
        ParquetTTLSnapshotCache,
    )
    from xorq.caching.storage import ParquetTTLStorage  # noqa: PLC0415

    match (expr.ls.cache, ttl):
        case (ParquetSnapshotCache() | ParquetTTLSnapshotCache() as own, None):
            return expr.ls.uncached_one, own
        case (ParquetSnapshotCache() | ParquetTTLSnapshotCache() as own, ttl):
            storage = own.storage
            cache = ParquetTTLSnapshotCache(
                strategy=own.strategy,
                storage=ParquetTTLStorage(
                    source=storage.source,
                    relative_path=storage.relative_path,
                    base_path=storage.base_path,
                    ttl=ttl,
                ),
            )
            return expr.ls.uncached_one, cache
        case (_, None):
            return expr, ParquetSnapshotCache.from_kwargs(base_path=cache_dir)
        case (_, ttl):
            return expr, ParquetTTLSnapshotCache.from_kwargs(
                base_path=cache_dir, ttl=ttl
            )


def _run_keyed_snapshot(
    expr: Expr,
    fuse: bool,
    *,
    cache_dir: Path,
    ttl: datetime.timedelta | None,
) -> Expr:
    """Key *expr* as given, write its fused form, and return a read of it.

    The key is the unfused expression's, so for a single entry it is the
    ``cache_keys`` the entry recorded, whatever the run's fuse choice or
    connection sharing. The rows written are the fused (or, with
    ``--no-fuse``, the unfused) expression's, which are the same rows.
    Prints the key and the parquet path to stderr. The write happens here,
    before the run writes its output, so a run that then fails (an output
    path it cannot open) leaves the parquet and those lines, while the run's
    meta.json, which records a cache node only for a run that succeeds, names
    none; the event is in its run.jsonl.
    """
    from xorq.common.utils.provenance_utils import (  # noqa: PLC0415
        build_provenance_metadata,
    )

    keyed, cache = _snapshot_key_and_cache(expr, cache_dir, ttl)
    key = cache.calc_key(keyed)
    value = keyed.ls.fused if fuse else keyed
    node = cache.set_default_for_key(
        key,
        value.op(),
        parquet_metadata=build_provenance_metadata(
            keyed, cache.strategy, cache.storage
        ),
    )
    click.echo(f"Cache key: {key}", err=True)
    click.echo(f"Cache path: {cache.storage.get_path(key)}", err=True)
    return node.to_expr()


@cli.command("run-cached")
@click.argument("entries", nargs=-1, shell_complete=_complete_entry_or_alias_names)
@code_option
@output_options
@limit_option
@click.option(
    "-i",
    "--instream",
    type=click.File("rb"),
    default="-",
    show_default="stdin",
    help="Stream to read Arrow IPC record batches from.",
)
@fuse_option
@share_sessions_option
@rename_params_option
@params_option
@cache_dir_option
@cache_strategy_options
@click.option(
    "--use-this-venv/--no-use-this-venv",
    default=False,
    help=(
        "Execute in the current Python environment instead of spawning "
        "`uv tool run` on the entry's pinned env. Faster (no subprocess + "
        "uv venv lookup) but only correct when the calling venv already has "
        "every package the expression needs (Xorq itself plus any UDFs "
        "from the entries' wheels). Default is the isolated `uv tool run` "
        "path."
    ),
)
@click.pass_context
def run_cached(
    ctx,
    entries,
    code,
    output_path,
    output_format,
    limit,
    instream,
    fuse,
    share_sessions,
    raw_rename_params,
    raw_params,
    cache_dir,
    cache_type,
    ttl,
    use_this_venv,
):
    """Compose and execute catalog entries with a parquet cache wrapper.

    Same semantics as `xorq catalog run`, but wraps the resulting
    expression with a cache so subsequent invocations short-circuit when
    inputs haven't changed (ParquetCache by default; snapshot and TTL
    variants via `--cache-type` and `--ttl`—see `xorq run-cached` for the
    strategies).

    A snapshot run keys the expression before fusing it, so a single entry
    run without -p, -c or --rename-params writes the parquet named by the
    cache key the entry recorded (`xorq catalog show`), fused or not. An
    entry that ends in its own snapshot cache is keyed under that cache, so
    the run writes one parquet; --ttl sets that cache's time-to-live. A
    snapshot run prints `Cache key: <key>` and `Cache path: <parquet>` to
    stderr.

    \b
    Arguments:
      ENTRIES  One or more entry names or aliases.

    \b
    Examples:
      # Default modification-time cache
      xorq catalog run-cached src trn --cache-dir ./cache -o results.parquet
      # Snapshot cache with a 1-hour TTL
      xorq catalog run-cached pipeline --cache-type snapshot --ttl 3600 -o results.parquet
    """
    from xorq.caching import (  # noqa: PLC0415
        ParquetCache,
        ParquetSnapshotCache,
        ParquetTTLSnapshotCache,
    )
    from xorq.cli import _get_cache_dir  # noqa: PLC0415
    from xorq.common.utils.logging_utils import RunLogger  # noqa: PLC0415
    from xorq.common.utils.otel_utils import tracer  # noqa: PLC0415

    with tracer.start_as_current_span("catalog.run_cached") as span:
        span.set_attributes({"entries": entries, "has_code": code is not None})
        with click_context_catalog(ctx):
            if not entries:
                raise click.UsageError("At least one entry is required.")

            resolved_cache_dir = _get_cache_dir(cache_dir)

            expr_hash = "+".join(entries)
            run_params = (
                ("expr_hash", expr_hash),
                ("entries", ",".join(entries)),
                ("has_code", str(code is not None)),
                ("output_format", str(output_format)),
                ("output_path", str(output_path)),
                ("fuse", str(fuse)),
                ("limit", limit),
                ("params", ",".join(raw_params)),
                ("cache_type", cache_type),
                ("ttl", ttl),
            )

            with RunLogger.from_expr_hash(
                expr_hash, params_tuple=run_params, span=span
            ) as rl:
                rl.log_span_event(span, "catalog_run_cached.start", dict(run_params))

                catalog = ctx.obj.make_catalog(init=False)
                _record_catalog(rl, catalog, entries)

                if not use_this_venv:
                    _reinvoke_and_log(ctx, catalog, entries, span, rl)
                    return

                def _wrap_cache(expr):
                    match (cache_type, ttl):
                        case ("modification-time", None):
                            cache = ParquetCache.from_kwargs(
                                base_path=resolved_cache_dir
                            )
                        case (_, int(seconds)):
                            ttl_delta = datetime.timedelta(seconds=seconds)
                            cache = ParquetTTLSnapshotCache.from_kwargs(
                                base_path=resolved_cache_dir, ttl=ttl_delta
                            )
                        case ("snapshot", None):
                            cache = ParquetSnapshotCache.from_kwargs(
                                base_path=resolved_cache_dir
                            )
                        case _:
                            raise click.BadParameter(
                                f"Unknown cache type: {cache_type!r}. "
                                "Must be 'modification-time' or 'snapshot'."
                            )
                    return expr.cache(cache=cache)

                match (cache_type, ttl):
                    case ("snapshot", _) | (_, int()):
                        keyed_cache = partial(
                            _run_keyed_snapshot,
                            cache_dir=resolved_cache_dir,
                            ttl=None
                            if ttl is None
                            else datetime.timedelta(seconds=ttl),
                        )
                    case _:
                        keyed_cache = None
                with rl.record_cache_events():
                    _resolve_and_execute(
                        ctx,
                        catalog,
                        span,
                        rl,
                        "catalog_run_cached",
                        expr_transform=_wrap_cache,
                        cache_dir=resolved_cache_dir,
                        keyed_cache=keyed_cache,
                    )


@cli.command("serve-unbound")
@click.argument("entry", shell_complete=_complete_entry_or_alias_names)
@unbind_options
@serve_options
@code_option
@fuse_option
@rename_params_option
@params_option
@cache_dir_option
@click.pass_context
def serve_unbound(
    ctx,
    entry,
    to_unbind_hash,
    to_unbind_tag,
    typ,
    host,
    port,
    prometheus_port,
    code,
    fuse,
    raw_rename_params,
    raw_params,
    cache_dir,
):
    """Resolve a catalog entry, unbind a node, and serve it via Flight.

    The catalog-aware counterpart to the top-level `xorq serve-unbound`:
    instead of pointing at a build directory, you reference an entry by
    name or alias and Xorq resolves it from the active catalog. Clients
    stream record batches to the endpoint to drive the computation.

    \b
    Arguments:
      ENTRY  Catalog entry name or alias to serve.

    \b
    Examples:
      # Serve an aliased entry, unbinding by tag
      xorq catalog serve-unbound flights-model --to-unbind-tag source_input --host 0.0.0.0 --port 8001
      # Bind a runtime parameter
      xorq catalog serve-unbound scorer --params threshold=0.5
    """
    import xorq.expr.relations  # noqa: PLC0415
    import xorq.flight  # noqa: PLC0415
    from xorq.caching.strategy import SnapshotStrategy  # noqa: PLC0415
    from xorq.cli import _apply_cli_params, _get_cache_dir  # noqa: PLC0415
    from xorq.common.utils.logging_utils import get_print_logger  # noqa: PLC0415
    from xorq.common.utils.node_utils import expr_to_unbound  # noqa: PLC0415
    from xorq.common.utils.otel_utils import tracer  # noqa: PLC0415

    logger = get_print_logger()
    cache_dir = _get_cache_dir(cache_dir)

    with tracer.start_as_current_span("catalog.serve_unbound") as span:
        span.set_attributes({"entry": entry, "has_code": code is not None})
        with click_context_catalog(ctx):
            catalog = ctx.obj.make_catalog(init=False)
            catalog_entry = _get_catalog_entry(catalog, entry)

            if not catalog_entry.is_content_local:
                catalog_entry.fetch()

            loaded = catalog_entry.load_build(cache_dir=cache_dir)
            expr = loaded.expr

            if code is not None:
                from xorq.catalog.bind import _eval_code  # noqa: PLC0415

                expr = _eval_code(code, expr)

            rename_map = (
                _parse_rename_params(raw_rename_params) if raw_rename_params else None
            )
            if rename_map and entry in rename_map:
                from xorq.common.utils.graph_utils import rename_params  # noqa: PLC0415

                expr = rename_params(expr, rename_map[entry])

            expr = _apply_cli_params(expr, raw_params)

            if fuse:
                expr = expr.ls.fused

            try:
                from xorq.flight.metrics import setup_console_metrics  # noqa: PLC0415

                setup_console_metrics(prometheus_port=prometheus_port)
            except ImportError:
                logger.warning(
                    "Metrics support requires 'opentelemetry-sdk' and console exporter"
                )

            unbound_expr = expr_to_unbound(
                expr,
                hash=to_unbind_hash,
                tag=to_unbind_tag,
                typs=typ,
                strategy=SnapshotStrategy(),
                as_stored=loaded.stored_nodes,
            )
            flight_url = xorq.flight.FlightUrl(host=host, port=port)
            make_server = partial(xorq.flight.FlightServer, flight_url=flight_url)
            server, _ = xorq.expr.relations.flight_serve_unbound(
                unbound_expr, make_server=make_server
            )
            span.add_event(
                "server_started", {"flight_url": str(flight_url.to_location())}
            )

    # Span covers startup only; server.wait() runs outside to avoid a never-exported span.
    logger.info(f"Serving entry {entry!r} on {flight_url.to_location()}")
    server.wait()


if __name__ == "__main__":
    cli()
