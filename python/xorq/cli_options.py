from __future__ import annotations

import os
from collections.abc import Callable
from typing import TypeVar

import click

from xorq.cli_constants import DEFAULT_CACHE_TYPE, DEFAULT_OUTPUT_FORMAT, OutputFormats


_F = TypeVar("_F", bound=Callable)


def apply_in_help_order(fn: _F, *decorators: Callable[[_F], _F]) -> _F:
    """Apply option decorators so a command's --help order matches this order.

    click applies stacked decorators bottom-up, so we apply the given ones in
    reverse to make the resulting --help order match the order listed here.
    """
    for dec in reversed(decorators):
        fn = dec(fn)
    return fn


_DEFAULT_OUTPUT_PATH_SHOW_DEFAULT = f"`{os.devnull}` (discard)"


def output_options(
    fn: _F | None = None,
    *,
    output_path_help: str | None = None,
    output_path_show_default: str | None = None,
) -> _F | Callable[[_F], _F]:
    if output_path_help is None:
        output_path_help = "Path to write output. Use '-' for stdout."
    if output_path_show_default is None:
        output_path_show_default = _DEFAULT_OUTPUT_PATH_SHOW_DEFAULT

    def decorator(fn):
        fn = click.option(
            "-f",
            "--format",
            "output_format",
            type=click.Choice(tuple(f.value for f in OutputFormats)),
            default=DEFAULT_OUTPUT_FORMAT,
            show_default=True,
            help="Output format.",
        )(fn)
        fn = click.option(
            "-o",
            "--output-path",
            default=None,
            show_default=output_path_show_default,
            help=output_path_help,
        )(fn)
        return fn

    if fn is not None:
        return decorator(fn)
    return decorator


limit_option = click.option(
    "--limit",
    type=int,
    default=None,
    show_default="unlimited",
    help="Maximum number of rows to output.",
)


params_option = click.option(
    "-p",
    "--params",
    "raw_params",
    multiple=True,
    help=(
        "Override an expression parameter as key=value"
        " (repeatable, for example --params threshold=0.5)."
    ),
)


# For the commands that save an entry (catalog compose, join, union): the value
# is stored as the default, where `params_option` binds it for one run.
params_default_option = click.option(
    "-p",
    "--params",
    "raw_params",
    multiple=True,
    help=(
        "Save key=value as a parameter's default in the new entry, for every "
        "parameter of that name (repeatable); a later run -p still overrides it."
    ),
)


cache_dir_option = click.option(
    "--cache-dir",
    default=None,
    show_default="`$XORQ_CACHE_DIR` or `~/.cache/xorq`",
    help="Directory for parquet cache files.",
)


# Shared by `xorq build`, `xorq pin/unpin`, and `xorq catalog pin/unpin` so the
# flag, default, and structure stay identical across all of them. Only the noun
# (build vs catalog entry) and whether frozen caches are in play (pin only) vary.
def relocate_reads_option(
    noun: str = "build", *, include_caches: bool = False
) -> Callable[[_F], _F]:
    caches = " (including frozen caches)" if include_caches else ""
    return click.option(
        "--relocate-reads/--no-relocate-reads",
        default=True,
        show_default=True,
        help=(
            f"Bundle local-file Read nodes{caches} into the {noun} so it's "
            "self-contained and runnable from anywhere. Remote reads "
            "(s3://, gs://, http:// and other remote schemes) are already "
            "location-independent and left in "
            f"place. Pass --no-relocate-reads for a lean, machine-local {noun}; "
            "this only affects reads not already bundled. Relocation discards "
            "a read's original path, so it can't be undone by a later "
            "--no-relocate-reads on an already-relocated input."
        ),
    )


ensure_materialized_option = click.option(
    "-e",
    "--ensure-materialized",
    is_flag=True,
    help="Materialize any unpopulated caches (by executing) before pinning.",
)


emit_build_path_option = click.option(
    "--emit-build-path-to",
    type=click.Path(),
    default=None,
    help=(
        "Write the resulting build directory path to this file. Use when "
        "stdout may be polluted (for example by OTel console fallback) and a "
        "subprocess consumer needs the path unambiguously."
    ),
)


# Shared by `xorq join` and `xorq catalog join` so the predicate flags stay
# identical across both tiers. Only the noun (build vs catalog entry) varies.
def join_predicate_options(noun: str = "table") -> Callable[[_F], _F]:
    noun_plural = f"{noun[:-1]}ies" if noun.endswith("y") else f"{noun}s"

    def decorator(fn: _F) -> _F:
        return apply_in_help_order(
            fn,
            click.option(
                "--on",
                default=None,
                help=f"Comma-separated columns present in both {noun_plural} to join on.",
            ),
            click.option(
                "--left-on",
                default=None,
                help=f"Comma-separated left-{noun} columns (paired with --right-on).",
            ),
            click.option(
                "--right-on",
                default=None,
                help=f"Comma-separated right-{noun} columns (paired with --left-on).",
            ),
            click.option(
                "--how",
                type=click.Choice(
                    ("inner", "left", "right", "outer", "semi", "anti", "cross")
                ),
                default="inner",
                show_default=True,
                help="Join method.",
            ),
            click.option(
                "--lname",
                default="",
                show_default=True,
                help="Rename format string for overlapping left columns.",
            ),
            click.option(
                "--rname",
                default="{name}_right",
                show_default=True,
                help="Rename format string for overlapping right columns.",
            ),
        )

    return decorator


ignore_library_version_mismatch_option = click.option(
    "--ignore-library-version-mismatch",
    is_flag=True,
    default=False,
    help="Proceed even if the builds recorded different Xorq library versions.",
)


ignore_venv_mismatch_option = click.option(
    "--ignore-venv-mismatch",
    is_flag=True,
    default=False,
    help="Proceed even if the entries' wheel requirements or Python minor differ.",
)


# Shared by `xorq join`/`union` and `xorq catalog join`/`union`.
rebind_backends_option = click.option(
    "--rebind-backends/--no-rebind-backends",
    default=True,
    show_default=True,
    help=(
        "In multi-root mode, rebind same-profile backend sources to one "
        "backend before execution. Never transfers table data."
    ),
)


def cache_strategy_options(fn):
    fn = click.option(
        "--ttl",
        type=int,
        default=None,
        help="TTL in seconds for snapshot cache (uses ParquetTTLSnapshotCache when set).",
    )(fn)
    fn = click.option(
        "--cache-type",
        type=click.Choice(["modification-time", "snapshot"]),
        default=DEFAULT_CACHE_TYPE,
        show_default=True,
        help=(
            "Cache strategy: 'modification-time' (ParquetCache)"
            " or 'snapshot' (ParquetSnapshotCache)."
        ),
    )(fn)
    return fn


def unbind_options(fn):
    fn = click.option(
        "--typ",
        default=None,
        help="Type of the node to unbind.",
    )(fn)
    fn = click.option(
        "--to-unbind-tag",
        default=None,
        show_default="inferred",
        help="Tag of the node to unbind (alternative to --to-unbind-hash).",
    )(fn)
    fn = click.option(
        "--to-unbind-hash",
        default=None,
        show_default="inferred",
        help="Hash of the node to unbind.",
    )(fn)
    return fn


def serve_options(fn):
    fn = click.option(
        "--prometheus-port",
        type=int,
        default=None,
        show_default="off",
        help="Port to expose Prometheus metrics.",
    )(fn)
    fn = click.option(
        "--port",
        type=int,
        default=None,
        show_default="random",
        help="Port to bind the Flight server.",
    )(fn)
    fn = click.option(
        "--host",
        default="localhost",
        show_default=True,
        help="Host to bind the Flight server.",
    )(fn)
    return fn


fuse_option = click.option(
    "--fuse/--no-fuse",
    default=True,
    show_default=True,
    help="Enable catalog source fusion.",
)


# Shared by ``catalog run`` and ``catalog run-cached``. The help describes
# ``catalog run``'s routing; ``catalog run-cached`` re-invokes every run
# without --use-this-venv.
share_sessions_option = click.option(
    "--share-sessions/--no-share-sessions",
    default=False,
    show_default=True,
    envvar="XORQ_SESSION_POOL",
    show_envvar=True,
    help=(
        "Connect once per connection content for the whole run: the "
        "entries' profiles that differ only in idx share one connection "
        "(one login on snowflake). Postgres/redshift, in-memory and "
        "session-held backends connect per profile as before. Without "
        "--use-this-venv a pooled run re-invokes in the entries' pinned env "
        "and passes the choice as XORQ_SESSION_POOL, which an entry pinned "
        "to a xorq without the pool ignores (it then connects per profile). "
        "A single unmodified bound entry re-invokes only when its pinned xorq "
        "has the pool (then, as with --limit, that xorq fuses it unless "
        "--no-fuse); otherwise it runs from its archive with a warning. An "
        "unbound entry always re-invokes."
    ),
)


rename_params_option = click.option(
    "--rename-params",
    "raw_rename_params",
    multiple=True,
    help="Rename a parameter on a specific entry: entry,old_name,new_name (repeatable).",
)


code_option = click.option(
    "-c",
    "--code",
    default=None,
    help="Inline Ibis code expression applied to `source`.",
)


sync_option = click.option(
    "--sync/--no-sync",
    default=True,
    show_default=True,
    help="Push the catalog to its remotes after the operation.",
)


def env_options(fn):
    fn = click.option(
        "--env-prefix",
        default=None,
        help=(
            "Env-var prefix for the annex remote"
            " (for example XORQ_CATALOG_S3_; mutually exclusive with --env-file)."
        ),
    )(fn)
    fn = click.option(
        "--env-file",
        type=click.Path(exists=True, dir_okay=False),
        default=None,
        help=(
            "Env file for the annex remote"
            " (for example .env.catalog.s3; mutually exclusive with --env-prefix)."
        ),
    )(fn)
    return fn


gcs_option = click.option(
    "--gcs",
    is_flag=True,
    help="Apply GCS defaults to S3 config (annex remote or content store).",
)


content_store_option = click.option(
    "--content-store",
    "content_store_type",
    type=click.Choice(["s3", "directory", "presigned"]),
    default=None,
    help="Create a pointer catalog backed by directory, S3, or hosted storage.",
)


json_option = click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output as JSON.",
)
