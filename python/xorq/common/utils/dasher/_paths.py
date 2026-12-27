"""Path canonicalization, stat'ing, and extractors.

The catalog-extract tempdir prefix
(``…/xorq-catalog-<random>/``) is stripped so two ``load_expr_from_zip``
calls on the same zip produce equal tokens (ADR-0007).  Local paths are
stat'd to preserve ``ModificationTimeStrategy`` invalidation semantics;
HTTP and cloud paths use ``HEAD`` / object-metadata calls.
"""

from __future__ import annotations

import functools
import http.client
import itertools
import pathlib
import re
import urllib.error
import urllib.request

import yaml12

from xorq.common.constants import CLOUD_SCHEMES, HTTP_SCHEMES, REMOTE_SCHEMES
from xorq.common.utils.file_utils import normalize_read_path_stat
from xorq.common.utils.redact_utils import redact_location


# Catalog-extract tempdir prefix. ``xorq.catalog.expr_utils.load_expr_from_zip``
# extracts each load into a fresh ``tempfile.mkdtemp(prefix="xorq-catalog-")``,
# so the absolute paths embedded in DataFusion/DuckDB plan strings differ per
# load and would otherwise leak per-load randomness into the DT token. The
# greedy regex strips everything up to and including the last
# ``xorq-catalog-<…>/`` segment, leaving the build-hashed suffix (which IS
# content-addressed and stable across reloads). Owned by ADR-0007.
_CATALOG_EXTRACT_DIR_RE = re.compile(r".*/xorq-catalog-[^/]+/")


def _canonicalize_catalog_path(s: str) -> tuple[str, bool]:
    """Strip the ``xorq-catalog-<random>/`` tempdir prefix if present.

    Returns the canonicalized path AND whether canonicalization actually
    fired — callers should skip the ``stat`` step on canonicalized paths
    because the canonicalized form is now relative and the per-load tempfile
    has a fresh inode/mtime that would defeat catalog-reload stability.
    """
    canonical = _CATALOG_EXTRACT_DIR_RE.sub("", s)
    return canonical, canonical != s


def _describe_head_failure(path: str, exc: Exception) -> str:
    """A local failure's text (``exc``), with ``path`` and any file name it
    names shown redacted, or its class name when it has no text."""
    urls = (path, getattr(exc, "filename", None))
    text = functools.reduce(
        lambda text, url: text.replace(url, redact_location(url)),
        (url for url in urls if isinstance(url, str) and url),
        str(exc),
    )
    return text or type(exc).__name__


def _head(path: str):
    """The HEAD response for ``path``, or why it failed. The reason carries no
    text the server chose, which can echo the request line or a redirect
    target with its signature."""
    try:
        req = urllib.request.Request(
            path, method="HEAD", headers={"User-Agent": "xorq-cache"}
        )
        return urllib.request.urlopen(req, timeout=10)
    except (ValueError, http.client.InvalidURL):
        # http.client.InvalidURL quotes the netloc (a password split at an
        # unencoded / reads as a port) and urllib's own ValueErrors quote the
        # whole URL: name the kind only
        return "invalid URL"
    except urllib.error.HTTPError as exc:
        # the reason phrase and a refused redirect's target are the server's
        return f"HTTP Error {exc.code}"
    except http.client.HTTPException as exc:
        # a dropped connection or a garbage status line (which may echo the
        # request line): a server failure, named by its kind only
        return type(exc).__name__
    except (urllib.error.URLError, OSError) as exc:
        return _describe_head_failure(path, exc)


def _normalize_path_stat(path: str, **kwargs) -> tuple:
    """Stable metadata for a path: HTTP HEAD, cloud metadata, or local stat."""

    if isinstance(path, str) and path.startswith(HTTP_SCHEMES):
        match _head(path):
            case str() as reason:
                # raised outside any except block: the urllib exception (whose
                # .url/.filename hold the URL, or a redirect target carrying an
                # X-Amz-Signature) is neither __cause__ nor __context__
                raise OSError(
                    f"failed to HEAD {redact_location(path)!r} for cache-key "
                    f"metadata: {reason}"
                )
            case resp:
                headers = resp.info()
                return (
                    ("url", path),
                    *(
                        (k, headers.get(k))
                        for k in (
                            "ETag",
                            "Last-Modified",
                            "Content-Length",
                            "Content-Type",
                        )
                    ),
                )
    if isinstance(path, str) and path.startswith(CLOUD_SCHEMES):
        from xorq.expr import api  # noqa: PLC0415

        meta = api.get_object_metadata(path, **kwargs)
        return tuple(
            (k, meta.get(k))
            for k in ("location", "last_modified", "size", "e_tag", "version")
        )
    p = pathlib.Path(path)
    if p.exists():
        return normalize_read_path_stat(p)
    raise FileNotFoundError(f"local path does not exist: {redact_location(path)!r}")


def _stat_or_canonical(path: str) -> tuple:
    """Token for an extracted file path.

    Paths that were canonicalized (relative after stripping the
    ``xorq-catalog-…/`` prefix) live in a tempdir whose inode/mtime differ
    per reload — stat'ing them would defeat catalog-reload stability. The
    canonical path already carries the build-hashed prefix, which is
    content-addressed, so the canonical string alone is a stable token.

    Non-canonical (absolute) paths point at user-managed files; stat them
    to keep ``ModificationTimeStrategy`` cache invalidation working (see
    ``test_parquet_cache_storage``).
    """

    if isinstance(path, str) and (
        path.startswith(REMOTE_SCHEMES) or pathlib.Path(path).is_absolute()
    ):
        return _normalize_path_stat(path)
    return ("canonical-build-path", path)


def _extract_duckdb_file_paths(sql_ddl: str) -> tuple[str, ...]:
    """Extract file paths from a DuckDB DDL's read_parquet/read_csv literals.

    Paths are canonicalized via :func:`_canonicalize_catalog_path` so loads of
    a catalog zip into different tempdirs produce stable tokens.
    """

    import sqlglot as sg  # noqa: PLC0415

    tree = sg.parse_one(sql_ddl, dialect="duckdb")

    def canon(raw):
        if raw.startswith(REMOTE_SCHEMES):
            return raw
        p = pathlib.Path(raw)
        absolute = str(p if p.is_absolute() else pathlib.Path("/") / raw)
        canonical, _ = _canonicalize_catalog_path(absolute)
        return canonical

    # sqlglot>=28 parses duckdb read_parquet() into a typed ReadParquet node;
    # older sqlglot emits an Anonymous func named "read_parquet". Both keep the
    # path in expressions[0], so the extraction below is shared. (ReadCSV is
    # typed on both.)
    read_parquet_cls = getattr(sg.exp, "ReadParquet", None)
    if read_parquet_cls is not None:
        parquet_funcs = tree.find_all(read_parquet_cls)
    else:
        parquet_funcs = (
            func
            for func in tree.find_all(sg.exp.Anonymous)
            if (func.name or "").lower() == "read_parquet"
        )

    # expressions[0] is the path; restrict to it to avoid capturing
    # string-valued kwargs.
    parquet_paths = tuple(
        canon(lit.this)
        for func in parquet_funcs
        if func.expressions
        for lit in func.expressions[0].find_all(sg.exp.Literal)
        if lit.is_string
    )
    # ReadCSV's func.expressions hold keyword args whose string literals are
    # not paths; restrict to func.this (the path argument).
    csv_paths = tuple(
        canon(lit.this)
        for func in tree.find_all(sg.exp.ReadCSV)
        if func.this is not None
        for lit in func.this.find_all(sg.exp.Literal)
        if lit.is_string
    )
    return parquet_paths + csv_paths


def _extract_datafusion_plan_paths(ep_str: str) -> tuple[str, ...]:
    """Extract file paths from a DataFusion execution plan's ``file_groups``.

    DataFusion's plan repr strips the leading ``/`` from absolute local paths;
    we restore it. Catalog-extract tempdir prefixes
    (``…/xorq-catalog-<random>/``) are then stripped via
    :func:`_canonicalize_catalog_path` so two ``load_expr_from_zip`` calls on
    the same zip produce equal tokens (ADR-0007).
    """

    file_groups_match = re.search(r"file_groups=(\{[^}]*\})", ep_str)
    if not file_groups_match:
        return ()
    parsed = yaml12.parse_yaml(file_groups_match.group(1))
    (groups,) = parsed.values()
    out = []
    for raw in itertools.chain.from_iterable(groups):
        if raw.startswith(REMOTE_SCHEMES):
            out.append(raw)
            continue
        p = pathlib.Path(raw)
        absolute = str(p if p.is_absolute() else pathlib.Path("/") / raw)
        canonical, _ = _canonicalize_catalog_path(absolute)
        out.append(canonical)
    return tuple(out)


__all__ = [
    "_canonicalize_catalog_path",
    "_extract_datafusion_plan_paths",
    "_extract_duckdb_file_paths",
    "_normalize_path_stat",
    "_stat_or_canonical",
]
