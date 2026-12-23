from __future__ import annotations

import itertools
from functools import cache, partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, TypeGuard

import toolz

import xorq.vendor.ibis.expr.types as ir
from xorq.common.utils.file_utils import (
    normalize_read_path_md5sum,
)
from xorq.common.utils.file_utils import (
    # the stat opt-out, importable from here as it was when it was the default
    normalize_read_path_stat as normalize_read_path_stat,
)
from xorq.common.utils.inspect_utils import (
    get_arguments,
)
from xorq.config import default_backend
from xorq.expr.relations import (
    Read,
)
from xorq.vendor import ibis
from xorq.vendor.ibis import Schema
from xorq.vendor.ibis.common.collections import FrozenOrderedDict
from xorq.vendor.ibis.util import (
    gen_name,
    normalize_filenames,
)


if TYPE_CHECKING:
    from xorq.backends.xorq_datafusion import Backend


DEFAULT_CHUNKSIZE = 10_000

# Backends whose read_parquet/read_csv route through a read_record_batches
# taking a ``mode`` (so they accept ``mode="replace"`` to avoid "relation
# already exists" errors). Membership is about that kwarg, not about ADBC:
# redshift qualifies with no ADBC branch at all -- its ingest is psycopg only.
# Snowflake is excluded: its read_record_batches is ADBC, but read_parquet/read_csv
# are native (kwargs become FILE_FORMAT options, where ``mode`` is invalid).
# mssql qualifies: its read_parquet/read_csv read through the default backend
# and hand ``mode`` to its ADBC read_record_batches.
_ADBC_BACKENDS = frozenset(("sqlite", "postgres", "databricks", "redshift", "mssql"))

# Backend-specific parameter names for the file path argument.
_PATH_PARAM_NAMES = frozenset(("path", "paths", "source", "source_list"))


def is_multi_read_path(path: object) -> TypeGuard[list | tuple]:
    return isinstance(path, (list, tuple))


def freeze_read_path(path: Any) -> Any:
    # Read hashes its args, so a multi-path read must be a tuple, not a list;
    # a one-element sequence is the single path it holds
    if not is_multi_read_path(path):
        return path
    return path[0] if len(path) == 1 else tuple(path)


def validate_relocatable_path(path: Any) -> None:
    if is_multi_read_path(path) and len(path) > 1:
        raise ValueError(f"relocatable=True needs a single path, got {len(path)} paths")


def validate_backend_path(con: Backend, path: Any) -> None:
    if is_multi_read_path(path) and not path:
        raise ValueError("At least one path is required")
    # a backend whose reader takes one path sets `reads_single_path = True`;
    # unflagged backends get the sequence and fail at execution if they can't
    if (
        getattr(con, "reads_single_path", False)
        and is_multi_read_path(path)
        and len(path) > 1
    ):
        raise ValueError(
            f"the {con.name} backend reads a single path, got {len(path)} paths"
        )


def freeze(value):
    """The hashable twin of a reader kwarg value, recursively.

    A ``Read`` is a ``Concrete`` and hashes its kwargs, so a dict becomes a
    ``FrozenOrderedDict`` (still a dict to the reader, and the type the yaml
    round trip hands back) and a list or tuple a tuple, values included. An
    ibis ``Schema`` is a ``Mapping`` too and must stay a ``Schema``, hence
    the match on ``dict`` and not on ``Mapping``.

    Contract
    --------
    Preconditions
        - A tuple is handed to the reader where the caller wrote a list;
          every reader here accepts both.
    """
    match value:
        case dict():
            return FrozenOrderedDict({k: freeze(v) for k, v in value.items()})
        case list() | tuple():
            return tuple(freeze(v) for v in value)
        case _:
            return value


def make_read_kwargs(f, *args, **kwargs):
    read_kwargs = get_arguments(f, *args, **kwargs)
    kwargs = read_kwargs.pop("kwargs", {})
    # Normalize backend-specific path parameter names to "hash_path" so that
    # Read nodes are portable across backends.
    read_kwargs = dict(
        ("hash_path", freeze_read_path(v)) if k in _PATH_PARAM_NAMES else (k, v)
        for k, v in read_kwargs.items()
    )
    return tuple((k, freeze(v)) for k, v in (*read_kwargs.items(), *kwargs.items()))


def relocatable_read_path(path: str | Path) -> tuple[str, str]:
    """Path parts (``(<dir>, <filename>)``) of a bundled relocatable read.

    Single source of truth for the on-disk layout of a relocated read: the
    directory comes from ``BundledSourceTypes.read`` and the filename is the
    content hash of the source. Both the pre-hash pass
    (``_prepare_relocatable_reads``) and the write pass
    (``ExprDumper._prepare_relocatable_read``) derive the serialized
    ``read_path`` from this, so they cannot drift.
    """
    from xorq.common.utils.dasher import tokenize  # noqa: PLC0415
    from xorq.ibis_yaml.enums import BundledSourceTypes  # noqa: PLC0415

    path = Path(path)
    return (
        BundledSourceTypes.read.value,
        f"{tokenize(normalize_read_path_md5sum(path))}{path.suffix}",
    )


def relocatable_read_path_str(path: str | Path) -> str:
    """Serialized ``read_path`` of a bundled relocatable read (``"reads/<hash>.ext"``).

    Single source of the *joined* form of :func:`relocatable_read_path`, shared by
    the pre-hash pass (``_prepare_relocatable_reads``) and the write pass
    (``ExprDumper._prepare_relocatable_read``) so the ``read_path`` string cannot
    drift between them -- byte-equality of the two is exactly what makes a
    relocated build load+rebuild hash-stable.
    """
    return "/".join(relocatable_read_path(path))


def csv_inference_kwarg(key, value):
    """``pd.read_csv``'s spelling of one backend ``read_csv`` kwarg, or nothing.

    The delimiter is ``delim`` or ``sep`` on duckdb, ``delimiter`` on datafusion
    and ``sep`` on pandas; the header is a boolean on duckdb (``header``) and
    datafusion (``has_header``) where pandas takes the row index or ``None``;
    ``names`` and ``encoding`` are spelt the same everywhere; the leading lines
    to drop are ``skip`` on duckdb and ``skiprows`` on pandas, and the decimal
    mark ``decimal_separator`` on duckdb and ``decimal`` on pandas.
    Every other kwarg says where the rows land (``table_name``, ``mode``,
    ``temporary``, ``ingest_kwargs``) or how the backend parses past the
    columns, and stays with the backend.
    """
    match key, value:
        case (("sep" | "delim" | "delimiter"), _):
            return {"sep": value}
        case (("header" | "has_header"), bool()):
            return {"header": 0 if value else None}
        case (("header" | "has_header"), _):
            return {"header": value}
        case (("skip" | "skiprows"), _):
            return {"skiprows": value}
        case (("decimal_separator" | "decimal"), _):
            return {"decimal": value}
        case (("names" | "encoding"), _):
            return {key: value}
        case _:
            return {}


@toolz.curry
def infer_csv_schema_pandas(path, chunksize=DEFAULT_CHUNKSIZE, **kwargs):
    import pandas as pd  # noqa: PLC0415
    import pyarrow as pa  # noqa: PLC0415

    path = normalize_filenames(path)
    gen = pd.read_csv(path[0], chunksize=chunksize, **kwargs)
    df = next(gen)
    batch = pa.RecordBatch.from_pandas(df, preserve_index=False)
    schema = ibis.Schema.from_pyarrow(batch.schema)
    return schema


def infer_csv_schema(path, **read_kwargs):
    """The inference ``deferred_read_csv`` records for a csv file.

    pandas', reading the file with the reader options among the bound backend's
    ``read_csv`` kwargs, in pandas' spelling (`csv_inference_kwarg`), so the
    inferred columns are the ones the backend will read.
    """
    return infer_csv_schema_pandas(
        path, **toolz.merge(itertools.starmap(csv_inference_kwarg, read_kwargs.items()))
    )


@cache
def parquet_inference_con():
    """The one datafusion session parquet inference reads through.

    Memoized because a `check-sources` sweep infers once per parquet leaf and a
    build once per `deferred_read_parquet`, and a session costs more to build
    than the read costs to run.

    View types are off so the inferred schema follows the file's own types:
    datafusion otherwise reads ``large_string`` as ``string_view``, which maps
    to ``string`` and loses the width, and ``binary`` as ``binary_view``.
    ``large_binary`` still maps to ``Binary``: ibis has no LargeBinary.
    """
    from xorq.backends.xorq_datafusion import connect  # noqa: PLC0415
    from xorq.internal import SessionConfig  # noqa: PLC0415

    return connect(
        SessionConfig().set(
            "datafusion.execution.parquet.schema_force_view_types", "false"
        )
    )


def infer_parquet_schema_datafusion(path, **read_kwargs):
    """The inference ``deferred_read_parquet`` records for a parquet file.

    Always datafusion's, whatever backend the read is bound to: a parquet file
    carries its own schema, but the arrow type each engine maps a given logical
    type onto is not the same everywhere, so the recorded schema is pinned to
    one engine and re-read with that same one. The file's own schema is also
    why ``read_kwargs`` is accepted and unread: no reader option changes it,
    and the drift probe hands every inference the read's kwargs the same way.

    The session is shared, so the registration is not: a generated name keeps
    two concurrent inferences from reading each other's file, and dropping it
    afterwards keeps a process that infers N files from holding N tables.
    """
    con = parquet_inference_con()
    table_name = gen_name("infer_parquet")
    try:
        return con.read_parquet(path, table_name=table_name).schema()
    finally:
        con.con.deregister_table(table_name)


# The inference each deferred read runs at build time, and so the one that has
# to be re-run to get a schema comparable with what it recorded. Read from here
# by `deferred_read_csv`/`deferred_read_parquet` *and* by the catalog's
# `check-sources` probe (`xorq.catalog.drift.get_read_inference`), so a change
# of default cannot leave the probe comparing two engines about a file nobody
# touched.
# Read-only: one mutated entry would change both what a build records and what
# the probe compares it against, which is the drift this constant exists to
# make impossible.
DEFAULT_READ_INFERENCE = MappingProxyType(
    {
        "read_csv": infer_csv_schema,
        "read_parquet": infer_parquet_schema_datafusion,
    }
)


def read_csv_schema_kwargs(con, schema):
    """How ``con.read_csv`` spells a caller's schema.

    duckdb, and gizmosql which mirrors it, take ``columns=``; every other
    backend takes ``schema=``. Decided here once, for ``deferred_read_csv``
    and for the backends that read csv through the user-settable default
    backend.
    """
    if schema is None:
        return {}
    if con.name in ("duckdb", "gizmosql"):
        return {"columns": schema}
    return {"schema": schema}


def read_csv_rbr(*args, schema=None, chunksize=DEFAULT_CHUNKSIZE, dtype=None, **kwargs):
    """Deferred and streaming csv reading via pandas"""
    import pandas as pd  # noqa: PLC0415
    import pyarrow as pa  # noqa: PLC0415

    if dtype is not None:
        raise TypeError("pass `dtype` as pyarrow `schema`")
    if chunksize is None:
        raise ValueError("chunksize must not be `None`")
    if schema is not None:
        schema = ibis.schema(schema)
        dtype = {col: typ.to_pandas() for col, typ in schema.items()}
        schema = schema.to_pyarrow()
    # schema is always nullable (this is good)
    paths = normalize_filenames(*args)

    gen = map(
        partial(pa.RecordBatch.from_pandas, preserve_index=False),
        itertools.chain.from_iterable(
            pd.read_csv(
                path,
                dtype=dtype,
                chunksize=chunksize,
                **kwargs,
            )
            for path in paths
        ),
    )
    if schema is None:
        el, gen = toolz.peek(gen)
        schema = el.schema

    def cast_gen():
        yield from (batch.cast(schema) for batch in gen)

    rbr = pa.RecordBatchReader.from_batches(
        schema,
        cast_gen(),
    )
    return rbr


def deferred_read_csv(
    path: str | Path | list[str | Path] | tuple[str | Path, ...],
    con: Backend | None = None,
    table_name: str | None = None,
    schema: Schema | None = None,
    normalize_method: Callable = normalize_read_path_md5sum,
    relocatable: bool = False,
    **kwargs: Any,
) -> ir.Table:
    """
    Create a deferred read operation for CSV files that will execute only when needed.

    This function creates a representation of a read operation that doesn't immediately
    load data into memory. Instead, it registers the operation to be performed when
    the resulting expression is executed.

    The function works with different backend engines (pandas, duckdb, postgres, etc.)
    and adapts the read parameters accordingly.


    Parameters
    ----------
    path : str, Path, or list or tuple of str or Path
        The path to the CSV file to be read. This can be a local file path or a URL.

    con : Backend, optional
        The connection object representing the backend where the CSV will be read.
        This can be any backend that supports reading CSV files (pandas, duckdb,
        postgres, etc.).

    table_name : str, optional
        The name to give to the resulting table in the backend. If not provided,
        a unique name will be generated automatically.

    schema : Schema, optional
        The schema definition for the CSV data. If not provided, the schema will
        be inferred from the data by sampling the CSV file.

    normalize_method : Callable, optional
        The method that returns the values to be used in the hashing of the Read operation.
        Defaults to the MD5 of the file contents; ``normalize_read_path_stat``
        keys on mtime, size and inode instead. A build relocates local reads by
        default and keys them on MD5 whatever this is set to; the choice
        survives a build only with ``relocate_reads=False`` and an explicit
        ``table_name``.

    relocatable : bool, optional
        When True, ``xorq build`` will copy the backing file into the build
        artifact and rewrite the path so the archive is self-contained.

    kwargs : Any
        Additional keyword arguments that will be passed to the backend's read_csv
        method. The schema inference reads the file with the delimiter and
        header among them, in the backend's own spelling.

    Returns
    -------
    Expr
        An expression representing the deferred read operation.
    """

    method_name = "read_csv"
    # a custom inference reads the file its own way and is handed the path alone;
    # the default reads it with the reader kwargs the backend will
    infer_schema = kwargs.pop("infer_schema", None) or partial(
        DEFAULT_READ_INFERENCE[method_name], **kwargs
    )

    if con is None:
        con = default_backend()
    validate_backend_path(con, path)
    if relocatable:
        validate_relocatable_path(path)

    method = getattr(con, method_name)

    if table_name is None:
        table_name = gen_name(f"xorq-{method_name}")
    if schema is None:
        schema = infer_schema(path)
    if con.name in _ADBC_BACKENDS:
        kwargs.setdefault("mode", "replace")
    read_kwargs = make_read_kwargs(
        method,
        path,
        table_name=table_name,
        **read_csv_schema_kwargs(con, schema),
        **kwargs,
    )
    # lock down: reject unserializable methods up front -- before the relocatable
    # override would mask a user-supplied custom callable (#2155)
    from xorq.ibis_yaml.normalize_registry import validate  # noqa: PLC0415

    validate(normalize_method)
    if relocatable:
        read_kwargs = read_kwargs + (("relocatable", True),)
        normalize_method = normalize_read_path_md5sum
    return Read(
        method_name=method_name,
        name=table_name,
        schema=schema,
        source=con,
        read_kwargs=read_kwargs,
        normalize_method=normalize_method,
    ).to_expr()


def deferred_read_parquet(
    path: str | Path | list[str | Path] | tuple[str | Path, ...],
    con: Backend | None = None,
    table_name: str | None = None,
    schema: Schema | None = None,
    normalize_method: Callable = normalize_read_path_md5sum,
    relocatable: bool = False,
    **kwargs: Any,
) -> ir.Table:
    """
     Create a deferred read operation for Parquet files that will execute only when needed.

    This function creates a representation of a read operation that doesn't immediately
    load data into memory. Instead, it registers the operation to be performed when
    the resulting expression is executed.

    Parameters
    ----------
    path : str, Path, or list or tuple of str or Path
        The path to the Parquet file or directory to be read.

    con : Backend, optional
        The connection object representing the backend where the Parquet data will be read.

    table_name : str, optional
        The name to give to the resulting table in the backend. If not provided,
        a unique name will be generated automatically.

    normalize_method : Callable, optional
        The method that returns the values to be used in the hashing of the Read operation.
        Defaults to the MD5 of the file contents; ``normalize_read_path_stat``
        keys on mtime, size and inode instead. A build relocates local reads by
        default and keys them on MD5 whatever this is set to; the choice
        survives a build only with ``relocate_reads=False`` and an explicit
        ``table_name``.

    relocatable : bool, optional
        When True, ``xorq build`` will copy the backing file into the build
        artifact and rewrite the path so the archive is self-contained.

    **kwargs : dict
        Additional keyword arguments passed to the backend's read_parquet method.

    Returns
    -------
    Expr
        An expression representing the deferred read operation.
    """

    method_name = "read_parquet"
    if con is None:
        con = default_backend()
    validate_backend_path(con, path)
    if relocatable:
        validate_relocatable_path(path)
    method = getattr(con, method_name)
    if table_name is None:
        table_name = gen_name(f"xorq-{method_name}")
    if not schema:
        schema = DEFAULT_READ_INFERENCE[method_name](path)
    if con.name in _ADBC_BACKENDS:
        kwargs.setdefault("mode", "replace")
    read_kwargs = make_read_kwargs(method, path, table_name=table_name, **kwargs)
    # lock down: reject unserializable methods up front -- before the relocatable
    # override would mask a user-supplied custom callable (#2155)
    from xorq.ibis_yaml.normalize_registry import validate  # noqa: PLC0415

    validate(normalize_method)
    if relocatable:
        read_kwargs = read_kwargs + (("relocatable", True),)
        normalize_method = normalize_read_path_md5sum
    return Read(
        method_name=method_name,
        name=table_name,
        schema=schema,
        source=con,
        read_kwargs=read_kwargs,
        normalize_method=normalize_method,
    ).to_expr()
