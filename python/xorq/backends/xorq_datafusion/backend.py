from __future__ import annotations

import contextlib
import functools
import inspect
import itertools
import typing
import warnings
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn


if TYPE_CHECKING:
    import pandas as pd
    import pyarrow.dataset as ds

import pyarrow as pa
import sqlglot as sg
import sqlglot.expressions as sge
from batchcorder import StreamCache
from xorq_datafusion import TeeTableProvider

import xorq
import xorq.common.exceptions as com
import xorq.expr.datatypes as dt
import xorq.expr.udf as expr_udf
import xorq.internal as df
import xorq.vendor.ibis.expr.operations as ops
import xorq.vendor.ibis.expr.schema as sch
import xorq.vendor.ibis.expr.types as ir
from xorq.backends.xorq_datafusion.compiler import compiler
from xorq.backends.xorq_datafusion.provider import IbisTableProvider
from xorq.common.utils import classproperty
from xorq.common.utils.arrow_utils import (
    drop_pandas_schema_metadata,
    refuse_pandas_schema_metadata,
)
from xorq.common.utils.aws_utils import make_s3_connection
from xorq.common.utils.datafusion_utils import (
    deregister_temporary_table,
    table_kind,
)
from xorq.common.utils.deltalake_utils import import_delta_table
from xorq.expr import Expr
from xorq.expr.pyaggregator import PyAggregator, make_struct_type
from xorq.internal import (
    DataFrame,
    SessionConfig,
    SessionContext,
    Table,
    WindowEvaluator,
    WindowUDF,
    udwf,
)
from xorq.vendor import ibis
from xorq.vendor.ibis.backends import (
    CanCreateCatalog,
    CanCreateDatabase,
    CanCreateSchema,
    NoUrl,
)
from xorq.vendor.ibis.backends.sql import SQLBackend
from xorq.vendor.ibis.backends.sql.compilers.base import C
from xorq.vendor.ibis.expr.operations.udf import InputType
from xorq.vendor.ibis.formats.pyarrow import PyArrowType
from xorq.vendor.ibis.util import gen_name, normalize_filename, normalize_filenames


__all__ = [
    "Backend",
    "connect",
]


_DEFAULT_CATALOG = "datafusion.catalog.default_catalog"
_DEFAULT_SCHEMA = "datafusion.catalog.default_schema"


def _select_and_cast(batch: pa.RecordBatch, schema: pa.Schema) -> pa.RecordBatch:
    missing = set(schema.names) - set(batch.schema.names)
    if missing:
        raise ValueError(f"batch schema mismatch: {sorted(missing)}")
    extra = set(batch.schema.names) - set(schema.names)
    if extra:
        warnings.warn(
            f"batch has extra columns not in schema, dropping: {sorted(extra)}",
            stacklevel=2,
        )
    return batch.select(schema.names).cast(schema)


def _casting_reader(
    schema: pa.Schema, batches: Iterable[pa.RecordBatch]
) -> pa.RecordBatchReader:
    return pa.RecordBatchReader.from_batches(
        schema, (_select_and_cast(batch, schema) for batch in batches)
    )


def _target_schema(schema: pa.Schema | None, default: pa.Schema) -> pa.Schema:
    """Pick the schema to cast to, without pandas' schema metadata.

    DataFusion's schema equality is metadata-sensitive, so a table registered
    with the ``{"pandas": ...}`` blob cannot join one registered without it
    (xorq #2266). Batches are cast to the returned schema, so dropping it here
    strips the blob from the whole registration.

    A caller-supplied ``schema`` is normalized too, not just the source's own:
    an explicit schema is as likely to come from ``pa.Table.from_pandas`` as an
    inferred one, and honoring the blob there would reopen the bug for exactly
    the callers being explicit about their types. Every other metadata key and
    all field-level metadata survive, so an extension type declared through
    ``schema`` still round-trips.
    """
    return drop_pandas_schema_metadata(schema if schema is not None else default)


def _compile_pyarrow_udwf(udwf_node: Any) -> WindowUDF:
    def make_datafusion_udwf(
        input_types,
        return_type,
        name,
        evaluate=None,
        evaluate_all=None,
        evaluate_all_with_rank=None,
        supports_bounded_execution=False,
        uses_window_frame=False,
        include_rank=False,
        volatility="immutable",
        **kwargs,
    ):
        def return_value(value):
            def f(_):
                return value

            return f

        kwds = {
            "evaluate": evaluate,
            "evaluate_all": evaluate_all,
            "evaluate_all_with_rank": evaluate_all_with_rank,
            "supports_bounded_execution": return_value(supports_bounded_execution),
            "uses_window_frame": return_value(uses_window_frame),
            "include_rank": return_value(include_rank),
            **kwargs,
        }
        mytyp = type(
            name,
            (WindowEvaluator,),
            kwds,
        )
        my_udwf = udwf(
            mytyp(),
            input_types,
            return_type,
            volatility=str(volatility),
            # datafusion normalizes to lower case and ibis doesn't quote
            name=name.lower(),
        )
        return my_udwf

    config = udwf_node.__config__ | {
        "input_types": tuple(
            dtype.to_pyarrow() for dtype in udwf_node.__config__["input_types"]
        ),
        "return_type": udwf_node.__config__["return_type"].to_pyarrow(),
    }

    my_udwf = make_datafusion_udwf(**config)
    return my_udwf


def _compile_pyarrow_udaf(udaf_node):
    func = udaf_node.__func__
    name = udaf_node.__func_name__
    return_type = PyArrowType.from_ibis(udaf_node.dtype)
    parameters = [
        (param_name, PyArrowType.from_ibis(param.annotation.pattern.dtype))
        for param_name, param in udaf_node.__signature__.parameters.items()
        if param_name != "where"
    ]
    if not parameters:
        raise ValueError(
            f"UDAF '{name}' has no non-'where' parameters; at least one input parameter is required"
        )
    names, input_types = map(list, zip(*parameters))  # noqa
    struct_type = make_struct_type(names, input_types)

    class MyAggregator(PyAggregator):
        @classproperty
        def struct_type(cls):
            return struct_type

        def py_evaluate(self):
            struct_array = self.pystate()
            args = (struct_array.field(field_name) for field_name in self.names)
            return func(*args)

        @classproperty
        def return_type(cls):
            return return_type

        @classproperty
        def name(cls):
            return name

    return df.udaf(
        accum=MyAggregator,
        input_type=input_types,
        return_type=return_type,
        state_type=[MyAggregator.state_type],
        volatility=MyAggregator.volatility,
        name=name,
    )


class Backend(SQLBackend, CanCreateCatalog, CanCreateDatabase, CanCreateSchema, NoUrl):
    name = "xorq_datafusion"
    supports_in_memory_tables = True
    compiler = compiler
    # the remote pass hands read_record_batches a TeeTableProvider, which
    # reserves one reader per planned scan; no reader count is needed
    tee_provider_class = TeeTableProvider

    @staticmethod
    def _translate_sort(exprs: list[ir.Expr]) -> list[Expr]:
        result = []
        for expr in exprs:
            if not isinstance(node := expr.op(), ops.SortKey):
                raise ValueError(f"Expected SortKey, got {type(node)}")

            column_identifier = str(sg.to_identifier(node.name, quoted=True))
            result.append(
                Expr.column(column_identifier).sort(node.ascending, node.nulls_first)
            )

        return result

    @property
    def version(self) -> str:
        return xorq.__version__

    def do_connect(self, config: SessionConfig | None = None) -> None:
        """Creates a connection.

        Parameters
        ----------
        config
            DataFusion `SessionConfig` for session-level options; defaults to sane xorq settings if `None`.

        Examples
        --------
        >>> import xorq.api as xo
        >>> con = xo.connect()

        """
        if config is None:
            config = SessionConfig()
        config = config.with_information_schema(True).set(
            "datafusion.sql_parser.dialect", "PostgreSQL"
        )

        self.con = SessionContext(config=config)

        self._register_builtin_udfs()

    def disconnect(self) -> None:
        pass

    @contextlib.contextmanager
    def _safe_raw_sql(self, sql: sge.Statement) -> Iterator[list[pa.RecordBatch]]:
        yield self.raw_sql(sql).collect()

    def _get_schema_using_query(self, query: str) -> sch.Schema:
        name = gen_name("datafusion_metadata_view")
        table = sg.table(name, quoted=self.compiler.quoted)
        src = sge.Create(
            this=table,
            kind="VIEW",
            expression=sg.parse_one(query, read="datafusion"),
        )

        with self._safe_raw_sql(src):
            pass

        try:
            result = (
                self.raw_sql(f"DESCRIBE {table.sql(self.dialect)}")
                .to_arrow_table()
                .to_pydict()
            )
        finally:
            self.drop_view(name)
        return sch.Schema(
            {
                name: self.compiler.type_mapper.from_string(
                    type_string, nullable=is_nullable == "YES"
                )
                for name, type_string, is_nullable in zip(
                    result["column_name"], result["data_type"], result["is_nullable"]
                )
            }
        )

    def _register_builtin_udfs(self) -> None:
        from xorq.backends.xorq_datafusion import udfs  # noqa: PLC0415

        for name, func in inspect.getmembers(
            udfs,
            predicate=lambda m: (
                callable(m)
                and not m.__name__.startswith("_")
                and m.__module__ == udfs.__name__
            ),
        ):
            annotations = typing.get_type_hints(func)
            argnames = list(inspect.signature(func).parameters.keys())
            input_types = [
                PyArrowType.from_ibis(dt.dtype(annotations.get(arg_name)))
                for arg_name in argnames
            ]
            return_type = PyArrowType.from_ibis(dt.dtype(annotations["return"]))
            udf = df.udf(
                func,
                input_types=input_types,
                return_type=return_type,
                volatility="immutable",
                name=name,
            )
            self.con.register_udf(udf)

    def _prepare_to_run(self, expr: ir.Expr) -> ir.Expr:
        """Register what ``expr`` needs on this session; return what to compile.

        UDF names are the session's, not the query's: registration and SQL
        must both use the names :func:`expr_udf.distinct_training_names` gives.
        """
        renamed = expr_udf.distinct_training_names(expr)
        self._register_udfs(renamed)
        self._register_in_memory_tables(renamed)
        return renamed

    @expr_udf.share_trainings()
    def _register_udfs(self, expr: ir.Expr) -> None:
        scalar_udfs = expr.op().find(ops.ScalarUDF)
        # a path that skips the rename would score one training with
        # another's function; refuse it rather than register the wrong one
        if clashes := expr_udf.clashing_training_names(scalar_udfs):
            raise ValueError(
                f"expression UDFs named {', '.join(clashes)} carry more than one"
                " training; rename them with distinct_training_names before"
                " registering"
            )
        # compile all before registering any: compiling an expression UDF runs
        # its training, which registers its own query's UDFs on this session.
        # Numbered names mean different trainings in different queries on one
        # session; that is sound only because DataFusion binds a UDF when it
        # plans a query, so a later registration does not reach a planned one.
        udfs = [
            self._compile_pyarrow_expr_udf(udf_node)
            if isinstance(udf_node, expr_udf.ExprScalarUDF)
            else self._compile_pyarrow_udf(udf_node)
            for udf_node in scalar_udfs
            if udf_node.__input_type__ == InputType.PYARROW
        ]
        for udf in udfs:
            self.con.register_udf(udf)

        for udf_node in expr.op().find(ops.ElementWiseVectorizedUDF):
            udf = self._compile_elementwise_udf(udf_node)
            self.con.register_udf(udf)

        for agg_node in expr.op().find(ops.AggUDF):
            if agg_node.__input_type__ == InputType.PYARROW:
                if {"evaluate", "evaluate_all"}.intersection(agg_node.__config__):
                    compiled_udwf = _compile_pyarrow_udwf(agg_node)
                    self.con.register_udwf(compiled_udwf)
                else:
                    udaf = _compile_pyarrow_udaf(agg_node)
                    self.con.register_udaf(udaf)

    def _compile_pyarrow_expr_udf(self, udf_node):
        return df.udf(
            functools.partial(
                udf_node.__func__, computed_arg=expr_udf.compute_arg(udf_node)
            ),
            input_types=[PyArrowType.from_ibis(arg.dtype) for arg in udf_node.args],
            return_type=PyArrowType.from_ibis(udf_node.dtype),
            volatility=getattr(udf_node, "__config__", {}).get(
                "volatility", "volatile"
            ),
            name=udf_node.__func_name__,
        )

    def _compile_pyarrow_udf(self, udf_node):
        return df.udf(
            udf_node.__func__,
            input_types=[PyArrowType.from_ibis(arg.dtype) for arg in udf_node.args],
            return_type=PyArrowType.from_ibis(udf_node.dtype),
            volatility=getattr(udf_node, "__config__", {}).get(
                "volatility", "volatile"
            ),
            name=udf_node.__func_name__,
        )

    def _compile_elementwise_udf(self, udf_node):
        return df.udf(
            udf_node.func,
            input_types=list(map(PyArrowType.from_ibis, udf_node.input_type)),
            return_type=PyArrowType.from_ibis(udf_node.return_type),
            volatility="volatile",
            name=udf_node.__func_name__,
        )

    def raw_sql(self, query: str | sge.Expression) -> DataFrame:
        """Execute a SQL string `query` against the database."""
        with contextlib.suppress(AttributeError):
            query = query.sql(dialect=self.dialect, pretty=True)
        self._log(query)
        return self.con.sql(query)

    def insert(self, table_name, obj, schema=None, database=None, overwrite=False):
        # datafusion's own error for a view is "Insert into not implemented for
        # this table"; check the target's namespace and name the view instead
        catalog, db = self._to_catalog_db_tuple(
            self._warn_and_create_table_loc(database, schema)
        )
        if table_kind(lambda: self._schema(catalog, db), table_name) == "view":
            raise ValueError(f"cannot insert into {table_name!r}: it is a view")
        if not overwrite:
            # the base insert registers obj's UDFs and compiles it
            if isinstance(obj, ir.Expr):
                obj = expr_udf.distinct_training_names(obj)
            super().insert(table_name, obj, database=(catalog, db))
            return
        # nothing is transactional here: run the insert into a scratch table of
        # the target's schema first, so a source that reads the target, or one
        # that fails to plan or cast, raises before any rows are deleted
        staged = gen_name("insert_overwrite")
        self.create_table(
            staged, schema=self.get_schema(table_name, catalog=catalog, database=db)
        )
        try:
            super().insert(
                staged, obj.to_pyarrow() if isinstance(obj, ir.Table) else obj
            )
            self.truncate_table(table_name, database=(catalog, db))
            super().insert(table_name, self.table(staged), database=(catalog, db))
        finally:
            self.drop_table(staged)

    def truncate_table(
        self, name: str, database: str | None = None, schema: str | None = None
    ) -> None:
        # datafusion rejects TRUNCATE and INSERT OVERWRITE for a memory table;
        # DELETE FROM empties it in place
        catalog, db = self._to_catalog_db_tuple(
            self._warn_and_create_table_loc(database, schema)
        )
        target = sg.table(name, db=db, catalog=catalog, quoted=self.compiler.quoted)
        with self._safe_raw_sql(sge.delete(target)):
            pass

    def _settings(self, *names: str) -> dict[str, str]:
        query = (
            sg.select(C.name, C.value)
            .from_(sg.table("df_settings", db="information_schema"))
            .where(C.name.isin(*names))
        )
        result = self.con.sql(query.sql(self.dialect)).to_pydict()
        return dict(zip(result["name"], result["value"]))

    @property
    def current_catalog(self) -> str:
        return self._settings(_DEFAULT_CATALOG)[_DEFAULT_CATALOG]

    @property
    def current_database(self) -> str:
        return self._settings(_DEFAULT_SCHEMA)[_DEFAULT_SCHEMA]

    def list_catalogs(self, like: str | None = None) -> list[str]:
        code = (
            sg.select(C.table_catalog)
            .from_(sg.table("tables", db="information_schema"))
            .distinct()
        ).sql()
        result = self.con.sql(code).to_pydict()
        return self._filter_with_like(result["table_catalog"], like)

    def create_catalog(self, name: str, force: bool = False) -> None:
        with self._safe_raw_sql(
            sge.Create(
                kind="DATABASE",
                this=sg.to_identifier(name, quoted=self.compiler.quoted),
                exists=force,
            )
        ):
            pass

    def drop_catalog(self, name: str, force: bool = False) -> None:
        raise com.UnsupportedOperationError(
            "DataFusion does not support dropping databases"
        )

    def list_databases(
        self, like: str | None = None, catalog: str | None = None
    ) -> list[str]:
        return self._filter_with_like(
            self.con.catalog(
                self.current_catalog if catalog is None else catalog
            ).names(),
            like=like,
        )

    def create_database(
        self, name: str, catalog: str | None = None, force: bool = False
    ) -> None:
        db_name = sg.table(name, db=catalog, quoted=self.compiler.quoted)
        with self._safe_raw_sql(sge.Create(kind="SCHEMA", this=db_name, exists=force)):
            pass

    def drop_database(
        self, name: str, catalog: str | None = None, force: bool = False
    ) -> None:
        db_name = sg.table(name, db=catalog, quoted=self.compiler.quoted)
        with self._safe_raw_sql(sge.Drop(kind="SCHEMA", this=db_name, exists=force)):
            pass

    def list_tables(
        self,
        like: str | None = None,
        database: tuple[str, str] | str | None = None,
    ) -> list[str]:
        """Return the list of table names in a database.

        Parameters
        ----------
        like
            A pattern in Python's regex format.
        database
            The database to list, as ``"db"``, ``"catalog.db"`` or
            ``("catalog", "db")``. Defaults to the current database.

        Returns
        -------
        list[str]
            The table names in `database` that match the pattern `like`.
        """
        catalog, db = (
            (None, None)
            if database is None
            else self._to_catalog_db_tuple(self._to_sqlglot_table(database))
        )
        try:
            names = self._schema(catalog, db).names()
        except KeyError:
            # an absent catalog or database holds no tables, as on the
            # information_schema backends
            names = ()
        return self._filter_with_like(names, like)

    def get_schema(
        self,
        table_name: str,
        *,
        catalog: str | None = None,
        database: str | None = None,
    ) -> sch.Schema:
        return sch.schema(self._schema(catalog, database).table(table_name).schema)

    def register(
        self,
        source: str
        | Path
        | pa.Table
        | pa.RecordBatch
        | pa.RecordBatchReader
        | ds.Dataset
        | pd.DataFrame
        | ir.Expr
        | Table
        | DataFrame,
        table_name: str | None = None,
        **kwargs: Any,
    ) -> ir.Table:
        """Register a data set with `table_name` located at `source`.

        Parameters
        ----------
        source
            The data source(s). Maybe a path to a file or directory of
            parquet/csv files, a pandas dataframe, or a pyarrow table, dataset
            or record batch.
        table_name
            The name of the table
        kwargs
            DataFusion-specific keyword arguments. Only applied to path and
            record-batch-reader sources; ignored for expr, DataFrame, and
            in-memory table sources.

        """
        import pandas as pd  # noqa: PLC0415
        import pyarrow.dataset as ds  # noqa: PLC0415

        # Phase 1: resolve ir.Expr to a concrete type before dispatch.
        if isinstance(source, ir.Expr):
            source = self._resolve_expr_for_register(source)

        table_name = table_name or gen_name("register")
        table_ident = str(sg.to_identifier(table_name, quoted=self.compiler.quoted))

        # Phase 2: path sources delegate entirely to read helpers.
        if isinstance(source, (str, Path)):
            return self._register_path(str(source), table_name=table_name, **kwargs)

        # Phase 3: normalize pandas DataFrame to Arrow Table before dispatch.
        if isinstance(source, pd.DataFrame):
            source = pa.Table.from_pandas(source)
            source = source.drop(
                [col for col in source.column_names if col.startswith("__index_level_")]
            )

        # Phase 4: dispatch to the DataFusion registration API. Arrow sources get
        # their pandas schema metadata dropped: DataFusion's schema equality is
        # metadata-sensitive, so two tables carrying different blobs cannot join.
        self.con.deregister_table(table_ident)
        match source:
            case pa.Table():
                source = drop_pandas_schema_metadata(source)
                self.con.register_record_batches(table_ident, [source.to_batches()])
            case pa.RecordBatch():
                source = drop_pandas_schema_metadata(source)
                self.con.register_record_batches(table_ident, [[source]])
            case pa.RecordBatchReader():
                if "ordering" in kwargs:
                    kwargs["sort_order"] = self._translate_sort(kwargs.pop("ordering"))
                source = drop_pandas_schema_metadata(source)
                self.con.register_record_batch_reader(table_ident, source, **kwargs)
            case ds.Dataset():
                source = drop_pandas_schema_metadata(source)
                self.con.register_dataset(table_ident, source)
            case ir.Table():
                # Cross-backend expr: IbisTableProvider declares a schema rebuilt
                # from the ibis schema, which never carries the blob, and strips
                # its scan output so the two agree.
                self.con.register_table_provider(table_ident, IbisTableProvider(source))
            case ir.Expr():
                # Cross-backend non-table expr: materialize via source's own
                # backend. The pandas backend's to_pyarrow_batches does leak the
                # blob (it builds the result with pa.Table.from_pandas and the
                # convert_table cast is skipped when the types already match), so
                # the strip is what keeps the reader agreeing with the schema
                # DataFusion records here.
                self.con.register_record_batch_reader(
                    table_ident,
                    drop_pandas_schema_metadata(source.to_pyarrow_batches()),
                )
            case Table():
                self.con.register_table(table_ident, source)
            case DataFrame():
                self.con.register_dataframe(table_ident, source)
            case _:
                raise ValueError(f"Unknown `source` type {type(source)}")

        return self.table(table_name)

    def _resolve_expr_for_register(self, source: ir.Expr) -> Any:
        backends, has_unbound = source._find_backends()
        if has_unbound:
            raise ValueError(
                "Cannot register an expression with unbound tables; "
                "bind all tables to a backend before registering"
            )
        if len(backends) > 1:
            raise ValueError("Multiple backends found for this expression")
        if not backends:
            # Pure in-memory expr (e.g. memtable): materialize now.
            return self.execute(source)
        backend = backends[0]
        if not isinstance(backend, Backend):
            # Cross-backend expr: leave as ir.Expr; the match arms register it by
            # executing on the source's own backend.
            return source
        # Same-backend DataFusion expr: compile to a native DataFrame instead of
        # routing through IbisTableProvider. scan() would synchronously re-enter
        # this connection, and a reentrant (>=3-level) expr then starves the
        # tokio worker pool and deadlocks on core-limited runners (issue #1580).
        # another instance of this class: its session gets the registration
        prepare = backend._prepare_to_run  # xorq-style: disable=protected-access
        raw_sql = backend.compile(prepare(source).as_table())
        return backend.con.sql(raw_sql)

    def _register_path(self, path: str, table_name: str, **kwargs: Any) -> ir.Table:
        if path.startswith(("parquet://", "parq://")) or path.endswith(
            ("parq", "parquet")
        ):
            return self.read_parquet(path, table_name=table_name, **kwargs)
        if path.startswith(("csv://", "txt://")) or path.endswith(
            ("csv", "tsv", "txt")
        ):
            return self.read_csv(path, table_name=table_name, **kwargs)
        self._register_failure()

    def register_table_provider(
        self,
        source: ir.Table,
        table_name: str | None = None,
    ) -> ir.Table:
        table_name = table_name or gen_name("register_table_provider")
        table_ident = str(sg.to_identifier(table_name, quoted=self.compiler.quoted))
        self.con.deregister_table(table_ident)
        self.con.register_table_provider(table_ident, IbisTableProvider(source))
        return self.table(table_name)

    def _register_failure(self) -> NoReturn:
        msg = ", ".join(
            m[0] for m in inspect.getmembers(self) if m[0].startswith("read_")
        )
        raise ValueError(
            f"Cannot infer appropriate read function for input, "
            f"please call one of {msg} directly"
        )

    def _register_in_memory_table(self, op: ops.InMemoryTable) -> None:
        name = op.name
        schema = op.schema

        self.con.deregister_table(name)
        table = drop_pandas_schema_metadata(op.data.to_pyarrow(schema))
        self.con.register_record_batches(
            name, [table.to_batches() or [pa.RecordBatch.from_pylist([], table.schema)]]
        )

    def _register_in_memory_tables(self, expr: ir.Expr) -> None:
        if self.supports_in_memory_tables:
            for memtable in expr.op().find(ops.InMemoryTable):
                self._register_in_memory_table(memtable)

    def read_csv(
        self, path: str | Path, table_name: str | None = None, **kwargs: Any
    ) -> ir.Table:
        """Register a CSV file as a table in the current database.

        Parameters
        ----------
        path
            The data source. A string or Path to the CSV file.
        table_name
            An optional name to use for the created table. This defaults to
            a sequentially generated name.
        **kwargs
            Additional keyword arguments passed to Datafusion loading function.

        Returns
        -------
        ir.Table
            The just-registered table

        """
        path = normalize_filenames(path)
        table_name = table_name or gen_name("read_csv")
        kwargs.setdefault("file_extension", Path(path[0]).suffix)

        storage_options, is_connection_set = make_s3_connection()
        if is_connection_set:
            kwargs["storage_options"] = storage_options | kwargs.get(
                "storage_options", {}
            )

        if schema := kwargs.get("schema"):
            if isinstance(schema, ibis.Schema):
                kwargs["schema"] = schema.to_pyarrow()

        self.con.deregister_table(table_name)
        self.con.register_csv(table_name, path, **kwargs)
        return self.table(table_name)

    def read_parquet(
        self, path: str | Path, table_name: str | None = None, **kwargs: Any
    ) -> ir.Table:
        """Register a parquet file as a table in the current database.

        Parameters
        ----------
        path
            The data source.
        table_name
            An optional name to use for the created table. This defaults to
            a sequentially generated name.
        **kwargs
            Additional keyword arguments passed to Datafusion loading function.

        Returns
        -------
        ir.Table
            The just-registered table

        """
        path = normalize_filenames(path)
        table_name = table_name or gen_name("read_parquet")
        kwargs.setdefault("file_extension", Path(path[0]).suffix)

        self.con.deregister_table(table_name)
        self.con.register_parquet(table_name, path, **kwargs)
        return self.table(table_name)

    def read_delta(
        self, source_table: str | Path, table_name: str | None = None, **kwargs: Any
    ) -> ir.Table:
        """Register a Delta Lake table as a table in the current database.

        Parameters
        ----------
        source_table
            The data source. Must be a directory
            containing a Delta Lake table.
        table_name
            An optional name to use for the created table. This defaults to
            a sequentially generated name.
        **kwargs
            Additional keyword arguments passed to deltalake.DeltaTable.

        Returns
        -------
        ir.Table
            The just-registered table

        """
        source_table = normalize_filename(source_table)

        table_name = table_name or gen_name("read_delta")

        self.con.deregister_table(table_name)

        DeltaTable = import_delta_table()

        delta_table = DeltaTable(source_table, **kwargs)

        return self.register(delta_table.to_pyarrow_dataset(), table_name=table_name)

    def read_record_batches(
        self,
        source: pa.Table
        | pa.RecordBatchReader
        | StreamCache
        | TeeTableProvider
        | Iterable[pa.RecordBatch],
        table_name: str | None = None,
        schema: pa.Schema | None = None,
    ) -> ir.Table:
        """Register Arrow data as a table in the current database.

        Each batch is cast to a target schema before being handed to
        DataFusion. This prevents silent data corruption when physical Arrow
        types differ from the declared schema (e.g. ``large_utf8`` batches
        with a ``utf8`` schema), which would otherwise cause DataFusion to
        misread 64-bit offsets as 32-bit across the C Data Interface boundary.

        Parameters
        ----------
        source
            The Arrow data to register. Accepts:

            - ``StreamCache`` — multi-scan capable; batches are cast and
              re-ingested into a new inner cache.
            - ``TeeTableProvider`` — registered as is: every scan in the next
              query replays its stream, read at most once. It serves a single
              query and cannot cast, so ``schema`` must be ``None`` or equal
              to its schema.
            - ``pa.Table`` — converted to batches via ``to_batches()``.
            - ``pa.RecordBatchReader`` — consumed directly; schema taken from
              the reader.
            - Any ``Iterable[pa.RecordBatch]`` (list, tuple, generator) —
              schema inferred from the first batch. Empty iterables raise
              ``ValueError`` because no schema can be inferred. ``pa.Table``
              and ``pa.RecordBatchReader`` may be empty (schema is already
              known).
        table_name
            Name for the registered table. Defaults to a sequentially
            generated name.
        schema
            Logical schema to project and cast batches to. For one-shot
            sources (``pa.Table``, ``pa.RecordBatchReader``, iterables) this
            both drops extra physical columns and retypes via
            ``_select_and_cast``. For a ``StreamCache`` source it only retypes
            (``cast`` requires matching field names): column projection must
            already have happened upstream, before the cache. Defaults to
            ``None``, which uses the source's declared schema.

        Returns
        -------
        ir.Table
            The just-registered table.

        Raises
        ------
        TypeError
            If ``source`` is not a ``pa.Table``, ``pa.RecordBatchReader``, or iterable.
        ValueError
            If ``source`` is an iterable with no rows (schema cannot be inferred),
            or if a batch is missing columns required by the declared schema,
            or if a ``TeeTableProvider`` carries pandas schema metadata or a
            schema differing from ``schema``.
            Cast errors from type incompatibilities are deferred: they surface
            during ``.execute()``, not at this call site, because batches are
            cast lazily as DataFusion consumes the reader.

        Examples
        --------
        From a ``pa.Table``:

        >>> import pyarrow as pa
        >>> import xorq.api as xo
        >>> t = xo.connect().read_record_batches(pa.table({"a": [1, 2, 3]}))

        From a list of ``pa.RecordBatch``:

        >>> batches = [pa.record_batch({"a": [1, 2]}), pa.record_batch({"a": [3]})]
        >>> t = xo.connect().read_record_batches(batches)

        """
        table_name = table_name or gen_name("read_record_batches")
        table_ident = str(sg.to_identifier(table_name, quoted=self.compiler.quoted))
        registered: Any = None
        match source:
            case TeeTableProvider():
                refuse_pandas_schema_metadata(source.schema)
                if schema is not None and not schema.equals(source.schema):
                    raise ValueError(
                        "a TeeTableProvider cannot be cast; cast its upstream "
                        "reader before building it"
                    )
                registered = source
            case StreamCache():
                target_schema = _target_schema(schema, source.schema)
                # source.cast returns a CastingStreamCache: a replayable view
                # over the *same* cache that retypes on each read, so DataFusion's
                # repeated scans share one buffer and the source's max_readers
                # bound still drives eviction. cast only retypes -- it requires
                # matching field names -- so column projection must already have
                # happened upstream, before the cache (the remote-table path does
                # this; see the remote pass, REMOTE_PASS). Wrapping a
                # second StreamCache here to drop columns would double-buffer the
                # data and defeat eviction, so we let cast raise on a name
                # mismatch rather than accommodate it.
                registered = source.cast(target_schema)
            case pa.Table():
                target_schema = _target_schema(schema, source.schema)
                batches = source.to_batches()
            case pa.RecordBatchReader():
                target_schema = _target_schema(schema, source.schema)
                batches = source
            case str() | bytes():
                raise TypeError(f"unsupported source type: {type(source).__name__}")
            case _ if hasattr(source, "__iter__"):
                it = iter(source)
                try:
                    first = next(it)
                except StopIteration:
                    raise ValueError("source has no rows") from None
                target_schema = _target_schema(schema, first.schema)
                batches = itertools.chain([first], it)
            case _:
                # module-qualified: batchcorder_datafusion's TeeTableProvider
                # shares the name of the one this backend takes
                raise TypeError(
                    "unsupported source type: "
                    f"{type(source).__module__}.{type(source).__qualname__}"
                )
        if registered is None:
            registered = _casting_reader(target_schema, batches)
        # Build the ir.Table after registering; if that build fails, deregister
        # so a failed call never leaves a half-registered table behind. Applies
        # to every source type, not just the lazy StreamCache path.
        # replace an existing table only once the source has been accepted
        self.con.deregister_table(table_ident)
        if isinstance(registered, TeeTableProvider):
            self.con.register_table_provider(table_ident, registered)
        else:
            self.con.register_record_batch_reader(table_ident, registered)
        try:
            return self.table(table_name)
        except Exception:
            self.con.deregister_table(table_ident)
            raise

    def _schema(self, catalog: str | None = None, database: str | None = None) -> Any:
        """The session schema `catalog.database`, each part defaulting to the
        session's configured default, read in one settings query."""
        defaults = (
            self._settings(_DEFAULT_CATALOG, _DEFAULT_SCHEMA)
            if catalog is None or database is None
            else {}
        )
        return self.con.catalog(
            defaults[_DEFAULT_CATALOG] if catalog is None else catalog
        ).database(defaults[_DEFAULT_SCHEMA] if database is None else database)

    def drop_table(
        self,
        name: str,
        database: tuple[str, str] | str | None = None,
        force: bool = False,
    ) -> None:
        # DROP TABLE skips a temporary table (a TeeTableProvider), so one in
        # the default schema is deregistered here. With ``database`` given the
        # call goes to DROP, which leaves a temporary table in place.
        if database is None and deregister_temporary_table(
            self.con, self._schema, name, quoted=self.compiler.quoted
        ):
            return
        super().drop_table(name, database=database, force=force)

    def execute(self, expr: ir.Expr, **kwargs: Any):
        batch_reader = self.to_pyarrow_batches(expr, **kwargs)
        return expr.__pandas_result__(
            batch_reader.read_pandas(timestamp_as_object=True)
        )

    def to_pyarrow(self, expr: ir.Expr, **kwargs: Any) -> pa.Table:
        batch_reader = self.to_pyarrow_batches(expr, **kwargs)
        arrow_table = batch_reader.read_all()
        return expr.__pyarrow_result__(arrow_table)

    def to_pyarrow_batches(
        self,
        expr: ir.Expr,
        *,
        chunk_size: int = 1_000_000,
        **kwargs: Any,
    ) -> pa.ipc.RecordBatchReader:
        return self._to_pyarrow_batches(expr, chunk_size=chunk_size, **kwargs)

    def _to_pyarrow_batches(
        self,
        expr: ir.Expr,
        *,
        chunk_size: int = 1_000_000,
        **kwargs: Any,
    ) -> pa.ipc.RecordBatchReader:
        renamed = self._prepare_to_run(expr)
        raw_sql = self.compile(renamed.as_table(), **kwargs)
        frame = self.con.sql(raw_sql)
        schema = renamed.as_table().schema()
        pyarrow_schema = schema.to_pyarrow()
        struct_schema = schema.as_struct().to_pyarrow()

        def make_gen():
            yield from (
                pa.RecordBatch.from_struct_array(
                    pa.RecordBatch.from_arrays(
                        batch.to_pyarrow().columns, schema=pyarrow_schema
                    )
                    .to_struct_array()
                    .cast(struct_schema)
                )
                for batch in frame.execute_stream()
            )

        return pa.ipc.RecordBatchReader.from_batches(
            pyarrow_schema,
            make_gen(),
        )

    def create_table(
        self,
        name: str,
        obj: pd.DataFrame | pa.Table | ir.Table | None = None,
        *,
        schema: sch.Schema | None = None,
        database: tuple[str, str] | str | None = None,
        temp: bool = False,
        overwrite: bool = False,
    ) -> ir.Table:
        """Create a table in Datafusion.

        Parameters
        ----------
        name
            Name of the table to create
        obj
            The data with which to populate the table; optional, but at least
            one of `obj` or `schema` must be specified
        schema
            The schema of the table to create; optional, but at least one of
            `obj` or `schema` must be specified
        database
            The name of the database in which to create the table; if not
            passed, the current database is used.
        temp
            Accepted for API compatibility; DataFusion tables already live
            only as long as the session, so no TEMPORARY clause is emitted
        overwrite
            If `True`, replace the table if it already exists, otherwise fail
            if the table exists

        """
        if obj is None and schema is None:
            raise ValueError("Either `obj` or `schema` must be specified")

        quoted = self.compiler.quoted
        catalog, db = self._to_catalog_db_tuple(self._to_sqlglot_table(database))
        target = sg.table(name, db=db, catalog=catalog, quoted=quoted)
        if obj is None:
            # registered as arrow, not DDL: SQL types can't spell LargeUtf8,
            # int8, timestamp time zones or structs
            ident = target.sql(self.dialect)
            empty = pa.RecordBatch.from_pylist([], schema.to_pyarrow())
            if overwrite:
                self.con.deregister_table(ident)
            self.con.register_record_batches(ident, [[empty]])
            return self.table(name, database=database)

        table = obj if isinstance(obj, ir.Expr) else ibis.memtable(obj, schema=schema)

        table = self._prepare_to_run(table)
        compiler = self.compiler

        relname = "_"
        query = sg.select(
            *(
                compiler.cast(sg.column(col, table=relname, quoted=quoted), dtype).as_(
                    col, quoted=quoted
                )
                if not isinstance(dtype, dt.LargeString)
                else compiler.f.arrow_cast(
                    sg.column(col, table=relname, quoted=quoted), "LargeUtf8"
                ).as_(col, quoted=quoted)
                for col, dtype in table.schema().items()
            )
        ).from_(
            compiler.to_sqlglot(table).subquery(
                sg.to_identifier(relname, quoted=quoted)
            )
        )

        create_stmt = sge.Create(
            kind="TABLE",
            this=target,
            expression=query,
            replace=overwrite,
        )

        with self._safe_raw_sql(create_stmt):
            pass

        return self.table(name, database=database)

    def to_parquet(
        self,
        expr: ir.Table,
        path: str | Path,
        *,
        params: Mapping[ir.Scalar, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        import pyarrow.parquet as pq  # noqa: PLC0415

        with expr.to_pyarrow_batches(params=params) as batch_reader:
            with pq.ParquetWriter(path, batch_reader.schema, **kwargs) as writer:
                for batch in batch_reader:
                    writer.write_batch(batch)

    def register_udwf(self, func: WindowUDF) -> None:
        self.con.register_udwf(func)


def connect(config: SessionConfig | None = None) -> Backend:
    con = Backend()
    con.do_connect(config)
    return con
