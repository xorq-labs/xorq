from __future__ import annotations

import contextlib
import re
from functools import partial
from typing import NoReturn

import sqlglot as sg
import sqlglot.expressions as sge

import xorq.common.exceptions as com
import xorq.vendor.ibis.expr.datatypes as dt
from xorq.vendor.ibis.common.annotations import ValidationError
from xorq.vendor.ibis.common.collections import FrozenDict
from xorq.vendor.ibis.formats import TypeMapper
from xorq.vendor.ibis.util import get_subclasses


typecode = sge.DataType.Type

_from_sqlglot_types = {
    typecode.BIGDECIMAL: partial(dt.Decimal, 76, 38),
    typecode.BIGINT: dt.Int64,
    typecode.BINARY: dt.Binary,
    typecode.BOOLEAN: dt.Boolean,
    typecode.CHAR: dt.String,
    typecode.DATE: dt.Date,
    typecode.DATETIME: dt.Timestamp,
    typecode.DATE32: dt.Date,
    typecode.DOUBLE: dt.Float64,
    typecode.ENUM: dt.String,
    typecode.ENUM8: dt.String,
    typecode.ENUM16: dt.String,
    typecode.FLOAT: dt.Float32,
    typecode.FIXEDSTRING: dt.String,
    typecode.HSTORE: partial(dt.Map, dt.string, dt.string),
    typecode.INET: dt.INET,
    typecode.INT128: partial(dt.Decimal, 38, 0),
    typecode.INT256: partial(dt.Decimal, 76, 0),
    typecode.INT: dt.Int32,
    typecode.IPADDRESS: dt.INET,
    typecode.JSON: dt.JSON,
    typecode.JSONB: partial(dt.JSON, binary=True),
    typecode.LONGBLOB: dt.Binary,
    typecode.LONGTEXT: dt.String,
    typecode.MEDIUMBLOB: dt.Binary,
    typecode.MEDIUMTEXT: dt.String,
    typecode.MONEY: dt.Decimal(19, 4),
    typecode.NCHAR: dt.String,
    typecode.NAME: dt.String,
    typecode.NULL: dt.Null,
    typecode.NVARCHAR: dt.String,
    typecode.OBJECT: partial(dt.Map, dt.string, dt.json),
    typecode.ROWVERSION: partial(dt.Binary, nullable=False),
    typecode.SMALLINT: dt.Int16,
    typecode.SMALLMONEY: dt.Decimal(10, 4),
    typecode.TEXT: dt.String,
    typecode.TIME: dt.Time,
    typecode.TIMETZ: dt.Time,
    typecode.TINYBLOB: dt.Binary,
    typecode.TINYINT: dt.Int8,
    typecode.TINYTEXT: dt.String,
    typecode.UBIGINT: dt.UInt64,
    typecode.UINT: dt.UInt32,
    typecode.USMALLINT: dt.UInt16,
    typecode.UTINYINT: dt.UInt8,
    typecode.UUID: dt.UUID,
    typecode.VARBINARY: dt.Binary,
    typecode.VARCHAR: dt.String,
    typecode.VARIANT: dt.JSON,
    typecode.SET: partial(dt.Array, dt.string),
    #############################
    # Unsupported sqlglot types #
    #############################
    # BIT = auto() # mysql
    # BIGSERIAL = auto()
    # DATETIME64 = auto() # clickhouse
    # ENUM = auto()
    # INT4RANGE = auto()
    # INT4MULTIRANGE = auto()
    # INT8RANGE = auto()
    # INT8MULTIRANGE = auto()
    # NUMRANGE = auto()
    # NUMMULTIRANGE = auto()
    # TSRANGE = auto()
    # TSMULTIRANGE = auto()
    # TSTZRANGE = auto()
    # TSTZMULTIRANGE = auto()
    # DATERANGE = auto()
    # DATEMULTIRANGE = auto()
    # HLLSKETCH = auto()
    # IMAGE = auto()
    # IPPREFIX = auto()
    # SERIAL = auto()
    # SET = auto()
    # SMALLSERIAL = auto()
    # SUPER = auto()
    # TIMESTAMPLTZ = auto()
    # UNKNOWN = auto()  # Sentinel value, useful for type annotation
    # UINT128 = auto()
    # UINT256 = auto()
    # USERDEFINED = "USER-DEFINED"
    # XML = auto()
}

with contextlib.suppress(AttributeError):
    _from_sqlglot_types[typecode.UNIQUEIDENTIFIER] = dt.UUID

_to_sqlglot_types = {
    dt.Null: typecode.NULL,
    dt.Boolean: typecode.BOOLEAN,
    dt.Int8: typecode.TINYINT,
    dt.Int16: typecode.SMALLINT,
    dt.Int32: typecode.INT,
    dt.Int64: typecode.BIGINT,
    dt.UInt8: typecode.UTINYINT,
    dt.UInt16: typecode.USMALLINT,
    dt.UInt32: typecode.UINT,
    dt.UInt64: typecode.UBIGINT,
    dt.Float16: typecode.FLOAT,
    dt.Float32: typecode.FLOAT,
    dt.Float64: typecode.DOUBLE,
    dt.String: typecode.VARCHAR,
    dt.Binary: typecode.VARBINARY,
    dt.INET: typecode.INET,
    dt.UUID: typecode.UUID,
    dt.MACADDR: typecode.VARCHAR,
    dt.Date: typecode.DATE,
    dt.Time: typecode.TIME,
}

_geotypes = {
    "POINT": dt.Point,
    "LINESTRING": dt.LineString,
    "POLYGON": dt.Polygon,
    "MULTIPOINT": dt.MultiPoint,
    "MULTILINESTRING": dt.MultiLineString,
    "MULTIPOLYGON": dt.MultiPolygon,
}


class SqlglotType(TypeMapper):
    dialect: str | None = None
    """The dialect this parser is for."""

    default_nullable = True
    """Default nullability when not specified."""

    default_decimal_precision: int | None = None
    """Default decimal precision when not specified."""

    default_decimal_scale: int | None = None
    """Default decimal scale when not specified."""

    default_temporal_scale: int | None = None
    """Default temporal scale when not specified."""

    default_interval_precision: str | None = None
    """Default interval precision when not specified."""

    unknown_type_strings: dict[str, dt.DataType] = {}
    """String to ibis datatype mapping to use when converting unknown types."""

    @classmethod
    def to_ibis(cls, typ: sge.DataType, nullable: bool | None = None) -> dt.DataType:
        """Convert a sqlglot type to an ibis type."""
        typecode = typ.this

        # broken sqlglot thing
        if isinstance(typecode, sge.Interval):
            typ = sge.DataType(
                this=sge.DataType.Type.INTERVAL,
                expressions=[typecode.unit],
            )
            typecode = typ.this

        if method := getattr(cls, f"_from_sqlglot_{typecode.name}", None):
            dtype = method(*typ.expressions)
        elif (known_typ := _from_sqlglot_types.get(typecode)) is not None:
            dtype = known_typ(nullable=cls.default_nullable)
        else:
            dtype = dt.unknown

        if nullable is not None:
            return dtype.copy(nullable=nullable)
        else:
            return dtype

    @classmethod
    def from_ibis(cls, dtype: dt.DataType) -> sge.DataType:
        """Convert an Ibis dtype to an sqlglot dtype.

        A dtype with no mapping of its own, such as ``LargeString``, takes
        the mapping of its nearest base class.
        """
        for typ in type(dtype).__mro__:
            if method := getattr(cls, f"_from_ibis_{typ.__name__}", None):
                return method(dtype)
            if typ in _to_sqlglot_types:
                return sge.DataType(this=_to_sqlglot_types[typ])
        raise KeyError(type(dtype))

    @classmethod
    def from_string(cls, text: str, nullable: bool | None = None) -> dt.DataType:
        if dtype := cls.unknown_type_strings.get(text.lower()):
            return dtype

        try:
            sgtype = sg.parse_one(text, into=sge.DataType, read=cls.dialect)
        except sg.errors.ParseError:
            # If sqlglot can't parse the type fall back to `dt.unknown`
            return dt.unknown
        else:
            return cls.to_ibis(sgtype, nullable=nullable)

    @classmethod
    def to_string(cls, dtype: dt.DataType) -> str:
        return cls.from_ibis(dtype).sql(dialect=cls.dialect)

    @classmethod
    def _from_sqlglot_ARRAY(cls, value_type: sge.DataType) -> dt.Array:
        return dt.Array(cls.to_ibis(value_type), nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_MAP(
        cls, key_type: sge.DataType, value_type: sge.DataType
    ) -> dt.Map:
        return dt.Map(
            cls.to_ibis(key_type),
            cls.to_ibis(value_type),
            nullable=cls.default_nullable,
        )

    @classmethod
    def _from_sqlglot_STRUCT(cls, *fields: sge.ColumnDef) -> dt.Struct:
        types = {}
        for i, field in enumerate(fields):
            if isinstance(field, sge.ColumnDef):
                types[field.name] = cls.to_ibis(field.args["kind"])
            else:
                types[f"f{i:d}"] = cls.from_string(str(field))
        return dt.Struct(types, nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP(cls, scale=None) -> dt.Timestamp:
        return dt.Timestamp(
            scale=cls.default_temporal_scale if scale is None else int(scale.this.this),
            nullable=cls.default_nullable,
        )

    @classmethod
    def _from_sqlglot_TIMESTAMPTZ(cls, scale=None) -> dt.Timestamp:
        return dt.Timestamp(
            timezone="UTC",
            scale=cls.default_temporal_scale if scale is None else int(scale.this.this),
            nullable=cls.default_nullable,
        )

    @classmethod
    def _from_sqlglot_TIMESTAMPLTZ(cls, scale=None) -> dt.Timestamp:
        return dt.Timestamp(
            timezone="UTC",
            scale=cls.default_temporal_scale if scale is None else int(scale.this.this),
            nullable=cls.default_nullable,
        )

    @classmethod
    def _from_sqlglot_TIMESTAMPNTZ(cls, scale=None) -> dt.Timestamp:
        return dt.Timestamp(
            timezone=None,
            scale=cls.default_temporal_scale if scale is None else int(scale.this.this),
            nullable=cls.default_nullable,
        )

    @classmethod
    def _from_sqlglot_INTERVAL(
        cls, precision_or_span: sge.IntervalSpan | None = None
    ) -> dt.Interval:
        nullable = cls.default_nullable
        if precision_or_span is None:
            precision_or_span = cls.default_interval_precision

        if isinstance(precision_or_span, str):
            return dt.Interval(precision_or_span, nullable=nullable)
        elif isinstance(precision_or_span, sge.IntervalSpan):
            if (expression := precision_or_span.expression) is not None:
                unit = expression.this
            else:
                unit = precision_or_span.this.this
            return dt.Interval(unit=unit, nullable=nullable)
        elif isinstance(precision_or_span, sge.Var):
            return dt.Interval(unit=precision_or_span.this, nullable=nullable)
        elif precision_or_span is None:
            raise com.XorqTypeError("Interval precision is None")
        else:
            raise com.XorqTypeError(precision_or_span)

    @classmethod
    def _from_sqlglot_DECIMAL(
        cls,
        precision: sge.DataTypeParam | None = None,
        scale: sge.DataTypeParam | None = None,
    ) -> dt.Decimal:
        if precision is None:
            precision = cls.default_decimal_precision
        else:
            precision = int(precision.this.this)

        if scale is None:
            scale = cls.default_decimal_scale
        else:
            scale = int(scale.this.this)

        return dt.Decimal(precision, scale, nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_GEOMETRY(
        cls, arg: sge.DataTypeParam | None = None, srid: sge.DataTypeParam | None = None
    ) -> sge.DataType:
        if arg is not None:
            typeclass = _geotypes[arg.this.this]
        else:
            typeclass = dt.GeoSpatial
        if srid is not None:
            srid = int(srid.this.this)
        return typeclass(geotype="geometry", nullable=cls.default_nullable, srid=srid)

    @classmethod
    def _from_sqlglot_GEOGRAPHY(
        cls, arg: sge.DataTypeParam | None = None, srid: sge.DataTypeParam | None = None
    ) -> sge.DataType:
        if arg is not None:
            typeclass = _geotypes[arg.this.this]
        else:
            typeclass = dt.GeoSpatial
        if srid is not None:
            srid = int(srid.this.this)
        return typeclass(geotype="geography", nullable=cls.default_nullable, srid=srid)

    @classmethod
    def _from_ibis_JSON(cls, dtype: dt.JSON) -> sge.DataType:
        return sge.DataType(this=typecode.JSONB if dtype.binary else typecode.JSON)

    @classmethod
    def _from_ibis_Interval(cls, dtype: dt.Interval) -> sge.DataType:
        assert dtype.unit is not None, "interval unit cannot be None"
        return sge.DataType(
            this=typecode.INTERVAL,
            expressions=[sge.Var(this=dtype.unit.name)],
        )

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> sge.DataType:
        value_type = cls.from_ibis(dtype.value_type)
        return sge.DataType(this=typecode.ARRAY, expressions=[value_type], nested=True)

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        key_type = cls.from_ibis(dtype.key_type)
        value_type = cls.from_ibis(dtype.value_type)
        return sge.DataType(
            this=typecode.MAP, expressions=[key_type, value_type], nested=True
        )

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> sge.DataType:
        fields = [
            sge.ColumnDef(
                # always quote struct fields to allow reserved words as field names
                this=sg.to_identifier(name, quoted=True),
                kind=cls.from_ibis(field),
            )
            for name, field in dtype.items()
        ]
        return sge.DataType(this=typecode.STRUCT, expressions=fields, nested=True)

    @classmethod
    def _from_ibis_Decimal(cls, dtype: dt.Decimal) -> sge.DataType:
        if (precision := dtype.precision) is None:
            precision = cls.default_decimal_precision

        if (scale := dtype.scale) is None:
            scale = cls.default_decimal_scale

        expressions = []

        if precision is not None:
            expressions.append(sge.DataTypeParam(this=sge.Literal.number(precision)))

        if scale is not None:
            if precision is None:
                raise com.XorqTypeError(
                    "Decimal scale cannot be specified without precision"
                )
            expressions.append(sge.DataTypeParam(this=sge.Literal.number(scale)))

        return sge.DataType(this=typecode.DECIMAL, expressions=expressions or None)

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        code = typecode.TIMESTAMP if dtype.timezone is None else typecode.TIMESTAMPTZ
        if dtype.scale is not None:
            scale = sge.DataTypeParam(this=sge.Literal.number(dtype.scale))
            return sge.DataType(this=code, expressions=[scale])
        else:
            return sge.DataType(this=code)

    @classmethod
    def _from_ibis_GeoSpatial(cls, dtype: dt.GeoSpatial):
        expressions = [None]

        if (srid := dtype.srid) is not None:
            expressions.append(sge.DataTypeParam(this=sge.convert(srid)))

        this = getattr(typecode, dtype.geotype.upper())

        return sge.DataType(this=this, expressions=expressions)

    @classmethod
    def _from_ibis_SpecificGeometry(cls, dtype: dt.GeoSpatial):
        expressions = [
            sge.DataTypeParam(this=sge.Var(this=dtype.__class__.__name__.upper()))
        ]

        if (srid := dtype.srid) is not None:
            expressions.append(sge.DataTypeParam(this=sge.convert(srid)))

        this = getattr(typecode, dtype.geotype.upper())
        return sge.DataType(this=this, expressions=expressions)

    _from_ibis_Point = _from_ibis_LineString = _from_ibis_Polygon = (
        _from_ibis_MultiLineString
    ) = _from_ibis_MultiPoint = _from_ibis_MultiPolygon = _from_ibis_SpecificGeometry


class PostgresType(SqlglotType):
    dialect = "postgres"
    default_interval_precision = "s"
    default_temporal_scale = 6

    unknown_type_strings = FrozenDict(
        {
            "vector": dt.unknown,
            "tsvector": dt.unknown,
            "line": dt.linestring,
            "line[]": dt.Array(dt.linestring),
            "polygon": dt.polygon,
            "polygon[]": dt.Array(dt.polygon),
            "point": dt.point,
            "point[]": dt.Array(dt.point),
            "macaddr": dt.macaddr,
            "macaddr[]": dt.Array(dt.macaddr),
            "macaddr8": dt.macaddr,
            "macaddr8[]": dt.Array(dt.macaddr),
            "name": dt.string,
            # information schema dtypes
            # defined as nonnegative int
            "information_schema.cardinal_number": dt.uint64,
            # character string with no specific max length
            "information_schema.character_data": dt.string,
            # same as above but used for SQL identifiers
            "information_schema.sql_identifier": dt.string,
            # "domain over type `timestamp with time zone`"
            "information_schema.time_stamp": dt.timestamp,
            # the pre-bool version of bool kept for backwards compatibility
            "information_schema.yes_or_no": dt.string,
            # a case-insensitive string that has it's own type for some reason
            "citext": dt.string,
        }
    )

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        if not dtype.key_type.is_string():
            raise com.XorqTypeError("Postgres only supports string keys in maps")
        if not dtype.value_type.is_string():
            raise com.XorqTypeError("Postgres only supports string values in maps")
        return sge.DataType(this=typecode.HSTORE)

    @classmethod
    def from_string(cls, text: str, nullable: bool | None = None) -> dt.DataType:
        if text.lower().startswith("vector"):
            text = "vector"

        return super().from_string(text, nullable=nullable)


class RedshiftType(PostgresType):
    """Redshift's type mapping, which is *nearly* PostgreSQL's.

    Required in the first place because ``TYPE_MAPPERS`` is keyed by dialect
    name and sqlglot's metaclass makes a dialect class hash equal to its name:
    the moment the Redshift compiler stopped reporting ``"postgres"`` as its
    dialect, ``Schema.to_sqlglot`` raised ``KeyError: Redshift`` for every
    ``CREATE TABLE`` the backend emits. Retargeting the dialect without adding
    this would break ingest while leaving all the SQL-generation tests green.

    Note this mapper is reached by dialect *name*. The compiler's own
    ``type_mapper`` attribute is a separate binding and must be set on
    ``RedshiftCompiler`` as well, or the warehouse-to-ibis read path keeps
    parsing type strings as PostgreSQL.

    The overrides below were MEASURED against a live Redshift Serverless
    warehouse on 2026-09-25 -- ``CREATE`` acceptance and an ``INSERT``
    round-trip per candidate, each in a rolled-back transaction. This class
    previously carried the PostgreSQL spellings unchanged, with a docstring
    saying they were suspected-wrong but unverified; six of the thirteen types
    a representative schema renders were in fact rejected outright:

        TIMESTAMP(6)      FeatureNotSupported: timestamp column does not
                          support precision.
        TIMESTAMPTZ(6)    SyntaxError -- and the retargeted dialect's
                          ``TIMESTAMP(6) WITH TIME ZONE`` spelling carries the
                          same modifier, so it fails the same way.
        BYTEA             unsupported type -- fixed by the dialect retarget
                          alone, which renders VARBINARY as VARBYTE.
        UTINYINT          type "utinyint" does not exist
        BIGINT[]          unsupported type -- Redshift has no array types
        STRUCT<...>       SyntaxError -- Redshift has no struct type

    A bare ``VARCHAR`` is accepted and is ``VARCHAR(256)``, so it was the one
    divergence that failed at ``INSERT`` rather than ``CREATE``, and only for
    values over 256 bytes -- which is why every earlier probe missed it.
    """

    dialect = "redshift"

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        """No precision modifier, on either spelling.

        ``PostgresType`` inherits ``default_temporal_scale = 6``, and the base
        implementation renders that as ``TIMESTAMP(6)``. Redshift rejects the
        modifier outright rather than ignoring it, and a timestamp column is
        the common case for ``read_parquet``, so this is the override that
        decides whether v1 ingest works on real files at all.

        Dropping it costs nothing: Redshift's ``TIMESTAMP`` is microsecond
        precision, which is exactly what the modifier asked for. Measured, a
        value with ``.123456`` round-trips intact.
        """
        code = typecode.TIMESTAMP if dtype.timezone is None else typecode.TIMESTAMPTZ
        return sge.DataType(this=code)

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        """``VARCHAR(65535)``, Redshift's maximum, rather than a bare
        ``VARCHAR``.

        In PostgreSQL a bare ``VARCHAR`` is unbounded; in Redshift it means
        ``VARCHAR(256)``, and the 257th byte fails the ``INSERT`` -- measured,
        ``Value too long for character type``. An ibis ``String`` carries no
        length, so there is no width to propagate and the maximum is the only
        spelling that cannot silently reject valid data.

        The cost is real but is the right trade: Redshift allocates query
        working memory from the DECLARED width, so max-width columns are a
        documented performance anti-pattern. Truncating user data is worse
        than a slow scan, and a narrower width would have to come from a
        length ibis does not model.
        """
        return sge.DataType(
            this=typecode.VARCHAR,
            expressions=[sge.DataTypeParam(this=sge.convert(65535))],
        )

    @classmethod
    def _from_ibis_Decimal(cls, dtype: dt.Decimal) -> sge.DataType:
        """Refuse a precision past Redshift's documented maximum of 38, and
        give an unparameterized decimal an explicit precision.

        The inherited mapper spells ``DECIMAL(76, 38)`` verbatim, which the
        ``CREATE`` or ``CAST`` rejects without naming the column.
        """
        if dtype.precision is not None and dtype.precision > 38:
            raise com.UnsupportedBackendType(
                f"Redshift decimals hold at most 38 digits; {dtype} does not "
                "fit. Cast the column to a narrower decimal or to a float first."
            )
        if dtype.precision is None and dtype.scale is None:
            # A bare DECIMAL is arbitrary-precision in PostgreSQL and
            # DECIMAL(18, 0) -- an integer -- in Redshift. The inherited
            # visitors upcast to it before ROUND and %, so round(2) of 0.0312
            # came back 0 and a float modulus divided by a truncated operand
            # (measured on compute, 2026-09-28). The widest precision, with
            # scale split evenly, keeps both sides of the point.
            return sge.DataType(
                this=typecode.DECIMAL,
                expressions=[
                    sge.DataTypeParam(this=sge.convert(38)),
                    sge.DataTypeParam(this=sge.convert(18)),
                ],
            )
        return super()._from_ibis_Decimal(dtype)

    # Redshift has no unsigned integer types, so each widens to the smallest
    # signed type that holds its whole range -- the same ladder TrinoType uses
    # below, with one deliberate difference: UInt64 gets
    # ``DECIMAL(20, 0)`` rather than Trino's ``DECIMAL(19, 0)``, because 19
    # digits cannot represent 18446744073709551615. Measured: the 20-digit
    # maximum round-trips.
    @classmethod
    def _from_ibis_UInt64(cls, dtype: dt.UInt64) -> sge.DataType:
        return sge.DataType(
            this=typecode.DECIMAL,
            expressions=[
                sge.DataTypeParam(this=sge.convert(20)),
                sge.DataTypeParam(this=sge.convert(0)),
            ],
        )

    @classmethod
    def _from_ibis_UInt32(cls, dtype: dt.UInt32) -> sge.DataType:
        return sge.DataType(this=typecode.BIGINT)

    @classmethod
    def _from_ibis_UInt16(cls, dtype: dt.UInt16) -> sge.DataType:
        return sge.DataType(this=typecode.INT)

    @classmethod
    def _from_ibis_UInt8(cls, dtype: dt.UInt8) -> sge.DataType:
        return sge.DataType(this=typecode.SMALLINT)

    # Nested types raise rather than render. Redshift's SUPER would take the
    # DDL -- measured, ``CREATE TABLE (c SUPER)`` is accepted -- but it is not
    # a fix: the psycopg ingest binds ``batch.to_pydict()`` values directly,
    # and a bound Python list is rejected with
    # ``DatatypeMismatch: column "c" is of type super but expression is of
    # type smallint[]``. SUPER only accepts a JSON *string*, so making these
    # work means serialising in the ingest path, not spelling a type here.
    # Emitting SUPER would move the failure from CREATE to INSERT and make it
    # harder to read; raising names the column and the reason up front. Same
    # shape as SQLiteType below.
    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> NoReturn:
        raise com.UnsupportedBackendType(
            "Redshift has no array type; SUPER would accept the DDL but not "
            "the bound value. Flatten the column or serialise it to a string "
            "before ingest."
        )

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> NoReturn:
        raise com.UnsupportedBackendType(
            "Redshift has no map type; SUPER would accept the DDL but not "
            "the bound value. Serialise the column to a string before ingest."
        )

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> NoReturn:
        raise com.UnsupportedBackendType(
            "Redshift has no struct type; SUPER would accept the DDL but not "
            "the bound value. Unpack the fields into columns, or serialise "
            "the column to a string before ingest."
        )

    # --- the read direction: what a catalog row or a result description means.
    #
    # ``PostgresType.from_string`` has three behaviours this backend cannot
    # live with, shared by *both* introspection paths -- the ``svv_all_columns``
    # catalog read and the ``cursor.description`` probe -- which is why the
    # repair lives in the mapper rather than in either caller:
    #
    # 1. An unparsable type string falls back to ``dt.unknown`` **and drops the
    #    ``nullable=`` argument on the way** (``SqlglotType.from_string``), so a
    #    ``SUPER NOT NULL`` column comes back with the wrong type *and* the
    #    wrong nullability, and nothing says so.
    # 2. ``geometry`` and ``geography`` parse cleanly into ibis ``GeoSpatial``
    #    types. That is worse than ``unknown``: a geo operation on such a column
    #    compiles to a PostGIS call Redshift does not implement -- a server-side
    #    error on SQL that looked fine.
    # 3. A handful of OIDs (``oid``, ``regclass``, ``regproc`` and friends)
    #    make the upstream mapper raise a bare
    #    ``AttributeError: 'str' object has no attribute 'name'`` from inside
    #    ``to_ibis``, which names neither the column nor the type.
    #
    # So a type this backend cannot map raises ``UnsupportedBackendType``
    # rather than degrading to a schema that looks fine and is wrong; the
    # backend catches it and binds the column as ``dt.NamedUnknown``.

    # Redshift-only type names with no xorq equivalent. ``VARBYTE`` is not
    # one: it is variable-length binary data, and maps to ``dt.Binary`` through
    # ``_TYPE_ALIASES`` below.
    #
    # The two interval column types cannot be *read* as ibis intervals: a live
    # result description carries them as OIDs 1188/1190, which psycopg has no
    # loader for, so each value arrives as Redshift's text rendering
    # (``'1 mon'``). ``svv_columns`` spells them ``intervaly2m`` and
    # ``intervald2s`` (measured), which sqlglot does not parse; the DDL
    # spellings are listed too because they *do* parse, into intervals, and
    # ``svv_all_columns``' spelling for a permanent table is unmeasured.
    _REDSHIFT_ONLY_TYPES = frozenset(
        {
            "super",
            "hllsketch",
            "geometry",
            "geography",
            "intervaly2m",
            "intervald2s",
            "interval year to month",
            "interval day to second",
        }
    )

    # Spellings Redshift reports that sqlglot's postgres dialect does not
    # parse. ``bpchar`` is not exotic: it is what PostgreSQL -- and so
    # psycopg's OID registry, at OID 1042 -- calls every ``CHAR(n)`` column, so
    # without this entry the *query* path types every ``CHAR`` column
    # ``unknown`` while the *catalog* path (which sees ``character``) types the
    # same column ``string``.
    #
    # ``VARBYTE`` has two spellings and sqlglot's postgres dialect parses
    # neither: ``varbyte`` is the DDL keyword a user writes, and ``binary
    # varying`` is what ``svv_all_columns`` reports for a ``VARBYTE(16)``
    # column, measured on a live warehouse (2026-09-24) -- the view definition
    # rewrites it. Both are sent to ``varbinary``, which the inherited mapper
    # maps to ``dt.Binary``.
    #
    # ``int8`` and ``float`` are spellings sqlglot *does* parse, but not as
    # Redshift means them on every supported version: at 23.6.3 ``int8`` is an
    # 8-bit integer and ``float`` a 32-bit one, where Redshift's are ``BIGINT``
    # and ``DOUBLE PRECISION``. ``int8`` is what psycopg names OID 20, so without
    # this every ``BIGINT`` through ``con.sql`` -- ``COUNT(*)`` included --
    # bound as ``int8`` there. ``int8`` is the only name in psycopg's registry
    # whose mapping differs between 23.6.3 and 28.6.0; ``float`` is not in the
    # registry, and is aliased because Redshift documents it as a synonym.
    _TYPE_ALIASES = {
        "bpchar": "character",
        '"char"': "character",
        "varbyte": "varbinary",
        "binary varying": "varbinary",
        "int8": "bigint",
        "float": "double precision",
    }

    @staticmethod
    def unmappable_part(dtype: dt.DataType) -> dt.DataType | None:
        """The first component of ``dtype`` this backend cannot emit SQL for.

        Checking only the top-level type is not enough, and the gap is
        reachable: ``bpchar[]`` is a real spelling (psycopg names OID 1014
        exactly that, and ``svv_all_columns`` shows ``"char"[]``/``integer[]``
        for ``pg_catalog`` relations), and it maps to
        ``Array(value_type=Unknown)`` -- an ``Unknown`` the top-level check
        walks straight past.

        ``GeoSpatial`` is rejected alongside ``Unknown`` for reason 2 above,
        and doing it structurally rather than by name also
        catches ``point``/``line``/``polygon``, which reach a geo type through
        ``PostgresType.unknown_type_strings`` and so never touch the name list.
        """
        if isinstance(dtype, (dt.Unknown, dt.GeoSpatial)):
            return dtype
        parts = ()
        if isinstance(dtype, dt.Array):
            parts = (dtype.value_type,)
        elif isinstance(dtype, dt.Map):
            parts = (dtype.key_type, dtype.value_type)
        elif isinstance(dtype, dt.Struct):
            parts = tuple(dtype.types)
        for part in parts:
            if (found := RedshiftType.unmappable_part(part)) is not None:
                return found
        return None

    @classmethod
    def from_string(cls, text: str, nullable: bool | None = None) -> dt.DataType:
        base, _, _ = (text or "").strip().partition("(")
        # Strip any array suffix before the alias lookup: the aliases are keyed
        # on the element spelling, and ``bpchar[]`` must reach the ``bpchar``
        # entry rather than missing it and degrading to an unknown element.
        element = base.strip().rstrip("[]").strip()
        lowered = element.lower()

        if lowered in cls._REDSHIFT_ONLY_TYPES:
            raise com.UnsupportedBackendType(
                f"redshift type {base.strip()!r} has no xorq equivalent; it is a "
                f"Redshift-specific type this backend cannot map"
            )

        if (alias := cls._TYPE_ALIASES.get(lowered)) is not None:
            text = text.replace(element, alias, 1)

        try:
            dtype = super().from_string(text, nullable=nullable)
        except (AttributeError, TypeError, ValueError, ValidationError) as e:
            # The upstream mapper's own failures, re-raised as something that
            # names the type it choked on, so the column binds as unknown
            # rather than failing its whole table. The ``AttributeError`` is
            # ``oid``'s; the rest are a type whose modifier the dtype rejects
            # -- ``interval(6)``, psycopg's name for an interval with a
            # precision, and ``numeric(0,0)`` or ``timestamp(10)``.
            raise com.UnsupportedBackendType(
                f"redshift type {text!r} could not be mapped by the postgres "
                f"type mapper"
            ) from e

        if (bad := cls.unmappable_part(dtype)) is not None:
            raise com.UnsupportedBackendType(
                f"redshift type {text!r} has no xorq equivalent (resolved to "
                f"{bad!r}); mapping it would hand back a schema that looks fine "
                f"and is wrong"
            )

        # ``unknown_type_strings`` hits and the ``dt.unknown`` fallback both
        # return a dtype built with the mapper's *default* nullability, ignoring
        # the argument. Nothing above can reach the fallback any more, but the
        # copy is cheap and makes the postcondition unconditional.
        if nullable is not None and dtype.nullable != nullable:
            dtype = dtype.copy(nullable=nullable)
        return dtype

    # PostgreSQL types Redshift does not have, which the inherited mapper
    # spells verbatim. Refused for the same reason as the nested types: the
    # alternative is a CREATE or a CAST the warehouse rejects, naming neither
    # the column nor a way out.
    @classmethod
    def _from_ibis_UUID(cls, dtype: dt.UUID) -> NoReturn:
        raise com.UnsupportedBackendType(
            "Redshift has no uuid type. Cast the column to a string first."
        )

    @classmethod
    def _from_ibis_INET(cls, dtype: dt.INET) -> NoReturn:
        raise com.UnsupportedBackendType(
            "Redshift has no inet type. Cast the column to a string first."
        )

    # A column the read side could not map binds as ``Unknown`` so the rest
    # of its table stays usable; emitting DDL for it must still fail. Without
    # this the base falls through to ``_to_sqlglot_types[type(dtype)]`` and
    # raises a bare ``KeyError: <class Unknown>`` naming neither the type nor
    # why. ``raw_type`` is read defensively: only an ``Unknown`` subclass
    # that recorded the warehouse's spelling carries it.
    @classmethod
    def _from_ibis_Unknown(cls, dtype: dt.Unknown) -> NoReturn:
        raw_type = getattr(dtype, "raw_type", None)
        source = f"redshift type {raw_type!r}" if raw_type else "an unknown type"
        raise com.UnsupportedBackendType(
            f"cannot emit a Redshift type for a column of {source}: "
            "it has no xorq equivalent. Drop or cast the column first."
        )


class RisingWaveType(PostgresType):
    dialect = "risingwave"

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        if dtype.timezone is not None:
            return sge.DataType(this=typecode.TIMESTAMPTZ)
        return sge.DataType(this=typecode.TIMESTAMP)

    @classmethod
    def _from_ibis_Decimal(cls, dtype: dt.Decimal) -> sge.DataType:
        return sge.DataType(this=typecode.DECIMAL)

    @classmethod
    def _from_ibis_UUID(cls, dtype: dt.UUID) -> sge.DataType:
        return sge.DataType(this=typecode.VARCHAR)


class DataFusionType(PostgresType):
    dialect = "datafusion"
    unknown_type_strings = {
        "utf8": dt.string,
        "float64": dt.float64,
    }


class MySQLType(SqlglotType):
    dialect = "mysql"
    # these are mysql's defaults, see
    # https://dev.mysql.com/doc/refman/8.0/en/fixed-point-types.html
    default_decimal_precision = 10
    default_decimal_scale = 0

    unknown_type_strings = FrozenDict(
        {
            "year(4)": dt.int8,
            "inet6": dt.inet,
        }
    )

    @classmethod
    def _from_sqlglot_BIT(cls, nbits: sge.DataTypeParam) -> dt.Integer:
        nbits = int(nbits.this.this)
        if nbits > 32:
            return dt.Int64(nullable=cls.default_nullable)
        elif nbits > 16:
            return dt.Int32(nullable=cls.default_nullable)
        elif nbits > 8:
            return dt.Int16(nullable=cls.default_nullable)
        else:
            return dt.Int8(nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_DATETIME(cls, scale=None) -> dt.Timestamp:
        if scale is not None:
            scale = int(scale.this.this)
        return dt.Timestamp(
            # scale of zero means "no scale", which differs from the SQL
            # standard
            #
            # see
            # https://dev.mysql.com/doc/refman/8.4/en/fractional-seconds.html
            # for details
            scale=scale or None,
            nullable=cls.default_nullable,
        )

    @classmethod
    def _from_sqlglot_TIMESTAMP(cls) -> dt.Timestamp:
        return dt.Timestamp(timezone="UTC", nullable=cls.default_nullable)

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        return sge.DataType(this=typecode.TEXT)


class DuckDBType(SqlglotType):
    dialect = "duckdb"
    default_decimal_precision = 18
    default_decimal_scale = 3
    default_interval_precision = "us"

    unknown_type_strings = FrozenDict({"wkb_blob": dt.binary})

    @classmethod
    def _from_sqlglot_TIMESTAMP(cls) -> dt.Timestamp:
        return dt.Timestamp(scale=6, nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMPTZ(cls) -> dt.Timestamp:
        return dt.Timestamp(scale=6, timezone="UTC", nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP_S(cls) -> dt.Timestamp:
        return dt.Timestamp(scale=0, nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP_MS(cls) -> dt.Timestamp:
        return dt.Timestamp(scale=3, nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP_NS(cls) -> dt.Timestamp:
        return dt.Timestamp(scale=9, nullable=cls.default_nullable)

    @classmethod
    def _from_ibis_GeoSpatial(cls, dtype: dt.GeoSpatial):
        if dtype.geotype != "geometry":
            raise TypeError(
                "DuckDB only supports geometry types; geography types are not supported"
            )
        return sge.DataType(this=typecode.GEOMETRY)


class TrinoType(SqlglotType):
    dialect = "trino"
    default_decimal_precision = 18
    default_decimal_scale = 3
    default_temporal_scale = 3

    unknown_type_strings = FrozenDict(
        {
            "interval year to month": dt.Interval("M"),
            "interval day to second": dt.Interval("ms"),
        }
    )

    @classmethod
    def _from_ibis_Interval(cls, dtype: dt.Interval) -> sge.DataType:
        assert dtype.unit is not None, "interval unit cannot be None"
        if (short := dtype.unit.short) in ("Y", "Q", "M"):
            return sge.DataType(
                this=typecode.INTERVAL,
                expressions=[
                    sge.IntervalSpan(
                        this=sge.Var(this="YEAR"), expression=sge.Var(this="MONTH")
                    )
                ],
            )
        elif short in ("D", "h", "m", "s", "ms", "us", "ns"):
            return sge.DataType(
                this=typecode.INTERVAL,
                expressions=[
                    sge.IntervalSpan(
                        this=sge.Var(this="DAY"), expression=sge.Var(this="SECOND")
                    )
                ],
            )
        else:
            raise NotImplementedError(
                f"Trino does not support {dtype.unit.name} intervals"
            )

    @classmethod
    def _from_sqlglot_UBIGINT(cls):
        return dt.Decimal(precision=19, scale=0, nullable=cls.default_nullable)

    @classmethod
    def _from_ibis_UInt64(cls, dtype):
        return sge.DataType(
            this=typecode.DECIMAL,
            expressions=[
                sge.DataTypeParam(this=sge.convert(19)),
                sge.DataTypeParam(this=sge.convert(0)),
            ],
        )

    @classmethod
    def _from_sqlglot_UINT(cls):
        return dt.Int64(nullable=cls.default_nullable)

    @classmethod
    def _from_ibis_UInt32(cls, dtype):
        return sge.DataType(this=typecode.BIGINT)

    @classmethod
    def _from_sqlglot_USMALLINT(cls):
        return dt.Int32(nullable=cls.default_nullable)

    @classmethod
    def _from_ibis_UInt16(cls, dtype):
        return sge.DataType(this=typecode.INT)

    @classmethod
    def _from_sqlglot_UTINYINT(cls):
        return dt.Int16(nullable=cls.default_nullable)

    @classmethod
    def _from_ibis_UInt8(cls, dtype):
        return sge.DataType(this=typecode.SMALLINT)


class DruidType(SqlglotType):
    # druid doesn't have a sophisticated type system and hive is close enough
    dialect = "hive"
    unknown_type_strings = FrozenDict({"complex<json>": dt.json})


class OracleType(SqlglotType):
    dialect = "oracle"

    default_decimal_precision = 38
    default_decimal_scale = 9

    default_temporal_scale = 9

    unknown_type_strings = FrozenDict({"raw": dt.binary})

    @classmethod
    def _from_sqlglot_FLOAT(cls) -> dt.Float64:
        return dt.Float64(nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_DECIMAL(cls, precision=None, scale=None) -> dt.Decimal:
        if scale is None or int(scale.this.this) == 0:
            return dt.Int64(nullable=cls.default_nullable)
        else:
            return super()._from_sqlglot_DECIMAL(precision, scale)

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        nullable = " NOT NULL" if not dtype.nullable else ""
        return "VARCHAR2(4000)" + nullable


class SnowflakeType(SqlglotType):
    dialect = "snowflake"

    default_decimal_precision = 38
    default_decimal_scale = 9

    default_temporal_scale = 9

    @classmethod
    def _from_sqlglot_FLOAT(cls) -> dt.Float64:
        return dt.Float64(nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_DECIMAL(cls, precision=None, scale=None) -> dt.Decimal:
        if scale is None or int(scale.this.this) == 0:
            return dt.Int64(nullable=cls.default_nullable)
        else:
            return super()._from_sqlglot_DECIMAL(precision, scale)

    @classmethod
    def _from_sqlglot_ARRAY(cls, value_type=None) -> dt.Array:
        assert value_type is None
        return dt.Array(dt.json, nullable=cls.default_nullable)

    @classmethod
    def _from_ibis_JSON(cls, dtype: dt.JSON) -> sge.DataType:
        return sge.DataType(this=sge.DataType.Type.VARIANT)

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> sge.DataType:
        return sge.DataType(this=sge.DataType.Type.ARRAY, nested=True)

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        return sge.DataType(this=sge.DataType.Type.OBJECT, nested=True)

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> sge.DataType:
        return sge.DataType(this=sge.DataType.Type.OBJECT, nested=True)


class SQLiteType(SqlglotType):
    dialect = "sqlite"

    @classmethod
    def _from_sqlglot_INT(cls) -> dt.Int64:
        return dt.Int64(nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_FLOAT(cls) -> dt.Float64:
        return dt.Float64(nullable=cls.default_nullable)

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> NoReturn:
        raise com.UnsupportedBackendType("Array types aren't supported in SQLite")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> NoReturn:
        raise com.UnsupportedBackendType("Map types aren't supported in SQLite")

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> sge.DataType:
        raise com.UnsupportedBackendType("Struct types aren't supported in SQLite")


class ImpalaType(SqlglotType):
    dialect = "impala"

    default_decimal_precision = 9
    default_decimal_scale = 0

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> NoReturn:
        raise com.UnsupportedBackendType("Array types aren't supported in Impala")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> NoReturn:
        raise com.UnsupportedBackendType("Map types aren't supported in Impala")

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> sge.DataType:
        raise com.UnsupportedBackendType("Struct types aren't supported in Impala")


class PySparkType(SqlglotType):
    dialect = "spark"

    default_decimal_precision = 38
    default_decimal_scale = 18


class BigQueryType(SqlglotType):
    dialect = "bigquery"

    default_decimal_precision = 38
    default_decimal_scale = 9

    @classmethod
    def _from_sqlglot_NUMERIC(cls) -> dt.Decimal:
        return dt.Decimal(
            cls.default_decimal_precision,
            cls.default_decimal_scale,
            nullable=cls.default_nullable,
        )

    @classmethod
    def _from_sqlglot_BIGNUMERIC(cls) -> dt.Decimal:
        return dt.Decimal(76, 38, nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_DATETIME(cls) -> dt.Timestamp:
        return dt.Timestamp(timezone=None, nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP(cls) -> dt.Timestamp:
        return dt.Timestamp(timezone=None, nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMPTZ(cls) -> dt.Timestamp:
        return dt.Timestamp(timezone="UTC", nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_GEOGRAPHY(
        cls, arg: sge.DataTypeParam | None = None, srid: sge.DataTypeParam | None = None
    ) -> dt.GeoSpatial:
        return dt.GeoSpatial(
            geotype="geography", srid=4326, nullable=cls.default_nullable
        )

    @classmethod
    def _from_sqlglot_TINYINT(cls) -> dt.Int64:
        return dt.Int64(nullable=cls.default_nullable)

    _from_sqlglot_UINT = _from_sqlglot_USMALLINT = _from_sqlglot_UTINYINT = (
        _from_sqlglot_INT
    ) = _from_sqlglot_SMALLINT = _from_sqlglot_TINYINT

    @classmethod
    def _from_sqlglot_UBIGINT(cls) -> NoReturn:
        raise com.UnsupportedBackendType(
            "Unsigned BIGINT isn't representable in BigQuery INT64"
        )

    @classmethod
    def _from_sqlglot_FLOAT(cls) -> dt.Float64:
        return dt.Float64(nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_MAP(cls) -> NoReturn:
        raise com.UnsupportedBackendType("Maps are not supported in BigQuery")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> NoReturn:
        raise com.UnsupportedBackendType("Maps are not supported in BigQuery")

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        if dtype.timezone is None:
            return sge.DataType(this=sge.DataType.Type.DATETIME)
        elif dtype.timezone == "UTC":
            return sge.DataType(this=sge.DataType.Type.TIMESTAMPTZ)
        else:
            raise com.UnsupportedBackendType(
                "BigQuery does not support timestamps with timezones other than 'UTC'"
            )

    @classmethod
    def _from_ibis_Decimal(cls, dtype: dt.Decimal) -> sge.DataType:
        precision = dtype.precision
        scale = dtype.scale
        if (precision, scale) == (76, 38):
            return sge.DataType(this=sge.DataType.Type.BIGDECIMAL)
        elif (precision, scale) in ((38, 9), (None, None)):
            return sge.DataType(this=sge.DataType.Type.DECIMAL)
        else:
            raise com.UnsupportedBackendType(
                "BigQuery only supports decimal types with precision of 38 and "
                f"scale of 9 (NUMERIC) or precision of 76 and scale of 38 (BIGNUMERIC). "
                f"Current precision: {dtype.precision}. Current scale: {dtype.scale}"
            )

    @classmethod
    def _from_ibis_UInt64(cls, dtype: dt.UInt64) -> NoReturn:
        raise com.UnsupportedBackendType(
            f"Conversion from {dtype} to BigQuery integer type (Int64) is lossy"
        )

    @classmethod
    def _from_ibis_UInt32(cls, dtype: dt.UInt32) -> sge.DataType:
        return sge.DataType(this=sge.DataType.Type.BIGINT)

    _from_ibis_UInt8 = _from_ibis_UInt16 = _from_ibis_UInt32

    @classmethod
    def _from_ibis_GeoSpatial(cls, dtype: dt.GeoSpatial) -> sge.DataType:
        if (dtype.geotype, dtype.srid) == ("geography", 4326):
            return sge.DataType(this=sge.DataType.Type.GEOGRAPHY)
        else:
            raise com.UnsupportedBackendType(
                "BigQuery geography uses points on WGS84 reference ellipsoid."
                f"Current geotype: {dtype.geotype}, Current srid: {dtype.srid}"
            )


class BigQueryUDFType(BigQueryType):
    @classmethod
    def _from_ibis_Int64(cls, dtype: dt.Int64) -> NoReturn:
        raise com.UnsupportedBackendType(
            "int64 is not a supported input or output type in BigQuery UDFs; use float64 instead"
        )


class ExasolType(SqlglotType):
    dialect = "exasol"

    default_temporal_scale = 3

    default_decimal_precision = 18
    default_decimal_scale = 0

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        return sge.DataType(
            this=sge.DataType.Type.VARCHAR,
            expressions=[sge.DataTypeParam(this=sge.convert(2_000_000))],
        )

    @classmethod
    def _from_sqlglot_DECIMAL(
        cls,
        precision: sge.DataTypeParam | None = None,
        scale: sge.DataTypeParam | None = None,
    ) -> dt.Decimal:
        if precision is None:
            precision = cls.default_decimal_precision
        else:
            precision = int(precision.this.this)

        if scale is None:
            scale = cls.default_decimal_scale
        else:
            scale = int(scale.this.this)

        if not scale:
            if 0 < precision <= 3:
                return dt.Int8(nullable=cls.default_nullable)
            elif 3 < precision <= 9:
                return dt.Int16(nullable=cls.default_nullable)
            elif 9 < precision <= 18:
                return dt.Int32(nullable=cls.default_nullable)
            elif 18 < precision <= 36:
                return dt.Int64(nullable=cls.default_nullable)
            else:
                raise com.UnsupportedBackendType(
                    "Decimal precision is too large; Exasol supports precision up to 36."
                )
        return dt.Decimal(precision, scale, nullable=cls.default_nullable)

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> NoReturn:
        raise com.UnsupportedBackendType("Arrays not supported in Exasol")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> NoReturn:
        raise com.UnsupportedBackendType("Maps not supported in Exasol")

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> NoReturn:
        raise com.UnsupportedBackendType("Structs not supported in Exasol")

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        code = typecode.TIMESTAMP if dtype.timezone is None else typecode.TIMESTAMPTZ
        return sge.DataType(this=code)

    @classmethod
    def _from_sqlglot_ARRAY(cls, value_type: sge.DataType) -> NoReturn:
        raise com.UnsupportedBackendType("Arrays not supported in Exasol")

    @classmethod
    def _from_sqlglot_MAP(cls, key: sge.DataType, value: sge.DataType) -> NoReturn:
        raise com.UnsupportedBackendType("Maps not supported in Exasol")

    @classmethod
    def _from_sqlglot_STRUCT(cls, *cols: sge.ColumnDef) -> NoReturn:
        raise com.UnsupportedBackendType("Structs not supported in Exasol")


class MSSQLType(SqlglotType):
    dialect = "mssql"

    unknown_type_strings = FrozenDict(
        {
            "hierarchyid": dt.string,
            # sqlglot 23 parses smalldatetime as DATETIME, losing its scale.
            "smalldatetime": dt.Timestamp(
                scale=0, nullable=SqlglotType.default_nullable
            ),
        }
    )

    # SQL Server 2025 vector(n [, float32 | float16]); float32 is the default
    # base type, float16 is a preview feature.
    _VECTOR_RE = re.compile(
        r"^\s*vector\s*(?:\(\s*\d+\s*(?:,\s*(float32|float16)\s*)?\))?\s*$",
        re.IGNORECASE,
    )

    @classmethod
    def from_string(cls, text: str, nullable: bool | None = None) -> dt.DataType:
        # sqlglot 23 cannot parse vector(n) and sqlglot 28 cannot parse
        # vector(n, float16), so match it before sqlglot sees it.
        #
        # Type names as the catalog spells them map here: TYPE_NAME on
        # sys.columns gives 'json' and 'vector', and a vector's max_length is
        # 8 + 4 * dimensions (measured on 2025-CU11). A result set described
        # by sp_describe_first_result_set, or read by a driver without the
        # JSONSUPPORT / vector TDS extensions, reports both as varchar(max)
        # (Latin1_General_100_BIN2_UTF8) and reads as a string; the reader
        # has to parse those back (vector arrives as JSON array text, e.g.
        # '[1.0000000e+000,2.5000000e+000]').
        if (match := cls._VECTOR_RE.match(text)) is not None:
            value_type = dt.float16 if match.group(1) == "float16" else dt.float32
            return dt.Array(
                value_type,
                nullable=cls.default_nullable if nullable is None else nullable,
            )
        dtype = super().from_string(text, nullable=nullable)
        if nullable is not None and dtype.nullable != nullable:
            # unknown_type_strings hits return their stored nullability
            dtype = dtype.copy(nullable=nullable)
        return dtype

    @classmethod
    def _from_sqlglot_VECTOR(cls, *_) -> dt.Array:
        return dt.Array(dt.float32, nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_JSON(cls) -> dt.JSON:
        # SQL Server 2025's native json type.
        return dt.JSON(nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_BIT(cls):
        return dt.Boolean(nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_IMAGE(cls):
        return dt.Binary(nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_DATETIME(cls, n=None):
        return dt.Timestamp(
            scale=n if n is None else int(n.this.this), nullable=cls.default_nullable
        )

    @classmethod
    def _from_sqlglot_DATETIME2(cls, n=None):
        # sqlglot 28 parses datetime2 and smalldatetime as their own type
        # codes; sqlglot 23 parsed both as DATETIME.
        return cls._from_sqlglot_DATETIME(n)

    @classmethod
    def _from_sqlglot_SMALLDATETIME(cls):
        # Minute precision; whole seconds are the nearest ibis scale.
        return dt.Timestamp(scale=0, nullable=cls.default_nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP(cls):
        return dt.Binary(nullable=False)

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        return sge.DataType(
            this=typecode.VARCHAR,
            expressions=[sge.DataTypeParam(this=sge.Var(this="max"))],
        )

    @classmethod
    def _from_ibis_UUID(cls, dtype: dt.UUID) -> sge.DataType:
        # Parsed rather than named: sqlglot 28 dropped Type.UNIQUEIDENTIFIER
        # for Type.UUID, which sqlglot 23's T-SQL generator prints as UUID.
        return sge.DataType.build("uniqueidentifier", dialect="tsql")

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.String) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support arrays")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.String) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support ")

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.String) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support structs")

    @classmethod
    def _from_sqlglot_ARRAY(cls) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support arrays")

    @classmethod
    def _from_sqlglot_MAP(cls) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support map")

    @classmethod
    def _from_sqlglot_STRUCT(cls) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support structs")


class ClickHouseType(SqlglotType):
    dialect = "clickhouse"
    default_decimal_precision = None
    default_decimal_scale = None
    default_nullable = False

    unknown_type_strings = FrozenDict(
        {
            "ipv4": dt.INET(nullable=default_nullable),
            "ipv6": dt.INET(nullable=default_nullable),
            "object('json')": dt.JSON(nullable=default_nullable),
            "array(null)": dt.Array(dt.null, nullable=default_nullable),
            "array(nothing)": dt.Array(dt.null, nullable=default_nullable),
        }
    )

    @classmethod
    def from_ibis(cls, dtype: dt.DataType) -> sge.DataType:
        typ = super().from_ibis(dtype)

        if typ.this == typecode.NULLABLE:
            return typ

        # nested types cannot be nullable in clickhouse
        typ.args["nullable"] = False
        if dtype.nullable and not (
            dtype.is_map() or dtype.is_array() or dtype.is_struct()
        ):
            return sge.DataType(this=typecode.NULLABLE, expressions=[typ])
        else:
            return typ

    @classmethod
    def _from_sqlglot_NULLABLE(cls, inner_type: sge.DataType) -> dt.DataType:
        return cls.to_ibis(inner_type, nullable=True)

    @classmethod
    def _from_sqlglot_DATETIME(
        cls, timezone: sge.DataTypeParam | None = None
    ) -> dt.Timestamp:
        return dt.Timestamp(
            scale=0,
            timezone=None if timezone is None else timezone.this.this,
            nullable=cls.default_nullable,
        )

    @classmethod
    def _from_sqlglot_DATETIME64(
        cls,
        scale: sge.DataTypeSize | None = None,
        timezone: sge.Literal | None = None,
    ) -> dt.Timestamp:
        return dt.Timestamp(
            timezone=None if timezone is None else timezone.this.this,
            scale=int(scale.this.this),
            nullable=cls.default_nullable,
        )

    @classmethod
    def _from_sqlglot_LOWCARDINALITY(cls, inner_type: sge.DataType) -> dt.DataType:
        return cls.to_ibis(inner_type)

    @classmethod
    def _from_sqlglot_NESTED(cls, *fields: sge.DataType) -> dt.Struct:
        fields = {
            field.name: dt.Array(
                cls.to_ibis(field.args["kind"]), nullable=cls.default_nullable
            )
            for field in fields
        }
        return dt.Struct(fields, nullable=cls.default_nullable)

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        if dtype.timezone is None:
            timezone = None
        else:
            timezone = sge.DataTypeParam(this=sge.Literal.string(dtype.timezone))

        if dtype.scale is None:
            return sge.DataType(this=typecode.DATETIME, expressions=[timezone])
        else:
            scale = sge.DataTypeParam(this=sge.Literal.number(dtype.scale))
            return sge.DataType(this=typecode.DATETIME64, expressions=[scale, timezone])

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        # key cannot be nullable in clickhouse
        key_type = cls.from_ibis(dtype.key_type.copy(nullable=False))
        value_type = cls.from_ibis(dtype.value_type)
        return sge.DataType(
            this=typecode.MAP, expressions=[key_type, value_type], nested=True
        )


class FlinkType(SqlglotType):
    dialect = "flink"
    default_decimal_precision = 38
    default_decimal_scale = 18

    @classmethod
    def _from_ibis_Binary(cls, dtype: dt.Binary) -> sge.DataType:
        return sge.DataType(this=sge.DataType.Type.VARBINARY)

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        # key cannot be nullable in clickhouse
        key_type = cls.from_ibis(dtype.key_type.copy(nullable=False))
        value_type = cls.from_ibis(dtype.value_type)
        return sge.DataType(
            this=typecode.MAP,
            expressions=[
                sge.Var(this=key_type.sql(cls.dialect) + " NOT NULL"),
                value_type,
            ],
            nested=True,
        )


class DatabricksType(SqlglotType):
    dialect = "databricks"

    @classmethod
    def _from_ibis_JSON(cls, dtype: dt.JSON) -> sge.DataType:
        return sge.DataType(this=typecode.VARIANT)

    @classmethod
    def _from_sqlglot_VARIANT(cls) -> dt.DataType:
        return dt.JSON()

    _from_sqlglot_JSON = _from_sqlglot_VARIANT


TYPE_MAPPERS = {
    mapper.dialect: mapper
    for mapper in set(get_subclasses(SqlglotType)) - {SqlglotType, BigQueryUDFType}
}
