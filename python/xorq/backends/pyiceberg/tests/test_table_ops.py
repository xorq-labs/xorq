import pyarrow as pa
import pytest
from pyiceberg.catalog import load_catalog
from pyiceberg.io.pyarrow import UnsupportedPyArrowTypeException
from pyiceberg.transforms import IdentityTransform

import xorq.api as xo
import xorq.backends.pyiceberg as pyiceberg_backend
from xorq.backends.pyiceberg.tests.conftest import QUOTES_TABLE_NAME
from xorq.caching import ParquetCache
from xorq.vendor.ibis import Schema


def test_create_table_from_expr(iceberg_con, quotes_table):
    t = quotes_table.select("timestamp", "bid", "ask").limit(10).as_table()

    actual_t = iceberg_con.create_table("selected_quotes", t)

    assert not actual_t.execute().empty


def test_pandas_index_is_not_a_column(fresh_con: pyiceberg_backend.Backend) -> None:
    df = pa.table({"k": [1, 2], "v": [3, 4]}).to_pandas()
    filtered = df[df.v > 3]

    t = fresh_con.create_table("t", filtered)
    fresh_con.insert("t", filtered)
    fresh_con.upsert("t", filtered.assign(v=5), join_cols=["k"])

    assert t.schema().names == ("k", "v")
    assert t.execute().to_dict("list") == {"k": [2, 2], "v": [5, 5]}


def identity(val):
    return val


def execute(val):
    val = val.execute()
    val["timestamp"] = val["timestamp"].astype("datetime64[us]")
    return val


@pytest.mark.parametrize(
    "fun",
    [
        pytest.param(execute, id="pandas"),
        pytest.param(identity, id="xorq"),
    ],
)
def test_append(iceberg_con, trades_df, fun):
    table_name = "trades"

    t = iceberg_con.create_table(table_name, trades_df, overwrite=True)
    assert table_name in iceberg_con.list_tables()
    expected = t.execute()

    iceberg_con.insert(table_name, fun(t))
    actual = t.execute()
    assert len(actual) == len(expected) * 2


@pytest.mark.parametrize(
    "fun",
    [
        pytest.param(execute, id="pandas"),
        pytest.param(identity, id="xorq"),
    ],
)
def test_insert_overwrite(iceberg_con, trades_df, fun):
    table_name = "trades_overwrite"

    t = iceberg_con.create_table(table_name, trades_df, overwrite=True)
    assert table_name in iceberg_con.list_tables()
    expected = t.execute()

    # overwrite with a differently-shaped, differently-valued dataset so the
    # test fails on a silent no-op (data unchanged) as well as on a double-append
    new_df = trades_df.head(5).assign(price=trades_df["price"].head(5) + 1000)
    src_name = "trades_overwrite_src"
    new_t = iceberg_con.create_table(src_name, new_df, overwrite=True)

    iceberg_con.insert(table_name, fun(new_t), mode="overwrite")
    actual = t.execute().sort_values("timestamp").reset_index(drop=True)

    assert len(actual) == len(new_df)
    assert len(actual) != len(expected)
    # every price reflects the +1000 offset → data was actually replaced
    assert (actual["price"] > 1000).all()


def test_insert_overwrite_atomic_on_schema_mismatch(iceberg_con, trades_df):
    # a failed overwrite (schema mismatch) must abort the whole delete+append
    # transaction, leaving the original data intact rather than truncated
    table_name = "trades_overwrite_atomic"

    t = iceberg_con.create_table(table_name, trades_df, overwrite=True)
    expected = t.execute()

    bad_df = trades_df.assign(extra=1)
    with pytest.raises(ValueError):
        iceberg_con.insert(table_name, bad_df, mode="overwrite")

    actual = t.execute()
    assert len(actual) == len(expected)


def test_create_empty_raises(iceberg_con):
    with pytest.raises(NotImplementedError):
        schema = Schema.from_pyarrow(
            pa.schema(
                [
                    pa.field("question", pa.string()),
                    pa.field("product_description", pa.string()),
                    pa.field("image_url", pa.string()),
                    pa.field("label", pa.uint8(), nullable=True),
                ]
            )
        )
        iceberg_con.create_table("empty", schema=schema)


def test_create_temp_table_raises(fresh_con: pyiceberg_backend.Backend) -> None:
    with pytest.raises(NotImplementedError, match="temporary"):
        fresh_con.create_table("tmp", pa.table({"a": [1]}), temp=True)

    assert "tmp" not in fresh_con.list_tables()


def test_create_table_casts_obj_to_schema(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    schema = xo.schema({"a": "int32"})

    t = fresh_con.create_table("v", pa.table({"a": [1]}), schema=schema)

    assert t.schema() == schema
    assert t.execute()["a"].tolist() == [1]


def test_create_table_accepts_schema_mapping(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    t = fresh_con.create_table("v", pa.table({"a": [1]}), schema={"a": "int32"})

    assert t.schema() == xo.schema({"a": "int32"})


def test_create_table_schema_mismatch_raises(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    with pytest.raises(ValueError, match="field names"):
        fresh_con.create_table(
            "v", pa.table({"a": [1]}), schema=xo.schema({"b": "string"})
        )

    assert "v" not in fresh_con.list_tables()


def test_create_table_without_obj_or_schema_raises(fresh_con):
    with pytest.raises(ValueError, match="requires obj"):
        fresh_con.create_table("u")


def test_create_table_overwrite_without_obj_keeps_table(fresh_con):
    fresh_con.create_table("u", pa.table({"a": [1, 2]}))

    with pytest.raises(ValueError, match="requires obj"):
        fresh_con.create_table("u", overwrite=True)

    assert fresh_con.table("u").execute()["a"].tolist() == [1, 2]


def test_create_table_overwrite_from_itself(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    t = fresh_con.create_table("u", pa.table({"a": [1, 2]}))

    actual = fresh_con.create_table("u", t.filter(t.a > 1), overwrite=True)

    assert actual.execute()["a"].tolist() == [2]


def test_create_table_overwrite_bad_obj_keeps_table(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    fresh_con.create_table("w", pa.table({"a": [1]}))

    with pytest.raises(TypeError):
        fresh_con.create_table("w", [1, 2], overwrite=True)

    assert fresh_con.table("w").execute()["a"].tolist() == [1]


@pytest.mark.parametrize(
    "method,kwargs",
    [
        pytest.param("insert", {}, id="insert"),
        pytest.param("upsert", {"join_cols": ["k"]}, id="upsert"),
    ],
)
def test_write_bad_data_raises_type_error_and_keeps_table(
    fresh_con: pyiceberg_backend.Backend, method: str, kwargs: dict
) -> None:
    fresh_con.create_table("d", pa.table({"k": [1]}))

    with pytest.raises(TypeError, match="dict"):
        getattr(fresh_con, method)("d", {"k": [2]}, **kwargs)

    assert fresh_con.table("d").execute()["k"].tolist() == [1]


@pytest.mark.parametrize(
    "method,kwargs", [("insert", {}), ("upsert", {"join_cols": ["x"]})]
)
def test_write_from_another_iceberg_table_keeps_values(
    fresh_con: pyiceberg_backend.Backend, method: str, kwargs: dict
) -> None:
    fresh_con.create_table("a", pa.table({"x": [1]}))
    fresh_con.create_table("b", pa.table({"z": [0], "x": [2]}))

    getattr(fresh_con, method)("a", fresh_con.table("b").select("x"), **kwargs)

    assert sorted(fresh_con.table("a").execute()["x"].tolist()) == [1, 2]


def test_create_table_overwrite_unsupported_type_keeps_table(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    fresh_con.create_table("v", pa.table({"a": [1]}))

    with pytest.raises(UnsupportedPyArrowTypeException):
        fresh_con.create_table(
            "v", pa.table({"t": pa.array([0], type=pa.timestamp("ns"))}), overwrite=True
        )

    assert fresh_con.table("v").execute()["a"].tolist() == [1]


def test_create_table_overwrite_changes_schema(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    old = pa.table(
        {
            "a": [1, 2],
            "l": [[1], [2]],
            "m": pa.array([[("k", 1)], []], type=pa.map_(pa.string(), pa.int64())),
        }
    )
    fresh_con.create_table("r", old)
    fresh_con.create_table("r", pa.table({"a": ["x"], "s": [{"f": 1}]}), overwrite=True)
    new = {"c": [1.5]}

    actual = fresh_con.create_table("r", pa.table(new), overwrite=True)

    assert actual.execute().to_dict("list") == new


def test_create_table_overwrite_keeps_old_snapshot(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    fresh_con.create_table("h", pa.table({"a": [1, 2]}))
    before = fresh_con.load_iceberg_table("h")

    fresh_con.create_table("h", pa.table({"b": ["x"]}), overwrite=True)

    after = fresh_con.load_iceberg_table("h")
    old = fresh_con.table("h", snapshot_id=before.current_snapshot().snapshot_id)
    assert after.metadata.table_uuid == before.metadata.table_uuid
    # one catalog commit: exactly one metadata file was superseded
    assert len(after.metadata.metadata_log) == len(before.metadata.metadata_log) + 1
    assert old.execute()["a"].tolist() == [1, 2]
    assert fresh_con.table("h").execute()["b"].tolist() == ["x"]


def test_create_table_overwrite_pinned_unmapped_snapshot_raises(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    # files added by read_record_batches carry no field ids; once the overwrite
    # gives "a" a new id, their old snapshot must fail loudly, not read as nulls
    reader = pa.RecordBatchReader.from_batches(
        pa.schema({"a": pa.int64()}), [pa.record_batch({"a": [1, 2]})]
    )
    fresh_con.read_record_batches(reader, "rb")
    before = fresh_con.load_iceberg_table("rb").current_snapshot().snapshot_id

    fresh_con.create_table("rb", pa.table({"a": [9]}), overwrite=True)

    with pytest.raises(ValueError, match="field-ids"):
        fresh_con.table("rb", snapshot_id=before).execute()
    assert fresh_con.table("rb").execute()["a"].tolist() == [9]


def test_create_table_overwrite_non_nullable_schema(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    schema = xo.schema({"a": "!int64"})
    fresh_con.create_table("nn", pa.table({"a": [1]}), schema=schema)

    actual = fresh_con.create_table(
        "nn", pa.table({"a": [2]}), schema=schema, overwrite=True
    )

    assert actual.schema() == schema
    assert actual.execute()["a"].tolist() == [2]


def test_create_table_overwrite_sorted_table(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    fresh_con.create_table("so", pa.table({"k": [1, 2]}))
    with fresh_con.load_iceberg_table("so").update_sort_order() as order:
        order.asc("k", IdentityTransform())

    actual = fresh_con.create_table("so", pa.table({"x": ["z"]}), overwrite=True)

    assert actual.execute().to_dict("list") == {"x": ["z"]}
    assert fresh_con.load_iceberg_table("so").sort_order().is_unsorted


def test_create_table_overwrite_identifier_fields(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    schema = xo.schema({"k": "!int64"})
    fresh_con.create_table("id", pa.table({"k": [1]}), schema=schema)
    with fresh_con.load_iceberg_table("id").update_schema() as update:
        update.set_identifier_fields("k")

    actual = fresh_con.create_table("id", pa.table({"k": [5]}), overwrite=True)

    assert actual.execute()["k"].tolist() == [5]
    assert not fresh_con.load_iceberg_table("id").schema().identifier_field_ids


@pytest.mark.parametrize("spec_removed", [False, True], ids=["current", "past"])
def test_create_table_overwrite_partitioned_raises_and_keeps_table(
    fresh_con: pyiceberg_backend.Backend, spec_removed: bool
) -> None:
    # xorq never partitions; a table partitioned elsewhere, now or before,
    # is refused before anything is staged
    fresh_con.create_table("p", pa.table({"k": [1, 2]}))
    with fresh_con.load_iceberg_table("p").update_spec() as spec:
        spec.add_identity("k")
    if spec_removed:
        with fresh_con.load_iceberg_table("p").update_spec() as spec:
            spec.remove_field("k")

    with pytest.raises(ValueError, match="partition spec"):
        fresh_con.create_table("p", pa.table({"x": ["z"]}), overwrite=True)

    assert fresh_con.table("p").execute()["k"].tolist() == [1, 2]


def test_create_table_overwrite_unpublished_branch_raises_and_keeps_table(
    fresh_con: pyiceberg_backend.Backend,
) -> None:
    fresh_con.create_table("w", pa.table({"a": [1]}))
    staged = pa.RecordBatchReader.from_batches(
        pa.schema({"a": pa.int64()}), [pa.record_batch({"a": [7]})]
    )
    fresh_con.read_record_batches(staged, "w", mode="append", branch="stg")

    with pytest.raises(ValueError, match=r"unpublished branches \['stg'\]"):
        fresh_con.create_table("w", pa.table({"b": ["x"]}), overwrite=True)

    assert fresh_con.table("w").execute()["a"].tolist() == [1]
    assert "stg" in fresh_con.load_iceberg_table("w").refs()


def test_read_record_batches(iceberg_con, quotes_table):
    table_name = "quotes_records"
    t = iceberg_con.read_record_batches(
        quotes_table.to_pyarrow_batches(), table_name=table_name
    )
    assert table_name in iceberg_con.list_tables()
    assert not t.execute().empty


def test_get_schema(iceberg_con):
    iceberg_con.get_schema(QUOTES_TABLE_NAME)


def test_write_expr_from_another_backend(fresh_con: pyiceberg_backend.Backend) -> None:
    other = xo.connect().create_table("src", pa.table({"k": [1], "v": [2]}))

    t = fresh_con.create_table("x", other)
    fresh_con.insert("x", other)
    fresh_con.upsert("x", other.mutate(v=other.v + 1), join_cols=["k"])

    assert t.execute().to_dict("list") == {"k": [1, 1], "v": [3, 3]}


@pytest.fixture
def con_with_t_in_four_places(fresh_con):
    """``t`` in four places, with a distinct row count in each.

    1 row in the default namespace, 2 in namespace ``other``, 3 in catalog
    ``other``'s default namespace, and 4 in catalog ``other``'s namespace ``other``.
    """
    fresh_con.create_table("t", pa.table({"a": [1]}))
    fresh_con.catalog.create_namespace("other")
    fresh_con.create_table("t", pa.table({"a": [1, 2]}), database="other")
    other_catalog = load_catalog("other", **fresh_con.catalog_params)
    other_catalog.create_namespace(fresh_con.namespace)
    other_catalog.create_table(
        f"{fresh_con.namespace}.t", schema=pa.schema([("a", pa.int64())])
    ).append(pa.table({"a": [1, 2, 3]}))
    other_catalog.create_namespace("other")
    other_catalog.create_table("other.t", schema=pa.schema([("a", pa.int64())])).append(
        pa.table({"a": [1, 2, 3, 4]})
    )
    return fresh_con


# Backend.table names the iceberg catalog ``schema``
@pytest.mark.parametrize(
    "kwargs, rows",
    [
        pytest.param({}, 1, id="default"),
        pytest.param({"database": "other"}, 2, id="database"),
        pytest.param({"schema": "other"}, 3, id="catalog"),
        pytest.param({"schema": "other", "database": "other"}, 4, id="both"),
        pytest.param({"database": (None, "other")}, 2, id="tuple-database"),
        pytest.param({"database": ("other", None)}, 3, id="tuple-catalog"),
        pytest.param({"database": ("other", "other")}, 4, id="tuple-both"),
        pytest.param(
            {"schema": "other", "database": ("other", "other")}, 4, id="tuple-agrees"
        ),
        pytest.param(
            {"schema": "other", "database": (None, "other")}, 4, id="tuple-no-catalog"
        ),
    ],
)
def test_table_reads_database_and_catalog(con_with_t_in_four_places, kwargs, rows):
    con = con_with_t_in_four_places

    assert len(con.table("t", **kwargs).execute()) == rows


def test_table_tuple_database_matches_str(fresh_con):
    fresh_con.create_table("t", pa.table({"a": [1, 2]}))
    con = fresh_con

    df = con.table("t", database=(None, "default")).execute()
    assert df["a"].tolist() == [1, 2]
    assert con.table("t", database=(None, "default")).equals(
        con.table("t", database="default")
    )


def test_table_tuple_catalog_conflicts_with_schema(con_with_t_in_four_places):
    with pytest.raises(ValueError, match="agreeing with schema='default'"):
        con_with_t_in_four_places.table("t", schema="default", database=("other", None))


def test_table_tuple_database_wrong_arity(fresh_con):
    fresh_con.create_table("t", pa.table({"a": [1]}))
    with pytest.raises(ValueError, match=r"\(catalog, database\)"):
        fresh_con.table("t", database=("default",))


def test_cache_key_tracks_table_database(con_with_t_in_four_places, tmp_path):
    con = con_with_t_in_four_places
    expr = con.table("t", database="other").cache(
        ParquetCache.from_kwargs(base_path=tmp_path)
    )
    before = len(expr.execute())
    con.insert("t", pa.table({"a": [3]}), database="other")

    assert (before, len(expr.execute())) == (2, 3)


def test_each_catalog_is_loaded_once(tmp_path, monkeypatch):
    # Records calls to the backend's load_catalog, so it tests how catalogs are
    # built rather than what a read returns. The number of open catalogs (and
    # their SQLAlchemy engines) is not observable through the backend, so this
    # is the only check that a lookup by name does not build a new one.
    loaded = []

    def recording_load_catalog(name, **properties):
        loaded.append(name)
        return load_catalog(name, **properties)

    monkeypatch.setattr(pyiceberg_backend, "load_catalog", recording_load_catalog)
    con = xo.pyiceberg.connect(warehouse_path=str(tmp_path / "warehouse"))
    con.create_table("t", pa.table({"a": [1]}))
    other_catalog = load_catalog("other", **con.catalog_params)
    other_catalog.create_namespace(con.namespace)
    other_catalog.create_table(
        f"{con.namespace}.t", schema=pa.schema([("a", pa.int64())])
    )
    for catalog in ("other", "other", "default"):
        con.table("t", schema=catalog).execute()

    assert loaded == ["default", "other"]


def test_create_table_returns_table_in_database(fresh_con):
    fresh_con.catalog.create_namespace("other")
    expr = fresh_con.create_table("t", pa.table({"a": [1, 2]}), database="other")

    assert expr.execute()["a"].tolist() == [1, 2]


def test_upsert_returns_table_in_database(fresh_con):
    fresh_con.catalog.create_namespace("other")
    fresh_con.create_table("t", pa.table({"a": [1, 2]}), database="other")
    expr = fresh_con.upsert(
        "t", pa.table({"a": [2, 3]}), database="other", join_cols=["a"]
    )

    assert sorted(expr.execute()["a"].tolist()) == [1, 2, 3]


def test_create_table_default_database_matches_table(fresh_con):
    expr = fresh_con.create_table("t", pa.table({"a": [1, 2]}))

    assert expr.equals(fresh_con.table("t"))
