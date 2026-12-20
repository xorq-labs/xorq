"""Type conversions between the ADBC driver's Arrow and an expression's schema
(review findings kata ca26, d519, rx5k).

Every read path (``to_pyarrow``, ``to_pyarrow_batches``, ``execute``, the
backend's own ``execute`` and ``into_backend``) must return the same values,
typed as the expression's schema says.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator

import pyarrow as pa
import pytest

import xorq.api as xo
from xorq.backends.mssql import Backend
from xorq.vendor.ibis import util
from xorq.vendor.ibis.expr import types as ir


pytestmark = pytest.mark.mssql


# -- uniqueidentifier (ca26) ------------------------------------------------

# Asymmetric in every group, so a mixed-endian (SQL Server GUID) byte order
# would show; the second is the review's ASCII case, whose raw bytes are
# valid UTF-8 ('ABCDEFGHIJKLMNOP') and so once read back as that text.
UUIDS = (
    uuid.UUID("0e984725-c51c-4bf4-9960-e1c80e27aba0"),
    uuid.UUID("41424344-4546-4748-494a-4b4c4d4e4f50"),
)


@pytest.fixture
def uuid_table(con: Backend) -> Iterator[ir.Table]:
    name = util.gen_name("mssql_uuid")
    con._execute(f"CREATE TABLE [{name}] (id int, u uniqueidentifier)")
    values = ", ".join(f"({i}, '{u}')" for i, u in enumerate(UUIDS))
    con._execute(f"INSERT INTO [{name}] VALUES {values}, ({len(UUIDS)}, NULL)")
    try:
        yield con.table(name).order_by("id")
    finally:
        con.drop_table(name, force=True)


def test_uniqueidentifier_is_a_uuid_column(uuid_table: ir.Table) -> None:
    assert uuid_table.schema()["u"].is_uuid()


def test_the_driver_bytes_are_in_rfc_order(con: Backend, uuid_table: ir.Table) -> None:
    # the server's own text form agrees with the canonical text read back
    name = uuid_table.op().parent.name
    rows = con.fetch_rows(
        f"SELECT LOWER(CAST(u AS char(36))) FROM [{name}] ORDER BY id"
    )
    assert [r[0] for r in rows] == [*map(str, UUIDS), None]


ARROW_READS: dict[str, Callable[[Backend, ir.Table], pa.Table]] = {
    "to_pyarrow": lambda con, t: t.to_pyarrow(),
    "backend.to_pyarrow": lambda con, t: con.to_pyarrow(t),
    "to_pyarrow_batches": lambda con, t: t.to_pyarrow_batches().read_all(),
    "into_duckdb": lambda con, t: t.into_backend(xo.duckdb.connect()).to_pyarrow(),
}


@pytest.mark.parametrize("read", ARROW_READS.values(), ids=ARROW_READS.keys())
def test_uuid_reads_as_canonical_text(
    con: Backend, uuid_table: ir.Table, read: Callable
) -> None:
    result = read(con, uuid_table)
    assert result.schema.field("u").type == pa.string()
    assert result.column("u").to_pylist() == [*map(str, UUIDS), None]


PANDAS_READS: dict[str, Callable[[Backend, ir.Table], object]] = {
    "execute": lambda con, t: t.execute(),
    "backend.execute": lambda con, t: con.execute(t),
}


@pytest.mark.parametrize("read", PANDAS_READS.values(), ids=PANDAS_READS.keys())
def test_uuid_executes_as_uuid_objects(
    con: Backend, uuid_table: ir.Table, read: Callable
) -> None:
    assert read(con, uuid_table).u.tolist() == [*UUIDS, None]


def test_a_uuid_column_filters_on_a_uuid_literal(uuid_table: ir.Table) -> None:
    expr = uuid_table.filter(uuid_table.u == xo.literal(str(UUIDS[0]), "uuid"))
    assert expr.select("id").to_pyarrow().column("id").to_pylist() == [0]


def test_uuid_batches_read_across_many_rows(con: Backend) -> None:
    # several driver batches, and a slice offset into each
    values = [uuid.uuid4() for _ in range(70_000)] + [None]
    data = pa.table(
        {
            "id": pa.array(range(len(values)), pa.int32()),
            "u": pa.array([v and v.bytes for v in values], pa.uuid()),
        }
    )
    name = util.gen_name("mssql_uuid_many")
    try:
        t = con.create_table(name, data)
        result = t.order_by("id").to_pyarrow()
        assert result.column("u").to_pylist() == [v and str(v) for v in values]
    finally:
        con.drop_table(name, force=True)


def test_an_arrow_uuid_column_ingests_as_uniqueidentifier(con: Backend) -> None:
    data = pa.table({"u": pa.array([UUIDS[0].bytes, None], pa.uuid())})
    name = util.gen_name("mssql_uuid_ingest")
    try:
        t = con.create_table(name, data)
        assert t.schema()["u"].is_uuid()
        assert con.fetch_rows(f"SELECT CAST(u AS char(36)) FROM [{name}]") == [
            (str(UUIDS[0]).upper(),),
            (None,),
        ]
        assert t.to_pyarrow().column("u").to_pylist() == [str(UUIDS[0]), None]
    finally:
        con.drop_table(name, force=True)


def test_a_fixed_size_binary_column_ingests_as_binary(con: Backend) -> None:
    data = pa.table({"b": pa.array([UUIDS[0].bytes, None], pa.binary(16))})
    name = util.gen_name("mssql_fsb_ingest")
    try:
        t = con.create_table(name, data)
        assert t.schema()["b"].is_binary()
        assert t.to_pyarrow().column("b").to_pylist() == [UUIDS[0].bytes, None]
    finally:
        con.drop_table(name, force=True)


def test_a_uuid_typed_memtable_round_trips(con: Backend) -> None:
    mt = xo.memtable({"u": [str(UUIDS[0]), None]}, schema={"u": "uuid"})
    assert con.to_pyarrow(mt).column("u").to_pylist() == [str(UUIDS[0]), None]
    assert con.execute(mt).u.tolist() == [UUIDS[0], None]
