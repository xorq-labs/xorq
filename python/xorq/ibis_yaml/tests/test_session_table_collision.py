from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import xorq.api as xo
from xorq.caching import ParquetCache, ParquetSnapshotCache
from xorq.caching.strategy import SnapshotStrategy
from xorq.common.exceptions import SessionTableCollisionError
from xorq.common.utils.content_hash import content_hash
from xorq.common.utils.node_utils import compute_expr_hash
from xorq.common.utils.session_utils import is_in_memory_duckdb, is_session_held
from xorq.expr.relations import unpin_cache
from xorq.ibis_yaml.common import Registry
from xorq.ibis_yaml.compiler import YamlExpressionTranslator, build_expr, load_expr
from xorq.ibis_yaml.enums import NodeKey
from xorq.ibis_yaml.utils import freeze, to_profile_name
from xorq.vendor.ibis.backends.profiles import Profile
from xorq.writes import ParquetWriteThrough


SESSION_HELD_NAME_ONLY = [
    pytest.param(lambda: xo.duckdb.connect(), id="duckdb", marks=pytest.mark.duckdb),
    pytest.param(
        lambda: xo.datafusion.connect(),
        id="datafusion",
        marks=pytest.mark.datafusion,
    ),
    pytest.param(lambda: xo.pandas.connect(), id="pandas", marks=pytest.mark.pandas),
]


def _union_of_two_sessions(
    connect: Callable[[], Any],
) -> tuple[xo.Expr, tuple[Any, Any, Any]]:
    # two same-config connections, each holding its own "t"
    first, second, into = connect(), connect(), xo.connect()
    first.create_table("t", pd.DataFrame({"a": [1, 2]}))
    second.create_table("t", pd.DataFrame({"a": [10, 20]}))
    expr = (
        first.table("t").into_backend(into).union(second.table("t").into_backend(into))
    )
    return expr, (first, second, into)


def _table_definitions(yaml_dict: dict) -> list[dict]:
    return [
        node
        for node in yaml_dict["definitions"]["nodes"].values()
        if node["op"] == "DatabaseTable"
    ]


@pytest.mark.parametrize("connect", SESSION_HELD_NAME_ONLY)
def test_to_yaml_refuses_same_named_tables_of_two_sessions(
    connect: Callable[[], Any],
) -> None:
    # one ref would name both tables, and a round trip would read the first
    # one twice
    expr, _ = _union_of_two_sessions(connect)
    assert sorted(expr.execute()["a"]) == [1, 2, 10, 20]
    with pytest.raises(SessionTableCollisionError):
        YamlExpressionTranslator.to_yaml(expr)


@pytest.mark.parametrize(
    "connect",
    # a build refuses to transfer a pandas table: not this collision
    [param for param in SESSION_HELD_NAME_ONLY if param.id != "pandas"],
)
def test_a_build_of_two_sessions_tables_keeps_both(
    connect: Callable[[], Any], tmp_path: Path
) -> None:
    # a control, not a pin of the raise: it passes on origin/main too, and
    # with the raise removed or made unconditional
    expr, _ = _union_of_two_sessions(connect)
    build_path = build_expr(expr, builds_dir=tmp_path / "builds")
    assert sorted(load_expr(build_path).execute()["a"]) == [1, 2, 10, 20]


@pytest.mark.duckdb
def test_two_connections_to_one_duckdb_file_serialize(tmp_path: Path) -> None:
    # config identifies a file's tables: both connections read the same one
    path = str(tmp_path / "t.duckdb")
    first = xo.duckdb.connect(path)
    first.create_table("t", pd.DataFrame({"a": [1, 2]}))
    second, into = xo.duckdb.connect(path), xo.connect()
    expr = (
        first.table("t").into_backend(into).union(second.table("t").into_backend(into))
    )
    yaml_dict = YamlExpressionTranslator.to_yaml(expr)
    assert len(_table_definitions(yaml_dict)) == 1
    profiles = {con._profile.hash_name: con for con in (first, second, into)}
    roundtrip = YamlExpressionTranslator.from_yaml(yaml_dict, profiles=profiles)
    assert sorted(roundtrip.execute()["a"]) == [1, 1, 2, 2]


@pytest.mark.parametrize("connect", SESSION_HELD_NAME_ONLY)
def test_content_hash_refuses_same_named_tables_of_two_sessions(
    connect: Callable[[], Any],
) -> None:
    # content_hash reads the same registry: one ref, one kept definition
    expr, _ = _union_of_two_sessions(connect)
    with pytest.raises(SessionTableCollisionError):
        content_hash(expr.op())


@pytest.mark.parametrize("connect", SESSION_HELD_NAME_ONLY)
def test_snapshot_expr_hash_refuses_same_named_tables_of_two_sessions(
    connect: Callable[[], Any],
) -> None:
    # SnapshotStrategy hashes through content_hash, so the registry refuses
    expr, _ = _union_of_two_sessions(connect)
    with pytest.raises(SessionTableCollisionError):
        compute_expr_hash(expr, SnapshotStrategy())


SESSION_HELD_IN_SNAPSHOT_KEYS = [
    *SESSION_HELD_NAME_ONLY,
    pytest.param(lambda: xo.connect(), id="xorq"),
    # keyed by name in a snapshot key, though its expr.yaml ref keeps the idx
    pytest.param(lambda: xo.sqlite.connect(), id="sqlite", marks=pytest.mark.sqlite),
]


@pytest.mark.parametrize("connect", SESSION_HELD_IN_SNAPSHOT_KEYS)
def test_a_snapshot_cache_refuses_same_named_tables_of_two_sessions(
    connect: Callable[[], Any], tmp_path: Path
) -> None:
    # both tables key by backend, name, schema and namespace, never by session,
    # so the key cannot tell them apart
    expr, _ = _union_of_two_sessions(connect)
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    with pytest.raises(SessionTableCollisionError):
        cache.calc_key(expr)


def test_a_snapshot_cache_does_not_serve_one_sessions_union_for_another(
    tmp_path: Path,
) -> None:
    # two unions that differ only in which session's "t" is read twice: with
    # the key refusing neither, the second was served the first one's rows
    first, second, into = xo.connect(), xo.connect(), xo.connect()
    left = first.create_table("t", pd.DataFrame({"a": [1, 2]})).into_backend(into)
    right = second.create_table("t", pd.DataFrame({"a": [10, 20]})).into_backend(into)
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    with pytest.raises(SessionTableCollisionError):
        left.union(left).union(right).cache(cache).execute()
    with pytest.raises(SessionTableCollisionError):
        left.union(right).union(right).cache(cache).execute()


@pytest.mark.parametrize(
    "helper",
    [
        pytest.param(name, id=name)
        for name in (
            "get_key",
            "get_keys",
            "get_cache_path",
            "get_cache_paths",
            "cache_exists",
        )
    ],
)
def test_the_ls_key_helpers_refuse_same_named_tables_of_two_sessions(
    helper: str, tmp_path: Path
) -> None:
    # the helpers derive the key execution would use, so they refuse as it does
    expr, _ = _union_of_two_sessions(xo.connect)
    cache = ParquetSnapshotCache.from_kwargs(base_path=tmp_path / "cache")
    with pytest.raises(SessionTableCollisionError):
        getattr(expr.cache(cache).ls, helper)()


@pytest.mark.parametrize("connect", SESSION_HELD_IN_SNAPSHOT_KEYS)
def test_a_snapshot_key_of_one_sessions_table_read_twice(
    connect: Callable[[], Any],
) -> None:
    # one session, one table: nothing to tell apart
    con, into = connect(), xo.connect()
    remote = con.create_table("t", pd.DataFrame({"a": [1, 2]})).into_backend(into)
    cache = ParquetSnapshotCache.from_kwargs()
    assert cache.calc_key(remote.union(remote))


@pytest.mark.duckdb
def test_a_snapshot_key_of_two_connections_to_one_duckdb_file(
    tmp_path: Path,
) -> None:
    # config identifies a file's tables: both connections read the same one
    path = str(tmp_path / "t.duckdb")
    first = xo.duckdb.connect(path)
    first.create_table("t", pd.DataFrame({"a": [1, 2]}))
    second, into = xo.duckdb.connect(path), xo.connect()
    expr = (
        first.table("t").into_backend(into).union(second.table("t").into_backend(into))
    )
    assert ParquetSnapshotCache.from_kwargs().calc_key(expr)


@pytest.mark.parametrize("connect", SESSION_HELD_IN_SNAPSHOT_KEYS)
def test_a_default_cache_key_of_two_sessions_tables(
    connect: Callable[[], Any],
) -> None:
    # the refusal is SnapshotStrategy's alone, so the default key is not
    # refused; an in-memory duckdb's default key is shared by two sessions too
    expr, _ = _union_of_two_sessions(connect)
    assert ParquetCache.from_kwargs().calc_key(expr)


def test_a_snapshot_key_of_two_sessions_differently_named_tables() -> None:
    # distinct names key apart: the remedy the refusal's message gives
    first, second, into = xo.connect(), xo.connect(), xo.connect()
    df = pd.DataFrame({"a": [1, 2]})
    expr = (
        first.create_table("t", df)
        .into_backend(into)
        .union(second.create_table("u", df).into_backend(into))
    )
    assert ParquetSnapshotCache.from_kwargs().calc_key(expr)


def test_a_snapshot_key_of_two_sessions_tables_of_two_schemas() -> None:
    # a table's schema enters its snapshot key, so these key apart
    first, second, into = xo.connect(), xo.connect(), xo.connect()
    left = first.create_table("t", pd.DataFrame({"a": [1, 2]})).into_backend(into)
    right = second.create_table("t", pd.DataFrame({"a": [1.5]})).into_backend(into)
    expr = left.cross_join(right.rename(b="a"))
    assert ParquetSnapshotCache.from_kwargs().calc_key(expr)


def test_a_snapshot_key_of_two_sessions_deferred_reads_of_one_name(
    tmp_path: Path,
) -> None:
    # a deferred read keys on how it reads its data, not on its name
    paths = (tmp_path / "first.parquet", tmp_path / "second.parquet")
    pd.DataFrame({"a": [1, 2]}).to_parquet(paths[0])
    pd.DataFrame({"a": [10, 20]}).to_parquet(paths[1])
    into = xo.connect()
    left, right = (
        xo.deferred_read_parquet(path, xo.connect(), table_name="t").into_backend(into)
        for path in paths
    )
    assert ParquetSnapshotCache.from_kwargs().calc_key(left.union(right))


@pytest.mark.duckdb
def test_a_snapshot_key_of_two_sessions_tables_of_two_namespaces() -> None:
    # a duckdb table's namespace enters its snapshot key, so these key apart
    first, second, into = xo.duckdb.connect(), xo.duckdb.connect(), xo.connect()
    first.raw_sql("CREATE SCHEMA s1")
    second.raw_sql("CREATE SCHEMA s2")
    df = pd.DataFrame({"a": [1, 2]})
    left = first.create_table("t", df, database="s1").into_backend(into)
    right = second.create_table("t", df, database="s2").into_backend(into)
    assert ParquetSnapshotCache.from_kwargs().calc_key(left.union(right))


@pytest.mark.datafusion
def test_a_snapshot_key_of_two_backends_tables_of_one_name() -> None:
    # a backend's name enters its snapshot key, so these key apart; both
    # backends give "t" one schema and one namespace
    into = xo.connect()
    df = pd.DataFrame({"a": [1, 2]})
    left = xo.datafusion.connect().create_table("t", df).into_backend(into)
    right = xo.pandas.connect().create_table("t", df).into_backend(into)
    assert ParquetSnapshotCache.from_kwargs().calc_key(left.union(right))


@pytest.mark.duckdb
def test_two_connections_to_one_named_memory_duckdb_serialize(
    tmp_path: Path,
) -> None:
    # a named in-memory database is shared by its connections, as a file is
    name = f":memory:{tmp_path.name}"
    first = xo.duckdb.connect(name)
    first.create_table("t", pd.DataFrame({"a": [1, 2]}))
    second, into = xo.duckdb.connect(name), xo.connect()
    expr = (
        first.table("t").into_backend(into).union(second.table("t").into_backend(into))
    )
    yaml_dict = YamlExpressionTranslator.to_yaml(expr)
    assert len(_table_definitions(yaml_dict)) == 1
    profiles = {con._profile.hash_name: con for con in (first, second, into)}
    roundtrip = YamlExpressionTranslator.from_yaml(yaml_dict, profiles=profiles)
    assert sorted(roundtrip.execute()["a"]) == [1, 1, 2, 2]


def test_a_duckdb_profile_with_no_database_is_in_memory() -> None:
    assert is_in_memory_duckdb(Profile(con_name="duckdb", kwargs_tuple=()))


def test_an_in_memory_sqlite_profile_is_not_in_memory_duckdb() -> None:
    profile = Profile(con_name="sqlite", kwargs_tuple=(("database", ":memory:"),))
    assert not is_in_memory_duckdb(profile)


def _table_node_dict(con: Any) -> Any:
    return freeze(
        {
            NodeKey.op: "DatabaseTable",
            NodeKey.table: "t",
            NodeKey.profile: to_profile_name(con),
        }
    )


@pytest.mark.duckdb
def test_registering_one_table_again_keeps_one_definition() -> None:
    # register_node is reached once per op (translate_to_yaml is cached), so
    # register two equal definitions directly
    con = xo.duckdb.connect()
    t = con.create_table("t", pd.DataFrame({"a": [1]}))
    registry = Registry()
    refs = {
        registry.register_node(t.op(), _table_node_dict(con))["node_ref"]
        for _ in range(2)
    }
    assert len(refs) == len(registry.nodes) == 1


@pytest.mark.duckdb
def test_registering_another_sessions_table_on_one_ref_raises() -> None:
    # the same two registrations, the second from another session
    first, second = xo.duckdb.connect(), xo.duckdb.connect()
    t = first.create_table("t", pd.DataFrame({"a": [1]}))
    registry = Registry()
    registry.register_node(t.op(), _table_node_dict(first))
    with pytest.raises(SessionTableCollisionError):
        registry.register_node(t.op(), _table_node_dict(second))


@pytest.mark.duckdb
def test_another_session_on_a_plain_string_profile_raises() -> None:
    # a definition whose profile is a plain string (as yaml loads it) carries
    # no session_held: the new definition's flag alone decides
    first, second = xo.duckdb.connect(), xo.duckdb.connect()
    t = first.create_table("t", pd.DataFrame({"a": [1]}))
    registry = Registry()
    node_ref = registry.register_node(t.op(), _table_node_dict(first))["node_ref"]
    stored = registry.nodes[node_ref]
    registry.nodes[node_ref] = freeze(
        dict(stored) | {NodeKey.profile: str(stored[NodeKey.profile])}
    )
    with pytest.raises(SessionTableCollisionError):
        registry.register_node(t.op(), _table_node_dict(second))


def _read_definitions(yaml_dict: dict) -> list[dict]:
    return [
        node
        for node in yaml_dict["definitions"]["nodes"].values()
        if node["op"] == "Read"
    ]


@pytest.mark.duckdb
def test_one_file_read_into_two_sessions_serializes(tmp_path: Path) -> None:
    # a Read says how its data is made, so one definition serves both
    path = tmp_path / "t.parquet"
    pd.DataFrame({"a": [1, 2]}).to_parquet(path)
    into = xo.connect()
    first, second = (
        xo.deferred_read_parquet(
            str(path), xo.duckdb.connect(), table_name="t"
        ).into_backend(into)
        for _ in range(2)
    )
    yaml_dict = YamlExpressionTranslator.to_yaml(first.union(second))
    assert len(_read_definitions(yaml_dict)) == 1


def test_one_read_used_twice_on_one_connection_keeps_one_definition(
    tmp_path: Path,
) -> None:
    path = tmp_path / "t.parquet"
    pd.DataFrame({"k": [1, 2], "a": [1.0, 2.0]}).to_parquet(path)
    read = xo.deferred_read_parquet(str(path), xo.connect(), table_name="t")
    expr = read.join(read.view().select("k", b="a"), "k")
    assert len(_read_definitions(YamlExpressionTranslator.to_yaml(expr))) == 1


def test_reads_of_one_file_on_two_same_config_connections_keep_their_own(
    tmp_path: Path,
) -> None:
    # the second connection's reads add its ordinal to the profile in the ref,
    # so neither read of the shared file is dropped for the other, and each
    # stays on the connection of the read it joins; expr.yaml still spells
    # each profile as its own hash_name
    for name in ("shared", "a", "b"):
        pd.DataFrame({"k": [1, 2], name: [1.0, 2.0]}).to_parquet(
            tmp_path / f"{name}.parquet"
        )

    def side(name: str) -> xo.Expr:
        con = xo.connect()

        def read(table: str) -> xo.Expr:
            return xo.deferred_read_parquet(
                str(tmp_path / f"{table}.parquet"), con, table_name=table
            )

        return read("shared").join(read(name), "k").select("k", name).into_backend(into)

    into = xo.connect()
    expr = side("a").join(side("b"), "k")
    reads = _read_definitions(YamlExpressionTranslator.to_yaml(expr))
    assert len(reads) == 4
    assert len({read[NodeKey.profile] for read in reads}) == 2
    build_path = build_expr(expr, builds_dir=tmp_path / "builds")
    assert load_expr(build_path).execute().sort_values("k")["b"].tolist() == [1, 2]


def _write_keyed(tmp_path: Path, *names: str) -> None:
    for name in names:
        pd.DataFrame({"k": [1, 2], name: [1.0, 2.0]}).to_parquet(
            tmp_path / f"{name}.parquet"
        )


def _read_on(tmp_path: Path, table: str, con: Any) -> xo.Expr:
    return xo.deferred_read_parquet(
        str(tmp_path / f"{table}.parquet"), con, table_name=table
    )


def test_a_lone_read_into_each_session_keeps_one_definition_beside_other_reads(
    tmp_path: Path,
) -> None:
    # the second session also reads another file, in a scope of its own: each
    # panel read is still alone where it runs, so one definition serves both
    _write_keyed(tmp_path, "panel", "a")
    first, second, into = xo.connect(), xo.connect(), xo.connect()
    expr = xo.union(
        _read_on(tmp_path, "panel", first).into_backend(into),
        _read_on(tmp_path, "panel", second).into_backend(into),
        _read_on(tmp_path, "a", second).rename(panel="a").into_backend(into),
    )
    names = [
        read[NodeKey.name]
        for read in _read_definitions(YamlExpressionTranslator.to_yaml(expr))
    ]
    assert sorted(names) == ["a", "panel"]


def _moved_into(tmp_path, other, target):
    return _read_on(tmp_path, "a", other).into_backend(target)


def _cached_on(tmp_path, other, target):
    return _read_on(tmp_path, "a", other).cache(
        ParquetCache.from_kwargs(source=target, relative_path=tmp_path / "cache")
    )


@pytest.mark.parametrize(
    "beside",
    (
        pytest.param(_moved_into, id="remote-table"),
        pytest.param(_cached_on, id="cached-node"),
    ),
)
def test_a_read_joined_with_a_table_brought_to_its_connection_keeps_it(
    beside: Callable[..., xo.Expr], tmp_path: Path
) -> None:
    # the first connection reads panel alone; the second joins panel with a
    # table moved or cached onto it, so its panel must stay on it
    _write_keyed(tmp_path, "panel", "a")
    first, second, other, into = (xo.connect() for _ in range(4))
    left = _read_on(tmp_path, "panel", first).into_backend(into)
    right = (
        _read_on(tmp_path, "panel", second)
        .join(beside(tmp_path, other, second), "k")
        .select("k", "a")
        .into_backend(into)
    )
    expr = left.join(right, "k")
    build_path = build_expr(expr, builds_dir=tmp_path / "builds")
    assert load_expr(build_path).execute().sort_values("k")["a"].tolist() == [1, 2]


def test_a_teed_lone_read_into_each_session_keeps_one_definition(
    tmp_path: Path,
) -> None:
    # a tee writes the read out; it is not a second source beside it
    _write_keyed(tmp_path, "panel")
    first, second, into = xo.connect(), xo.connect(), xo.connect()

    def side(con: Any, column: str) -> xo.Expr:
        return (
            _read_on(tmp_path, "panel", con)
            .tee(ParquetWriteThrough(path=tmp_path / "tee.parquet"))
            .select("k", **{column: "panel"})
            .into_backend(into)
        )

    expr = side(first, "x").join(side(second, "y"), "k")
    assert len(_read_definitions(YamlExpressionTranslator.to_yaml(expr))) == 1


def test_a_pinned_payload_keeps_each_read_on_its_connection(tmp_path: Path) -> None:
    # a pin's uncached payload is serialized too: unpinned after the cache is
    # gone, each side must still run on one connection
    _write_keyed(tmp_path, "panel", "a", "b")
    into = xo.connect()

    def pinned_side(name: str) -> xo.Expr:
        con = xo.connect()
        side = (
            _read_on(tmp_path, "panel", con)
            .join(_read_on(tmp_path, name, con), "k")
            .select("k", name)
            .cache(
                ParquetCache.from_kwargs(source=into, relative_path=tmp_path / "pins")
            )
        )
        side.execute()
        return side.ls.pin()

    expr = pinned_side("a").join(pinned_side("b"), "k")
    loaded = load_expr(build_expr(expr, builds_dir=tmp_path / "builds"))
    shutil.rmtree(tmp_path / "pins")
    assert unpin_cache(loaded).execute().sort_values("k")["b"].tolist() == [1, 2]


@pytest.mark.parametrize(
    "connect, held",
    [
        pytest.param(
            lambda: xo.duckdb.connect(), True, id="duckdb", marks=pytest.mark.duckdb
        ),
        pytest.param(
            lambda: xo.duckdb.connect(":memory:"),
            True,
            id="duckdb-memory",
            marks=pytest.mark.duckdb,
        ),
        pytest.param(
            lambda: xo.duckdb.connect(":memory:named"),
            False,
            id="duckdb-named-memory",
            marks=pytest.mark.duckdb,
        ),
        pytest.param(
            lambda path: xo.duckdb.connect(str(path / "t.duckdb")),
            False,
            id="duckdb-file",
            marks=pytest.mark.duckdb,
        ),
        pytest.param(
            lambda: xo.datafusion.connect(),
            True,
            id="datafusion",
            marks=pytest.mark.datafusion,
        ),
        pytest.param(
            lambda: xo.pandas.connect(), True, id="pandas", marks=pytest.mark.pandas
        ),
        pytest.param(lambda: xo.connect(), True, id="xorq"),
        pytest.param(
            lambda: xo.sqlite.connect(), True, id="sqlite", marks=pytest.mark.sqlite
        ),
        pytest.param(
            lambda path: xo.sqlite.connect(str(path / "t.sqlite")),
            False,
            id="sqlite-file",
            marks=pytest.mark.sqlite,
        ),
    ],
)
def test_session_held_is_read_from_the_profile(
    connect: Callable[..., Any], held: bool, tmp_path: Path
) -> None:
    con = connect(tmp_path) if connect.__code__.co_argcount else connect()
    lazy = con._profile.get_con(lazy=True)
    assert is_session_held(lazy._profile) is held
    assert not lazy.is_connected
