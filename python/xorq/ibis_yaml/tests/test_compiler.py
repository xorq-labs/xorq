from __future__ import annotations

import concurrent.futures
import contextlib
import datetime
import hashlib
import itertools
import json
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import toolz
import yaml12
from attr import evolve
from toolz import identity

import xorq.api as xo
import xorq.common.utils.lineage_utils as lineage_utils
import xorq.expr.datatypes as dt
import xorq.expr.relations
import xorq.vendor.ibis as ibis
import xorq.vendor.ibis.expr.operations.relations as rel
import xorq.vendor.ibis.expr.types as ir
from xorq import udf
from xorq.caching import (
    ParquetCache,
    ParquetSnapshotCache,
    ParquetTTLSnapshotCache,
    SourceCache,
    SourceSnapshotCache,
)
from xorq.caching.strategy import SnapshotStrategy, snapshot_normalize_read
from xorq.catalog.backend import GitBackend
from xorq.catalog.catalog import Catalog
from xorq.common.exceptions import LocalReadPathWarning
from xorq.common.utils.dasher import tokenize
from xorq.common.utils.defer_utils import (
    deferred_read_csv,
    deferred_read_parquet,
)
from xorq.common.utils.file_utils import normalize_read_path_md5sum
from xorq.common.utils.graph_utils import find_all_sources, walk_nodes
from xorq.common.utils.name_utils import get_uid_prefix
from xorq.common.utils.provenance_utils import get_expr_hash
from xorq.conftest import array_types_df
from xorq.expr.ml.pipeline_lib import get_outermost_pipeline
from xorq.expr.operations import _MISSING
from xorq.expr.relations import CachedNode, CacheTag, Read, RemoteTable
from xorq.expr.udf import ExprScalarUDF
from xorq.ibis_yaml.common import (
    Registry,
    TranslationContext,
    node_ref_and_data_key,
    reachable_node_refs,
    translate_to_yaml,
    warm_translate_to_yaml,
)
from xorq.ibis_yaml.compiler import (
    ArtifactStore,
    ConCacheDuckDBWarning,
    DumpFiles,
    ExprDumper,
    ExprKind,
    RefEnum,
    WritePlan,
    YamlExpressionTranslator,
    _extract_sql_queries,
    _is_relocatable_candidate,
    _prepare_relocatable_reads,
    _sanitize_generated_names,
    build_expr,
    dehydrate_cons,
    hydrate_cons,
    load_expr,
    make_read_op,
    profile_content_key,
)
from xorq.ibis_yaml.config import config
from xorq.ibis_yaml.enums import NodeKey, ReadKwarg, RegistryEnum, WritePhase
from xorq.ibis_yaml.sql import find_relations, sql_query_deps
from xorq.ibis_yaml.translate import warn_on_local_path
from xorq.tests.util import assert_frame_equal
from xorq.vendor.ibis.common.collections import FrozenOrderedDict
from xorq.vendor.ibis.expr.types.core import ExprMetadata


do_roundtrip_expr = toolz.compose(load_expr, build_expr)


def get_local_path(parquet_dir, name):
    pins_path = parquet_dir.joinpath(f"{name}.parquet")
    local_path = pathlib.Path(pins_path.name)
    local_path.write_bytes(pins_path.read_bytes())
    return local_path


@pytest.mark.snapshot_check
def test_artifact_store_expr_hash(t, builds_dir, snapshot):
    artifact_store = ArtifactStore.from_path_and_expr(builds_dir, t)
    actual = artifact_store.root_path.name
    snapshot.assert_match(actual, "artifact_store_expr_hash.txt")


@pytest.fixture(scope="session")
def users_df():
    return pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4, 5],
            "age": [25, 32, 28, 45, 31],
            "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
        }
    )


def test_build_manager_roundtrip(t, builds_dir):
    artifact_store = ArtifactStore.from_path_and_expr(builds_dir, t)
    yaml_dict = {"a": "string"}
    artifact_store.save_yaml(yaml_dict, DumpFiles.expr)

    out = artifact_store.root_path.joinpath(DumpFiles.expr).read_text()
    assert out == "---\na: string\n...\n"
    result = artifact_store.load_yaml(DumpFiles.expr)
    assert result == yaml_dict


def test_build_manager_paths(t, builds_dir):
    new_path = builds_dir / "new_path"

    assert not new_path.exists()
    ArtifactStore.from_path_and_expr(new_path, t)
    assert new_path.exists()


def test_clean_frozen_dict_yaml(builds_dir):
    artifact_store = ArtifactStore(builds_dir)
    data = FrozenOrderedDict(
        {"string": "text", "integer": 42, "float": 3.14, "boolean": True, "none": None}
    )

    expected_yaml = """---
string: text
integer: 42
float: 3.14
boolean: true
none: ~
...
"""
    out_path = artifact_store.save_yaml(data, DumpFiles.expr)
    result = out_path.read_text()

    assert expected_yaml == result


def test_ibis_compiler(t, builds_dir):
    t = xo.memtable({"a": [0, 1], "b": [0, 1]})
    expr = t.filter(t.a == 1).drop("b")
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    assert expr.execute().equals(roundtrip_expr.execute())


def test_memtable_yaml_stable_across_builds(tmp_path_factory):
    """Building the same memtable expr in separate dirs must produce identical expr.yaml.

    Without content-based normalization (normalize_read_path_md5sum) the Read
    nodes created from InMemoryTable would hash mtime/inode, which differ
    across build directories, making the YAML non-deterministic.
    """
    t = xo.memtable({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    expr = t.filter(t.x > 1)

    dirs = [tmp_path_factory.mktemp(f"builds{i}") for i in range(2)]
    yamls = []
    for d in dirs:
        build_path = build_expr(expr, builds_dir=d)
        artifact_store = ArtifactStore(build_path)
        yamls.append(artifact_store.load_yaml(DumpFiles.expr))

    assert yamls[0] == yamls[1]


def test_ibis_compiler_parquet_reader(builds_dir, parquet_dir):
    backend = xo.duckdb.connect()
    parquet_path = parquet_dir / "awards_players.parquet"
    awards_players = deferred_read_parquet(
        parquet_path, backend, table_name="award_players"
    )
    expr = awards_players.filter(awards_players.lgID == "NL").drop("yearID", "lgID")
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    assert expr.execute().equals(roundtrip_expr.execute())


def test_compiler_sql(builds_dir, parquet_dir):
    backend = xo.datafusion.connect()
    awards_players = deferred_read_parquet(
        parquet_dir / "awards_players.parquet",
        backend,
        table_name="awards_players",
    )
    expr = awards_players.filter(awards_players.lgID == "NL").drop("yearID", "lgID")

    build_path = build_expr(expr, builds_dir=builds_dir, debug=True)
    # make sure we can load
    load_expr(build_path)
    expected_relation = find_relations(awards_players)[0]
    expted_sql_hash = tokenize(str(ibis.to_sql(expr)))[: config.hash_length]

    assert build_path.joinpath(DumpFiles.sql).exists()
    assert build_path.joinpath(DumpFiles.build_metadata).exists()
    metadata = json.loads(build_path.joinpath(DumpFiles.build_metadata).read_text())

    assert "current_library_version" in metadata
    sql_text = build_path.joinpath(DumpFiles.sql).read_text()
    # build_expr normalizes profile idx, so read the canonical name from the
    # built profiles.yaml rather than from the original (un-rewritten) backend
    built_profiles = yaml12.parse_yaml(
        build_path.joinpath(DumpFiles.profiles).read_text()
    )
    (profile_name,) = built_profiles.keys()
    expected_result = (
        "---\n"
        "queries:\n"
        "  main:\n"
        "    engine: datafusion\n"
        f"    profile_name: {profile_name}\n"
        "    relations:\n"
        f"      - {expected_relation}\n"
        "    options: {}\n"
        f"    sql_file: {expted_sql_hash}.sql\n"
        "...\n"
    )
    assert sql_text == expected_result


def test_deferred_reads_yaml(builds_dir, parquet_dir):
    backend = xo.datafusion.connect()
    # Factor out the config path
    config_path = parquet_dir / "awards_players.parquet"
    awards_players = deferred_read_parquet(
        config_path,
        backend,
        table_name="awards_players",
    )
    expr = awards_players.filter(awards_players.lgID == "NL").drop("yearID", "lgID")

    expected_relation = find_relations(awards_players)[0]

    # Lean serialization: relocate_reads (now default-on) would bundle the read;
    # this test asserts the non-relocated form (see #2133).
    build_path = build_expr(
        expr, builds_dir=builds_dir, debug=True, relocate_reads=False
    )
    # read canonical profile name from the built profiles.yaml
    built_profiles = yaml12.parse_yaml(
        build_path.joinpath(DumpFiles.profiles).read_text()
    )
    (expected_profile,) = built_profiles.keys()
    yaml_path = build_path.joinpath(DumpFiles.deferred_reads)
    assert yaml_path.exists()
    sql_text = yaml_path.read_text()

    sql_str = str(ibis.to_sql(awards_players))
    expected_sql_file = tokenize(sql_str)[: config.hash_length] + ".sql"

    expected_read_path = str(config_path)

    expected_result = (
        "---\n"
        "reads:\n"
        f"  {expected_relation}:\n"
        "    engine: datafusion\n"
        f"    profile_name: {expected_profile}\n"
        "    relations:\n"
        f"      - {expected_relation}\n"
        "    options:\n"
        "      method_name: read_parquet\n"
        "      name: awards_players\n"
        "      read_kwargs:\n"
        f"        - hash_path: {expected_read_path}\n"
        "        - table_name: awards_players\n"
        f"    sql_file: {expected_sql_file}\n"
        "...\n"
    )

    assert sql_text == expected_result


def test_ibis_compiler_expr_schema_ref(t, builds_dir):
    t = xo.memtable({"a": [0, 1], "b": [0, 1]})
    expr = t.filter(t.a == 1).drop("b")
    build_path = build_expr(expr, builds_dir=builds_dir)
    yaml_dict = yaml12.parse_yaml(build_path.joinpath(DumpFiles.expr).read_text())
    assert yaml_dict["expression"][RefEnum.schema_ref]


def test_multi_engine_deferred_reads(builds_dir, parquet_dir):
    con0 = xo.connect()
    con1 = xo.connect()
    con2 = xo.duckdb.connect()
    con3 = xo.connect()

    awards_players = deferred_read_parquet(
        parquet_dir / "awards_players.parquet", con=con0
    ).into_backend(con1)
    batting = deferred_read_parquet(
        parquet_dir / "batting.parquet", con=con2
    ).into_backend(con1)
    expr = (
        awards_players.join(batting, predicates=["playerID", "yearID", "lgID"])
        .into_backend(con3)
        .filter(xo._.G == 1)
    )
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    assert expr.execute().equals(roundtrip_expr.execute())


@pytest.mark.parametrize(
    "environment_factory",
    (
        pytest.param(None, id="no_env"),
        pytest.param(lambda p: p / "env_cache", id="with_env"),
    ),
)
@pytest.mark.parametrize(
    "cli_factory",
    (
        pytest.param(None, id="no_cli"),
        pytest.param(lambda p: p / "cli_cache", id="with_cli"),
    ),
)
def test_multi_engine_with_caching_with_parquet(
    builds_dir, tmp_path, environment_factory, cli_factory, monkeypatch, parquet_dir
):
    con0 = xo.connect()
    con1 = xo.connect()

    cache = ParquetCache.from_kwargs(source=con1, relative_path=tmp_path)

    expr = (
        deferred_read_parquet(parquet_dir / "awards_players.parquet", con=con0)
        .into_backend(con1)
        .filter(xo._.playerID == "bondto01")
        .cache(cache=cache)
    )

    expected_cache_dir = tmp_path
    if environment_factory is not None:
        cache_dir = environment_factory(tmp_path)
        monkeypatch.setenv("XORQ_CACHE_DIR", str(cache_dir))
        expected_cache_dir = cache_dir.joinpath(tmp_path)

    if cli_factory is not None:
        cli_cache_dir = cli_factory(tmp_path)
        cache_dir = cli_cache_dir
        expected_cache_dir = cli_cache_dir.joinpath(tmp_path)
    else:
        cache_dir = None

    roundtrip_expr = load_expr(
        build_expr(expr, builds_dir=builds_dir, cache_dir=cache_dir)
    )
    assert expr.execute().equals(roundtrip_expr.execute())
    assert expected_cache_dir.exists()


def test_pinned_cache_yaml_roundtrip(
    builds_dir: pathlib.Path, tmp_path: pathlib.Path, parquet_dir: pathlib.Path
) -> None:
    con = xo.connect()
    cache = ParquetCache.from_kwargs(source=con, relative_path=tmp_path)
    expr = (
        deferred_read_parquet(parquet_dir / "awards_players.parquet", con=con)
        .filter(xo._.playerID == "bondto01")
        .cache(cache=cache)
    )
    # materialize the cache so the pinned expr can read it directly
    expr.execute()
    pinned = expr.ls.pin()

    roundtrip_expr = do_roundtrip_expr(pinned, builds_dir=builds_dir)

    assert walk_nodes((CacheTag,), roundtrip_expr)
    assert not walk_nodes((CachedNode,), roundtrip_expr)
    assert pinned.execute().equals(roundtrip_expr.execute())


def test_pinned_cache_yaml_roundtrip_multi_engine(
    builds_dir: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    # Cache across engines: the CachedNode.parent is a RemoteTable, so pinning
    # takes the `remote_expr` branch and the CacheTag's `uncached` payload
    # carries the RemoteTable through YAML serialization (the ADR-0015
    # _replace_remote_table failure mode the CacheTag docstring flags).
    con = xo.connect()
    con2 = xo.connect()
    t = con.register(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), "tbl")
    cache = ParquetCache.from_kwargs(relative_path=tmp_path, source=con2)
    cached = t.into_backend(con2).cache(cache)
    # guard: this test is only meaningful if the cached parent is a RemoteTable
    assert isinstance(cached.op().parent.op(), RemoteTable)
    # materialize the cache so the pinned expr can read it directly
    cached.execute()
    pinned = cached.ls.pin()

    roundtrip_expr = do_roundtrip_expr(pinned, builds_dir=builds_dir)

    assert walk_nodes((CacheTag,), roundtrip_expr)
    assert not walk_nodes((CachedNode,), roundtrip_expr)
    assert pinned.execute().equals(roundtrip_expr.execute())


def test_pinned_cache_relocates_to_new_cache_dir(
    builds_dir: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    # A pinned build must be portable: load_expr against a different cache_dir
    # re-points the frozen read at the relocated artifact (the key is
    # base_path-independent). Moving the cache dir proves it reads the new
    # location and not the original.
    con = xo.connect()
    src = tmp_path / "cacheA"
    cache = ParquetCache.from_kwargs(source=con, relative_path="pins", base_path=src)
    expr = (
        con.register(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), "tbl")
        .filter(xo._.a > 1)
        .cache(cache=cache)
    )
    expr.execute()  # materialize the cache under cacheA/pins
    pinned = expr.ls.pin()
    expected = pinned.execute()

    # lean build: the frozen cache stays external and relocates via cache_dir.
    # build_expr now defaults to relocate_reads=True (which would bundle the
    # cache into the build instead); force the lean path here. See #2133.
    build_path = build_expr(pinned, builds_dir=builds_dir, relocate_reads=False)

    # relocate the cache files; the original directory no longer exists
    dst = tmp_path / "cacheB"
    shutil.move(str(src), str(dst))

    relocated = load_expr(build_path, cache_dir=dst)

    assert walk_nodes((CacheTag,), relocated)
    assert not walk_nodes((CachedNode,), relocated)
    # the frozen read now resolves under cacheB
    read_paths = [
        str(dict(r.read_kwargs).get("hash_path", ""))
        for r in walk_nodes((Read,), relocated)
    ]
    assert any(str(dst) in p for p in read_paths)
    assert not any(str(src) in p for p in read_paths)
    assert relocated.execute().equals(expected)


def test_pinned_cache_bundles_parquet_with_relocate_reads(
    builds_dir: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    con = xo.connect()
    cache_dir = tmp_path / "cache"
    cache = ParquetCache.from_kwargs(
        source=con, relative_path="pins", base_path=cache_dir
    )
    expr = (
        con.register(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), "tbl")
        .filter(xo._.a > 1)
        .cache(cache=cache)
    )
    expr.execute()
    pinned = expr.ls.pin()
    expected = pinned.execute()

    build_path = build_expr(
        pinned, builds_dir=builds_dir, cache_dir=cache_dir, relocate_reads=True
    )

    reads_dir = build_path / "reads"
    assert reads_dir.exists()
    bundled = list(reads_dir.glob("*.parquet"))
    assert bundled, "cache parquet should be bundled under reads/"

    # delete the original cache dir — the build must be self-contained
    shutil.rmtree(cache_dir)

    loaded = load_expr(build_path)
    assert walk_nodes((CacheTag,), loaded)
    assert loaded.execute().equals(expected)


def test_pinned_cache_not_bundled_without_relocate_reads(
    builds_dir: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    con = xo.connect()
    cache_dir = tmp_path / "cache"
    cache = ParquetCache.from_kwargs(
        source=con, relative_path="pins", base_path=cache_dir
    )
    expr = (
        con.register(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), "tbl")
        .filter(xo._.a > 1)
        .cache(cache=cache)
    )
    expr.execute()
    pinned = expr.ls.pin()

    build_path = build_expr(
        pinned, builds_dir=builds_dir, cache_dir=cache_dir, relocate_reads=False
    )

    reads_dir = build_path / "reads"
    bundled_parquets = list(reads_dir.glob("*.parquet")) if reads_dir.exists() else []
    assert not bundled_parquets, (
        "cache parquet should NOT be bundled without relocate_reads"
    )

    loaded = load_expr(build_path, cache_dir=cache_dir)
    assert walk_nodes((CacheTag,), loaded)
    assert loaded.execute().equals(pinned.execute())


@pytest.mark.parametrize(
    "table_from_df",
    (
        pytest.param(lambda _, df: xo.memtable(df, name="users"), id="memtable"),
        pytest.param(
            lambda con, df: con.register(df, table_name="users"), id="database_table"
        ),
    ),
)
def test_roundtrip_database_table(builds_dir, users_df, table_from_df):
    original = xo.connect()

    t = table_from_df(original, users_df)
    expr = t.filter(t.age > 30).select(t.user_id, t.name)
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    assert_frame_equal(xo.execute(expr), roundtrip_expr.execute())


@pytest.mark.parametrize(
    "table_from_df",
    (
        pytest.param(lambda _, df: xo.memtable(df, name="users"), id="memtable"),
        pytest.param(
            lambda con, df: con.register(df, table_name="users"), id="database_table"
        ),
    ),
)
def test_roundtrip_database_table_cached(builds_dir, tmp_path, users_df, table_from_df):
    original = xo.connect()
    ddb = xo.duckdb.connect()

    cache = ParquetCache.from_kwargs(source=ddb, relative_path=tmp_path)

    t = table_from_df(original, users_df)
    expr = t.filter(t.age > 30).select(t.user_id, t.name, t.age * 2).cache(cache=cache)
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    assert_frame_equal(xo.execute(expr), roundtrip_expr.execute())


@pytest.mark.parametrize(
    "table_from_df",
    (
        pytest.param(lambda _, df: xo.memtable(df, name="users"), id="memtable"),
        pytest.param(
            lambda con, df: con.register(df, table_name="users"), id="database_table"
        ),
    ),
)
def test_roundtrip_database_table_behind_cache(
    builds_dir, tmp_path, users_df, table_from_df
):
    original = xo.connect()
    ddb = xo.duckdb.connect()

    cache = ParquetCache.from_kwargs(source=ddb, relative_path=tmp_path)

    t = table_from_df(original, users_df)
    expr = (
        t.filter(t.age > 30)
        .cache(cache=cache)
        .select(xo._.user_id, xo._.name, xo._.age * 2)
    )
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    assert_frame_equal(xo.execute(expr), roundtrip_expr.execute())


@pytest.mark.parametrize(
    "backend",
    (
        pytest.param("sqlite", id="sqlite-memory"),
        pytest.param("duckdb", id="duckdb-memory"),
    ),
)
def test_roundtrip_session_held_table(builds_dir, users_df, backend):
    con = getattr(xo, backend).connect()
    t = con.create_table("users", users_df)
    expr = t.filter(t.age > 30).select(t.user_id, t.name)

    build_path = build_expr(expr, builds_dir=builds_dir)

    assert_frame_equal(expr.execute(), load_expr(build_path).execute())
    assert any(Path(build_path).rglob("*.parquet"))


def test_file_sqlite_table_is_not_bundled(builds_dir, tmp_path, users_df):
    con = xo.sqlite.connect(str(tmp_path / "users.db"))
    t = con.create_table("users", users_df)
    expr = t.filter(t.age > 30).select(t.user_id)

    build_path = build_expr(expr, builds_dir=builds_dir)
    con.insert("users", pd.DataFrame({"user_id": [6], "age": [50], "name": ["Finn"]}))

    loaded = load_expr(build_path).execute()
    assert sorted(loaded.user_id) == [2, 4, 5, 6]
    assert not any(Path(build_path).rglob("*.parquet"))


def test_attached_sqlite_file_is_not_bundled(builds_dir, tmp_path, users_df):
    file_con = xo.sqlite.connect(str(tmp_path / "users.db"))
    file_con.create_table("users", users_df)
    con = xo.sqlite.connect()
    con.attach("other", str(tmp_path / "users.db"))
    t = con.table("users")
    expr = t.filter(t.age > 30).select(t.user_id)

    build_path = build_expr(expr, builds_dir=builds_dir)
    file_con.insert(
        "users", pd.DataFrame({"user_id": [6], "age": [50], "name": ["Finn"]})
    )

    loaded = load_expr(build_path).execute()
    assert sorted(loaded.user_id) == [2, 4, 5, 6]
    assert not any(Path(build_path).rglob("*.parquet"))


def test_qualified_attached_sqlite_table_is_not_bundled(builds_dir, tmp_path, users_df):
    file_con = xo.sqlite.connect(str(tmp_path / "users.db"))
    file_con.create_table("users", users_df)
    con = xo.sqlite.connect()
    con.create_table("users", users_df.head(1))
    con.attach("other", str(tmp_path / "users.db"))
    t = con.table("users", database="other")
    expr = t.filter(t.age > 30).select(t.user_id)

    build_path = build_expr(expr, builds_dir=builds_dir)
    file_con.insert(
        "users", pd.DataFrame({"user_id": [6], "age": [50], "name": ["Finn"]})
    )

    loaded = load_expr(build_path).execute()
    assert sorted(loaded.user_id) == [2, 4, 5, 6]
    assert not any(Path(build_path).rglob("*.parquet"))


def test_temp_sqlite_table_on_file_is_not_bundled(builds_dir, tmp_path, users_df):
    db_path = tmp_path / "users.db"
    con = xo.sqlite.connect(str(db_path))
    con.create_table("users", users_df.head(1))
    con.create_table("users", users_df, temp=True)
    t = con.table("users")
    expr = t.filter(t.age > 30).select(t.user_id, t.name)

    build_path = build_expr(expr, builds_dir=builds_dir)
    load_expr(build_path)

    with contextlib.closing(sqlite3.connect(db_path)) as raw:
        ((n_main,),) = raw.execute("SELECT count(*) FROM main.users").fetchall()
    assert n_main == 1
    assert not any(Path(build_path).rglob("*.parquet"))


@pytest.mark.parametrize(
    "database",
    (
        pytest.param("temp", id="qualified"),
        pytest.param(None, id="unqualified"),
    ),
)
def test_temp_memory_sqlite_table_is_bundled(builds_dir, users_df, database):
    con = xo.sqlite.connect()
    con.create_table("users", users_df, temp=True)
    t = con.table("users", database=database)
    expr = t.filter(t.age > 30).select(t.user_id, t.name)

    build_path = build_expr(expr, builds_dir=builds_dir)

    assert_frame_equal(expr.execute(), load_expr(build_path).execute())
    assert any(Path(build_path).rglob("*.parquet"))


def test_file_sqlite_table_builds_off_connecting_thread(builds_dir, tmp_path, users_df):
    con = xo.sqlite.connect(str(tmp_path / "users.db"))
    t = con.create_table("users", users_df)
    expr = t.filter(t.age > 30).select(t.user_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        build_path = pool.submit(build_expr, expr, builds_dir=builds_dir).result()

    assert sorted(load_expr(build_path).execute().user_id) == [2, 4, 5]


@pytest.mark.parametrize(
    ("name", "database"),
    (
        pytest.param("USERS", None, id="name-case"),
        pytest.param("users", "MAIN", id="qualifier-case"),
    ),
)
def test_memory_sqlite_table_read_in_another_case_is_bundled(
    builds_dir, users_df, name, database
):
    con = xo.sqlite.connect()
    con.create_table("users", users_df)
    t = con.table(name, database=database)
    expr = t.filter(t.age > 30).select(t.user_id, t.name)

    build_path = build_expr(expr, builds_dir=builds_dir)

    assert_frame_equal(expr.execute(), load_expr(build_path).execute())
    assert any(Path(build_path).rglob("*.parquet"))


def test_file_duckdb_table_is_bundled(builds_dir, tmp_path, users_df):
    con = xo.duckdb.connect(str(tmp_path / "users.duckdb"))
    t = con.create_table("users", users_df)
    expr = t.filter(t.age > 30).select(t.user_id, t.name)

    build_path = build_expr(expr, builds_dir=builds_dir)

    assert_frame_equal(expr.execute(), load_expr(build_path).execute())
    assert any(Path(build_path).rglob("*.parquet"))


def test_build_pandas_backend(builds_dir, users_df):
    xo_con = xo.connect()
    pandas_con = xo.pandas.connect()
    t = xo_con.register(users_df, table_name="users")

    expected = (
        t.filter(t.age > 30)
        .select(t.user_id, t.name, t.age * 2)
        .into_backend(pandas_con, name="pandas_users")
    )
    actual = do_roundtrip_expr(expected, builds_dir=builds_dir)
    assert_frame_equal(xo.execute(expected), actual.execute())


def artifact_md5s(build_path):
    # one snapshot file per build artifact, so a normalization change shows up
    # as a diff of only the artifacts it touched
    return {
        f"{p.name}.md5": hashlib.md5(p.read_bytes()).hexdigest()
        for p in build_path.iterdir()
        if p.name != DumpFiles.build_metadata and p.is_file()
    }


@pytest.mark.slow(level=1)
@pytest.mark.snapshot_check
def test_build_file_stability_https(builds_dir, snapshot):
    def with_profile_idx(con, idx):
        profile = con._profile
        con._profile = profile.clone(idx=idx)
        return con

    con0 = with_profile_idx(xo.connect(), 0)
    con1 = with_profile_idx(xo.connect(), 1)
    con2 = with_profile_idx(xo.duckdb.connect(), 2)
    con3 = with_profile_idx(xo.connect(), 3)

    awards_players_path = "https://storage.googleapis.com/letsql-pins/awards_players/20240711T171119Z-886c4/awards_players.parquet"
    batting_path = "https://storage.googleapis.com/letsql-pins/batting/20240711T171118Z-431ef/batting.parquet"

    awards_players = xo.deferred_read_parquet(
        awards_players_path,
        con0,
        "awards_players",
    ).into_backend(con1, "awards_players_into")
    batting = xo.deferred_read_parquet(
        batting_path,
        con2,
        "batting",
    ).into_backend(con1, "batting_into")
    expr = (
        awards_players.join(batting, predicates=["playerID", "yearID", "lgID"])
        .into_backend(con3, "joined_into")
        .filter(xo._.G == 1)
    )
    build_path = build_expr(expr, builds_dir=builds_dir, debug=True)

    snapshot.assert_match_dir(artifact_md5s(build_path), "artifacts")

    # test that it also runs
    roundtrip_expr = load_expr(build_path)
    assert expr.execute().equals(roundtrip_expr.execute())


@pytest.mark.snapshot_check
def test_build_file_stability_local(
    builds_dir,
    parquet_dir,
    tmpdir,
    monkeypatch,
    snapshot,
):
    monkeypatch.chdir(tmpdir)

    def with_profile_idx(con, idx):
        profile = con._profile
        con._profile = profile.clone(idx=idx)
        return con

    batting_path = get_local_path(parquet_dir, "batting")
    awards_players_path = get_local_path(parquet_dir, "awards_players")

    con0 = with_profile_idx(xo.connect(), 0)
    con1 = with_profile_idx(xo.connect(), 1)
    con2 = with_profile_idx(xo.duckdb.connect(), 2)
    con3 = with_profile_idx(xo.connect(), 3)

    awards_players = xo.deferred_read_parquet(
        awards_players_path,
        con0,
        "awards_players",
        # we must hash based on content: inode stat is constantly updating
        normalize_method=normalize_read_path_md5sum,
    ).into_backend(con1, "awards_players_into")
    batting = xo.deferred_read_parquet(
        batting_path,
        con2,
        "batting",
        # we must hash based on content: inode stat is constantly updating
        normalize_method=normalize_read_path_md5sum,
    ).into_backend(con1, "batting_into")
    expr = (
        awards_players.join(batting, predicates=["playerID", "yearID", "lgID"])
        .into_backend(con3, "joined_into")
        .filter(xo._.G == 1)
    )
    # Lean build: relocate_reads (now default-on) would add a reads/ dir and
    # change every file hash; this test snapshots the non-relocated build (#2133).
    build_path = build_expr(
        expr, builds_dir=builds_dir, debug=True, relocate_reads=False
    )
    snapshot.assert_match_dir(artifact_md5s(build_path), "artifacts")

    # test that it also runs
    roundtrip_expr = load_expr(build_path)
    assert expr.execute().equals(roundtrip_expr.execute())


@pytest.mark.snapshot_check
def test_build_file_stability_and_relocatability(
    builds_dir, parquet_dir, tmpdir, monkeypatch, snapshot
):
    # path impacts node hash therefore path ***MUST*** be the same
    monkeypatch.chdir(tmpdir)

    path = get_local_path(parquet_dir, "awards_players")
    awards_players = xo.deferred_read_parquet(
        path,
        normalize_method=normalize_read_path_md5sum,
    )
    batting = xo.memtable(
        xo.connect().read_parquet(parquet_dir.joinpath("batting.parquet")).execute()
    )
    on = sorted(set(batting.columns).intersection(awards_players.columns))
    expr = awards_players.select(on).join(batting.select(on), predicates=on)

    # "relocatability" here means path-independence via md5 normalization, not the
    # relocate_reads bundling feature (now default-on) that would change hashes.
    build_dir = build_expr(
        expr,
        builds_dir=builds_dir,
        read_normalize_method=normalize_read_path_md5sum,
        relocate_reads=False,
    )
    snapshot.assert_match_dir(
        artifact_md5s(build_dir) | {"build_dir_name.txt": build_dir.name}, "artifacts"
    )

    # test that it also runs
    roundtrip_expr = load_expr(build_dir)
    (actual, expected) = (
        expr.execute().pipe(lambda t: t.sort_values(list(t.columns), ignore_index=True))
        for expr in (roundtrip_expr, expr)
    )
    assert actual.equals(expected)

    before = tuple(node.name for node in walk_nodes(rel.PhysicalTable, expr))
    assert all(map(get_uid_prefix, before))
    after = tuple(node.name for node in walk_nodes(rel.PhysicalTable, roundtrip_expr))
    assert not any(map(get_uid_prefix, after))


def test_build_pandas_backend_behind_into_backend(builds_dir, users_df):
    xo_con = xo.connect()
    pandas_con = xo.pandas.connect()
    t = xo_con.register(users_df, table_name="users")

    expected = (
        t.filter(t.age > 30)
        .into_backend(pandas_con, name="pandas_users")
        .select(xo._.user_id, xo._.name, xo._.age * 2)
    )
    actual = do_roundtrip_expr(expected, builds_dir=builds_dir)
    assert_frame_equal(xo.execute(expected), actual.execute())


def test_struct_field(builds_dir, tmpdir):
    path = pathlib.Path(tmpdir).joinpath("t.parquet")
    xo.memtable({"a": [{"b": 1, "c": "string"}]}).to_parquet(path)
    t = xo.deferred_read_parquet(
        path,
        xo.connect(),
        table_name="t",
    )
    expr = t.select(t.a.b.name("a-b"))
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    assert_frame_equal(expr.execute(), roundtrip_expr.execute())


def test_no_sql_or_deferred_when_debug_false(builds_dir):
    t = xo.memtable({"a": [1, 2, 3]})
    expr = t.filter(t.a > 1)
    build_path = build_expr(expr, builds_dir=builds_dir, debug=False)
    assert not os.path.exists(build_path / DumpFiles.sql)
    assert not os.path.exists(build_path / DumpFiles.deferred_reads)


def test_into_backend_with_array_filter(builds_dir):
    duckdb_con = xo.duckdb.connect()

    t = duckdb_con.create_table("array_types", array_types_df)
    expr = t.mutate(filtered=t.x.filter(xo._ > 1)).cache(
        SourceCache.from_kwargs(source=xo.connect())
    )
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir, debug=False)
    assert_frame_equal(expr.execute(), roundtrip_expr.execute())
    assert {"duckdb", "xorq_datafusion"}.intersection(
        source.name for source in find_all_sources(roundtrip_expr)
    )


def test_roundtrip_parquet_snapshot_cache(builds_dir, tmp_path, users_df):
    original = xo.connect()
    ddb = xo.duckdb.connect()

    cache = ParquetSnapshotCache.from_kwargs(source=ddb, relative_path=tmp_path)

    # a name of its own: a loaded build's session outlives the test (it is
    # pinned by translate_from_yaml's cache), and these keys are otherwise one
    t = original.register(users_df, table_name="users_parquet")
    expr = t.filter(t.age > 30).select(t.user_id, t.name, t.age * 2).cache(cache=cache)
    expected = xo.execute(expr)
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    # the loaded build rehydrates the table into a session of its own, and a
    # snapshot key names it by name, not session: one process may hold only
    # one live session's table under that key
    del original, t, expr
    assert_frame_equal(expected, roundtrip_expr.execute())


def test_roundtrip_parquet_ttl_snapshot_cache(builds_dir, tmp_path, users_df):
    original = xo.connect()
    ddb = xo.duckdb.connect()

    cache = ParquetTTLSnapshotCache.from_kwargs(
        source=ddb, relative_path=tmp_path, ttl=datetime.timedelta(hours=2)
    )

    # a name of its own: a loaded build's session outlives the test (it is
    # pinned by translate_from_yaml's cache), and these keys are otherwise one
    t = original.register(users_df, table_name="users_ttl")
    expr = t.filter(t.age > 30).select(t.user_id, t.name, t.age * 2).cache(cache=cache)
    expected = xo.execute(expr)
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    # the loaded build rehydrates the table into a session of its own, and a
    # snapshot key names it by name, not session: one process may hold only
    # one live session's table under that key
    del original, t, expr
    assert_frame_equal(expected, roundtrip_expr.execute())


def test_roundtrip_source_snapshot_cache(builds_dir, users_df):
    original = xo.connect()

    cache = SourceSnapshotCache.from_kwargs(source=xo.connect())

    # a name of its own: a loaded build's session outlives the test (it is
    # pinned by translate_from_yaml's cache), and these keys are otherwise one
    t = original.register(users_df, table_name="users_source")
    expr = t.filter(t.age > 30).select(t.user_id, t.name, t.age * 2).cache(cache=cache)
    expected = xo.execute(expr)
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    # the loaded build rehydrates the table into a session of its own, and a
    # snapshot key names it by name, not session: one process may hold only
    # one live session's table under that key
    del original, t, expr
    assert_frame_equal(expected, roundtrip_expr.execute())


def test_generated_name_sanitization_parquet(
    builds_dir,
    parquet_dir,
    tmpdir,
    monkeypatch,
    snapshot,
):
    monkeypatch.chdir(tmpdir)

    batting_path = get_local_path(parquet_dir, "batting")
    expr = xo.deferred_read_parquet(batting_path)
    # Lean build: relocate_reads (now default-on) would change the build name
    # hash; this test snapshots the non-relocated name (see #2133).
    build_path = build_expr(
        expr,
        builds_dir=builds_dir,
        read_normalize_method=normalize_read_path_md5sum,
        relocate_reads=False,
    )
    loaded = load_expr(build_path)

    assert (expr_name := expr.op().name) != (build_name := loaded.op().name)
    assert get_uid_prefix(expr_name)
    assert not get_uid_prefix(build_name)
    snapshot.assert_match(build_name, "parquet-build-name.txt")


def test_generated_name_sanitization_memtable(
    builds_dir,
    parquet_dir,
    snapshot,
):
    df = xo.deferred_read_parquet(parquet_dir.joinpath("batting.parquet")).execute()
    expr = xo.memtable(df.sort_values(list(df.columns)))
    build_path = build_expr(expr, builds_dir=builds_dir)
    loaded = load_expr(build_path)

    assert (expr_name := expr.op().name) != (build_name := loaded.op().name)
    assert get_uid_prefix(expr_name)
    assert not get_uid_prefix(build_name)
    snapshot.assert_match(build_name, "memory-build-name.txt")


def test_memtable_cache_key_stable_across_roundtrip(builds_dir, tmp_path):
    cache = ParquetSnapshotCache.from_kwargs(relative_path=tmp_path / "cache")
    expr = xo.memtable({"x": [1, 2, 3]}).cache(cache=cache)

    # ExprDumper sanitizes names before building; replicate that here
    sanitized = _sanitize_generated_names(expr, normalize_method=None)
    build_path = build_expr(expr, builds_dir=builds_dir)
    loaded = load_expr(build_path)

    def cache_key(e):
        (cn,) = walk_nodes((CachedNode,), e)
        return cn.cache.calc_key(cn.parent)

    assert cache_key(sanitized) == cache_key(loaded)


def test_memtable_creates_same_key(builds_dir, tmp_path):
    # The cache file written by the sanitized original expr and the cache file
    # written by the loaded expr must have the same filename — confirming the
    # key is stable across the build/load roundtrip.
    cache_path = tmp_path / "cache"
    cache = ParquetSnapshotCache.from_kwargs(relative_path=cache_path)
    expr = xo.memtable({"x": [1, 2, 3]}).cache(cache=cache)

    # Sanitize names the same way ExprDumper does before building
    sanitized = _sanitize_generated_names(expr, normalize_method=None)
    build_path = build_expr(expr, builds_dir=builds_dir)

    # Execute the sanitized expr — writes the cache file
    sanitized.execute()
    original_files = set(cache_path.glob("*.parquet"))
    assert original_files, "sanitized exec did not create a cache file"

    # Load and execute — must hit the same cache file, not create a new one
    loaded = load_expr(build_path)
    loaded.execute()
    loaded_files = set(cache_path.glob("*.parquet"))

    assert original_files == loaded_files, (
        f"key mismatch: sanitized created {[f.name for f in original_files]}, "
        f"loaded added {[f.name for f in loaded_files - original_files]}"
    )


def test_pandas_memtable_comparison(builds_dir):
    df = pd.DataFrame({"a": [1]})
    expr = xo.memtable(df, name="name")
    expr2 = xo.memtable(df, name="name")
    joined = expr.join(expr2, predicates="a")
    xo.build_expr(joined, builds_dir=builds_dir)


def test_pyarrow_memtable_comparison(builds_dir):
    table = pa.table({"a": [1]})
    expr = xo.memtable(table, name="name")
    expr2 = xo.memtable(table, name="name")
    joined = expr.join(expr2, predicates="a")
    xo.build_expr(joined, builds_dir=builds_dir)


def test_polars_memtable_comparison(builds_dir):
    pl = pytest.importorskip("polars")

    df = pl.DataFrame({"a": [1]})
    expr = xo.memtable(df, name="name")
    expr2 = xo.memtable(df, name="name")
    joined = expr.join(expr2, predicates="a")
    xo.build_expr(joined, builds_dir=builds_dir)


def make_lahman_parquet_dir(tmp_dir: pathlib.Path, n_rows: int = 1_000) -> pathlib.Path:
    parquet_dir = tmp_dir / "lahman_parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    player_ids = [f"player{i:04d}" for i in range(n_rows)]
    years = [1990 + (i % 30) for i in range(n_rows)]
    teams = [f"T{i % 20:02d}" for i in range(n_rows)]

    pd.DataFrame(
        {
            "playerID": player_ids,
            "nameFirst": [f"First{i}" for i in range(n_rows)],
            "nameLast": [f"Last{i}" for i in range(n_rows)],
        }
    ).to_parquet(parquet_dir / "people.parquet", index=False)

    pd.DataFrame(
        {
            "playerID": player_ids,
            "yearID": years,
            "teamID": teams,
            "salary": [100_000 + i * 500 for i in range(n_rows)],
        }
    ).to_parquet(parquet_dir / "salaries.parquet", index=False)

    pd.DataFrame(
        {
            "playerID": player_ids,
            "yearID": years,
            "teamID": teams,
            "POS": [
                ["P", "C", "1B", "2B", "SS", "3B", "LF", "CF", "RF"][i % 9]
                for i in range(n_rows)
            ],
        }
    ).to_parquet(parquet_dir / "fielding.parquet", index=False)

    return parquet_dir


def make_multi_join_expr(parquet_dir: pathlib.Path):
    pg = xo.postgres.connect_examples()
    batting = pg.table("batting")
    pg_backend = batting._find_backend()

    local = xo.connect()

    people = deferred_read_parquet(
        parquet_dir / "people.parquet", local, table_name="people"
    )
    salaries = deferred_read_parquet(
        parquet_dir / "salaries.parquet", local, table_name="salaries"
    )
    fielding = deferred_read_parquet(
        parquet_dir / "fielding.parquet", local, table_name="fielding"
    )

    people_pg = people[["playerID", "nameFirst", "nameLast"]].into_backend(pg_backend)
    salaries_pg = salaries[["playerID", "yearID", "teamID", "salary"]].into_backend(
        pg_backend
    )
    fielding_pg = fielding[["playerID", "yearID", "teamID", "POS"]].into_backend(
        pg_backend
    )

    with_names = (
        batting.filter(batting.AB > 0)
        .join(people_pg, predicates="playerID", how="left")
        .drop("playerID_right")
    )
    with_salary = with_names.join(
        salaries_pg,
        predicates=["playerID", "yearID", "teamID"],
        how="left",
    ).drop("playerID_right", "yearID_right", "teamID_right")
    return with_salary.join(
        fielding_pg,
        predicates=["playerID", "yearID", "teamID"],
        how="left",
    ).drop("playerID_right", "yearID_right", "teamID_right")


@pytest.mark.examples_remote
def test_multi_join_expr_yaml_line_count(tmp_path, builds_dir):
    parquet_dir = make_lahman_parquet_dir(tmp_path)
    expr = make_multi_join_expr(parquet_dir)
    build_path = build_expr(expr, builds_dir=builds_dir)
    expr_yaml_path = build_path / DumpFiles.expr
    line_count = len(expr_yaml_path.read_text().splitlines())
    assert line_count < 1300, f"expr.yaml has {line_count} lines (expected < 1300)"


def test_build_expr_kind_source(tmp_path):
    expr = xo.memtable({"a": [1, 2, 3]})
    build_dir = build_expr(expr, builds_dir=tmp_path)
    entry = json.loads((build_dir / DumpFiles.expr_metadata).read_text())
    assert entry["kind"] == ExprKind.Source
    assert "schema_out" in entry
    assert "schema_in" not in entry


def test_build_expr_kind_bound(tmp_path):
    expr = xo.memtable({"a": [1, 2, 3]}).filter(xo._.a > 1)
    build_dir = build_expr(expr, builds_dir=tmp_path)
    entry = json.loads((build_dir / DumpFiles.expr_metadata).read_text())
    assert entry["kind"] == ExprKind.Expr
    assert "schema_out" in entry
    assert "schema_in" not in entry


def test_build_lineage_hashes_relations_as_expr_yaml_does(tmp_path: Path) -> None:
    # Lineage hashes the graph expr.yaml stores, in the translation that wrote
    # it: an in-memory table is stored as a Read of the bundled parquet, so
    # lineage shows that Read, and every relation's node_hash is expr.yaml's.
    expr = (
        xo.memtable({"a": [1, 2, 3], "b": [4, 5, 6]})
        .filter(xo._.a > 1)
        .into_backend(xo.duckdb.connect())
        .select("b")
    )
    build_dir = build_expr(expr, builds_dir=tmp_path)
    doc = yaml12.parse_yaml((build_dir / DumpFiles.expr).read_text())
    yaml_hashes = {
        node[NodeKey.node_hash] for node in doc["definitions"]["nodes"].values()
    }
    lineage = json.loads((build_dir / DumpFiles.expr_metadata).read_text())["lineage"]

    def is_relation(name: str) -> bool:
        cls = getattr(rel, name, None) or getattr(xorq.expr.relations, name, None)
        return isinstance(cls, type) and issubclass(cls, rel.Relation)

    relations = [n for n in lineage["nodes"] if is_relation(n["type"])]
    assert len(relations) >= 4
    assert {n["node_hash"] for n in relations} <= yaml_hashes
    leaves = [n for n in relations if n["type"] in ("Read", "InMemoryTable")]
    assert [(n["type"], n.get("boundary_kind")) for n in leaves] == [
        ("Read", "ingestion")
    ]
    # the bundled parquet is named by its build-relative path, as in expr.yaml,
    # never by the build's temporary dir: two builds write the same sidecar
    [read] = leaves
    relative = read["read_kwargs"]["read_path"]
    assert not Path(relative).is_absolute()
    assert read["path_or_uri"] == read["read_kwargs"]["hash_path"] == relative
    assert str(tmp_path) not in (build_dir / DumpFiles.expr_metadata).read_text()


def _lineage_nodes(build_dir: Path) -> list[dict]:
    meta = json.loads((build_dir / DumpFiles.expr_metadata).read_text())
    return meta["lineage"]["nodes"]


def test_build_lineage_reuses_the_expr_yaml_translation(
    tmp_path: Path, monkeypatch
) -> None:
    # The build translates its graph once, for expr.yaml, and lineage hashes
    # relations out of that same TranslationContext. Translating again in a
    # fresh context is the cost this avoids, and the context is what makes
    # lineage's node_hash expr.yaml's.
    yaml_contexts = []
    lineage_contexts = []
    to_yaml = YamlExpressionTranslator.to_yaml
    extract = lineage_utils.extract_lineage_dag

    def recording_to_yaml(expr, profiles=(), cache_dir=None, context=None):
        yaml_contexts.append(context)
        return to_yaml(expr, profiles, cache_dir, context)

    def recording_extract(expr, context=None, **kwargs):
        lineage_contexts.append(context)
        return extract(expr, context=context, **kwargs)

    monkeypatch.setattr(
        YamlExpressionTranslator, "to_yaml", staticmethod(recording_to_yaml)
    )
    monkeypatch.setattr(lineage_utils, "extract_lineage_dag", recording_extract)

    build_expr(xo.memtable({"a": [1, 2]}).filter(xo._.a > 1), builds_dir=tmp_path)

    [yaml_context] = yaml_contexts
    [lineage_context] = lineage_contexts
    assert isinstance(yaml_context, TranslationContext)
    assert lineage_context is yaml_context


def test_build_lineage_names_a_bundled_file_by_its_original_location(
    tmp_path: Path,
) -> None:
    # A relocated local read is stored as a Read of its bundled copy under
    # reads/; lineage shows that bundled path, and the file's original
    # location beside it.
    parquet_path = tmp_path / "source.parquet"
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(parquet_path)
    t = deferred_read_parquet(parquet_path, xo.connect(), table_name="src")
    build_dir = build_expr(
        t.filter(t.a > 1), builds_dir=tmp_path / "builds", relocate_reads=True
    )

    [read] = [n for n in _lineage_nodes(build_dir) if n["type"] == "Read"]

    assert read["path_or_uri"].startswith("reads/")
    assert read["read_kwargs"]["hash_path"] == read["path_or_uri"]
    assert read["original_location"] == str(parquet_path)
    assert read["table_name"] == "src"


def test_build_lineage_of_a_bundled_memtable_names_no_original_location(
    tmp_path: Path,
) -> None:
    build_dir = build_expr(
        xo.memtable({"a": [1, 2]}, name="people").filter(xo._.a > 1),
        builds_dir=tmp_path,
    )

    [read] = [n for n in _lineage_nodes(build_dir) if n["type"] == "Read"]

    assert read["path_or_uri"].startswith("memtables/")
    assert "original_location" not in read
    assert read["table_name"] == "people"


def test_build_lineage_shows_twin_tables_once_by_node_hash(
    tmp_path: Path,
) -> None:
    # Two in-memory tables with the same name and contents, on two
    # connections, bundle to one parquet, and expr.yaml stores them as one
    # Read. The two RemoteTables stay two definitions, so they load as two
    # tables, but the ordinal that names the second apart is no part of its
    # node_hash: both share one, and lineage, keyed by node_hash, shows one.
    con = xo.connect()
    left = xo.connect().create_table("dup", pa.table({"k": [1, 2]}))
    right = xo.connect().create_table("dup", pa.table({"k": [1, 2]}))
    expr = left.into_backend(con).join(right.into_backend(con), "k")
    assert len(walk_nodes(RemoteTable, expr)) == 2

    build_dir = build_expr(expr, builds_dir=tmp_path)

    stored = yaml12.parse_yaml((build_dir / DumpFiles.expr).read_text())["definitions"][
        "nodes"
    ].values()
    remote_hashes = [n["node_hash"] for n in stored if n["op"] == "RemoteTable"]
    types = [n["type"] for n in _lineage_nodes(build_dir)]
    assert len(remote_hashes) == 2
    assert len(set(remote_hashes)) == 1
    assert types.count("Read") == 1
    assert types.count("RemoteTable") == 1


def test_build_expr_kind_partial(tmp_path):
    t = xo.table(schema={"a": "int64"})
    expr = t.filter(t.a > 0)
    build_dir = build_expr(expr, builds_dir=tmp_path)
    entry = json.loads((build_dir / DumpFiles.expr_metadata).read_text())
    assert entry["kind"] == ExprKind.UnboundExpr
    assert "schema_out" in entry
    assert "schema_in" in entry
    assert entry["schema_in"] == {"a": "int64"}


def test_extract_sql_queries_binds_non_none_defaults() -> None:
    """Params with non-None defaults are bound into the generated SQL."""
    threshold = xo.param("threshold", "float64", default=1.0)
    t = xo.table(schema={"x": "float64"})
    expr = t.filter(t.x > threshold)
    result = _extract_sql_queries(expr, ExprKind.UnboundExpr)
    assert len(result) == 1
    assert "1.0" in result[0][2]


def _param_behind_remote_table(default):
    """The expression from GH #2374: a filter on a param, then an into_backend seam."""
    con = xo.connect()
    t = con.create_table(
        "t",
        pd.DataFrame({"d": pd.to_datetime(["2026-08-15", "2026-09-15"]), "v": [1, 2]}),
    )
    start = xo.param("start", "string", default=default)
    filtered = t.filter(t.d >= start.cast("timestamp"))
    return filtered.into_backend(xo.connect(), "seam")


def test_build_param_default_behind_remote_table(tmp_path: pathlib.Path) -> None:
    """A defaulted param behind into_backend builds, with the default bound into
    the SQL recorded for the remote expression."""
    build_dir = build_expr(
        _param_behind_remote_table("2026-09-01"), builds_dir=tmp_path
    )
    entry = json.loads((build_dir / DumpFiles.expr_metadata).read_text())
    assert any("2026-09-01" in sql for _, _, sql in entry["sql_queries"])


def test_build_param_without_default_behind_remote_table(
    tmp_path: pathlib.Path,
) -> None:
    """A required param behind into_backend still builds: SQL extraction is
    best-effort metadata, so it warns and records no queries."""
    with pytest.warns(UserWarning, match="Failed to extract SQL queries"):
        build_dir = build_expr(
            _param_behind_remote_table(_MISSING), builds_dir=tmp_path
        )
    entry = json.loads((build_dir / DumpFiles.expr_metadata).read_text())
    assert "sql_queries" not in entry
    assert entry["params"] == [{"param_name": "start", "type": "string"}]


def test_extract_sql_queries_records_relations(parquet_dir: pathlib.Path) -> None:
    """Each query carries the relations it references, so consumers (e.g. the
    TUI SQL DAG) can order queries without parsing SQL text."""
    con = xo.connect()
    awards_players = deferred_read_parquet(
        parquet_dir / "awards_players.parquet", con=con
    )
    batting = deferred_read_parquet(parquet_dir / "batting.parquet", con=con)
    expr = awards_players.join(batting, predicates=["playerID", "yearID", "lgID"])

    result = _extract_sql_queries(expr, ExprKind.Expr)
    by_name = {name: relations for name, _, _, relations in result}
    read_names = set(by_name) - {"main"}
    assert read_names, "expected one query per deferred read"
    assert read_names <= set(by_name["main"])
    assert all(by_name[name] == (name,) for name in read_names)


def test_extract_sql_queries_unbound_records_relations(
    parquet_dir: pathlib.Path,
) -> None:
    """The UnboundExpr branch records source relations like every other kind,
    so consumers can tell "no sources" from "not recorded"."""
    con = xo.connect()
    batting = deferred_read_parquet(parquet_dir / "batting.parquet", con=con)
    t = xo.table({"playerID": "string"}, name="unbound_t")
    expr = batting.join(t, predicates=["playerID"])

    ((name, _, _, relations),) = _extract_sql_queries(expr, ExprKind.UnboundExpr)
    assert name == "main"
    assert any(r.startswith("ibis_xorq-read_parquet") for r in relations)


def test_sql_query_deps_rules() -> None:
    """Edges come only from references to other recorded queries: a query's
    own name (deferred reads list themselves), plain source tables, and the
    synthetic "main" root key are never edges."""
    sqls = (
        ("main", "duckdb", "SELECT 1", ("r1", "batting", "main")),
        ("r1", "duckdb", "SELECT 2", ("r1", "main")),
    )
    assert sql_query_deps(sqls) == {"main": frozenset({"r1"}), "r1": frozenset()}


def test_expr_metadata_sql_queries_tolerates_pre_relations_entries() -> None:
    """Metadata written before relations were recorded has 3-element
    sql_queries entries; they parse with empty relations and round-trip."""
    meta = ExprMetadata.from_dict(
        {
            "kind": "expr",
            "schema_out": {"a": "int64"},
            "sql_queries": [["main", "duckdb", "SELECT 1"]],
        }
    )
    assert meta.sql_queries == (("main", "duckdb", "SELECT 1", ()),)
    assert ExprMetadata.from_dict(meta.to_dict()).sql_queries == meta.sql_queries


def test_expr_metadata_serializes_relations_out_of_band() -> None:
    """sql_queries entries stay [name, engine, sql] on disk, the shape readers
    that predate relations unpack; relations round-trip through the parallel
    sql_relations key those readers ignore."""
    meta = ExprMetadata.from_dict(
        {
            "kind": "expr",
            "schema_out": {"a": "int64"},
            "sql_queries": [["main", "duckdb", "SELECT 1", ["r1"]]],
        }
    )
    data = meta.to_dict()
    assert data["sql_queries"] == [["main", "duckdb", "SELECT 1"]]
    assert data["sql_relations"] == {"main": ["r1"]}
    assert ExprMetadata.from_dict(data).sql_queries == meta.sql_queries


def test_expr_metadata_normalizes_legacy_sql_queries_on_construction() -> None:
    """3-element entries are padded by the field converter at every
    construction boundary, so evolve/direct construction cannot smuggle in
    tuples that crash consumers (to_dict, the TUI match arms) far from the
    construction site."""
    meta = ExprMetadata.from_dict({"kind": "expr", "schema_out": {"a": "int64"}})
    evolved = evolve(meta, sql_queries=(("main", "duckdb", "SELECT 1"),))
    assert evolved.sql_queries == (("main", "duckdb", "SELECT 1", ()),)
    assert evolved.to_dict()["sql_queries"] == [["main", "duckdb", "SELECT 1"]]


def test_expr_metadata_sql_queries_degrades_on_malformed_entries() -> None:
    """A malformed sidecar (hand edit, merge-conflict damage, foreign writer)
    degrades to fewer/relation-less queries instead of making the whole
    catalog entry unreadable: entries too short to name a query are dropped,
    and null or scalar relations read as no relations (never per-character
    tuples)."""
    meta = ExprMetadata.from_dict(
        {
            "kind": "expr",
            "schema_out": {"a": "int64"},
            "sql_queries": [
                ["truncated"],
                ["q1", "duckdb", "SELECT 1", None],
                ["q2", "duckdb", "SELECT 2", "batting"],
                ["q3", "duckdb", "SELECT 3"],
            ],
            "sql_relations": {"q3": None},
        }
    )
    assert meta.sql_queries == (
        ("q1", "duckdb", "SELECT 1", ()),
        ("q2", "duckdb", "SELECT 2", ()),
        ("q3", "duckdb", "SELECT 3", ()),
    )


def test_loaded_sklearn_estimator_refits_with_list_params(
    tmp_path: pathlib.Path,
) -> None:
    """yaml freezes list params into tuples; the loaded estimator must give
    back lists where sklearn validates for one and keep tuple params."""
    sk_compose = pytest.importorskip("sklearn.compose")
    sk_pipeline = pytest.importorskip("sklearn.pipeline")
    sk_preprocessing = pytest.importorskip("sklearn.preprocessing")

    table = xo.memtable({"c": ["x", "y", "x"], "n": [1.0, 2.0, 3.0], "t": [0, 1, 0]})
    sk = sk_pipeline.Pipeline(
        [
            (
                "columns",
                sk_compose.ColumnTransformer(
                    [
                        (
                            "cat",
                            sk_preprocessing.OneHotEncoder(categories=[["x", "y"]]),
                            ["c"],
                        ),
                        (
                            "num",
                            sk_preprocessing.MinMaxScaler(feature_range=(0, 2)),
                            ["n"],
                        ),
                    ]
                ),
            )
        ]
    )
    fitted = xo.Pipeline.from_instance(sk).fit(table, features=("c", "n"), target="t")
    expr = fitted.transform(table)

    loaded = load_expr(build_expr(expr, builds_dir=tmp_path))

    rebuilt = get_outermost_pipeline(loaded)
    df = table.execute()[["c", "n"]]
    assert rebuilt.fit(df).transform(df).shape == (3, 3)


def test_read_kwargs_contains_hash_path_and_read_path(builds_dir):
    t = xo.memtable({"a": [1, 2], "b": [3, 4]})
    build_path = build_expr(t, builds_dir=builds_dir)
    expr_text = build_path.joinpath(DumpFiles.expr).read_text()
    loaded_yaml = yaml12.parse_yaml(expr_text)
    loaded = load_expr(build_path, raise_on_unbound=False)

    # Node defs are keyed by NodeKey members, and _to_yaml_safe passes keys
    # through untouched: pin that yaml12 writes a str subclass as a plain,
    # untagged scalar so a dependency bump cannot silently tag them.
    assert re.search(rf"^\s*{NodeKey.read_kwargs}:$", expr_text, re.MULTILINE)
    assert re.search(rf"^\s*{NodeKey.op}: Read$", expr_text, re.MULTILINE)
    assert not re.search(r"^\s*!", expr_text, re.MULTILINE)

    reads = tuple(walk_nodes((Read,), loaded))
    assert not reads, "deferred reads should be converted to memtables after load"

    # inspect the YAML directly to verify both keys are serialized
    def find_read_kwargs(d):
        match d:
            case {"op": "Read", "read_kwargs": rk}:
                return [rk]
            case dict():
                return [rk for v in d.values() for rk in find_read_kwargs(v)]
            case list():
                return [rk for v in d for rk in find_read_kwargs(v)]
            case _:
                return []

    all_read_kwargs = find_read_kwargs(loaded_yaml)
    assert all_read_kwargs

    for rk_list in all_read_kwargs:
        kw = dict(rk_list)
        assert "hash_path" in kw, f"missing hash_path in {kw}"
        assert "read_path" in kw, f"missing read_path in {kw}"
        hash_path = pathlib.Path(kw["hash_path"])
        read_path = pathlib.Path(kw["read_path"])
        assert not read_path.is_absolute(), f"read_path should be relative: {read_path}"
        assert hash_path.name == read_path.name


def test_roundtrip_database_table_preserves_node_type(builds_dir, users_df):
    """Roundtripping a con.register() expression must produce DatabaseTable, not Read or InMemoryTable."""
    con = xo.connect()
    t = con.register(users_df, table_name="users")
    expr = t.filter(t.age > 30).select(t.user_id, t.name)

    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)

    reads = tuple(walk_nodes((Read,), roundtrip_expr))
    assert not reads, "roundtripped database_table should not contain Read nodes"

    inmem = tuple(walk_nodes((rel.InMemoryTable,), roundtrip_expr))
    assert not inmem, (
        "roundtripped database_table should not contain InMemoryTable nodes"
    )

    dts = tuple(
        n
        for n in walk_nodes((rel.DatabaseTable,), roundtrip_expr)
        if type(n) is rel.DatabaseTable
    )
    assert dts, "roundtripped database_table should contain a DatabaseTable node"


def _make_three_table_join(tables, order):
    """Build a three-way join chain: order[0].join(order[1]).select(order[1]).join(order[2]).select(order[2])."""
    first, second, third = (tables[i] for i in order)
    return (
        first.join(second, second.columns)
        .select(second)
        .join(third, third.columns)
        .select(third)
    )


@pytest.fixture
def three_tables_mixed():
    """Return (database_table, deferred_read, memtable) sharing the same data."""
    tf = tempfile.NamedTemporaryFile(suffix=".csv")
    pathlib.Path(tf.name).write_text("a,b\n1,2\n3,4")
    con = xo.connect()
    t0 = con.read_csv(tf.name, table_name="t0")
    t1 = xo.deferred_read_csv(tf.name, con=con, table_name="t1")
    t2 = xo.memtable(t1.execute(), name="t2")
    yield (t0, t1, t2), tf


@pytest.mark.parametrize(
    "order",
    tuple(itertools.permutations(range(3))),
    ids=lambda o: "-".join(f"t{i}" for i in o),
)
def test_join_order_permutations_build_roundtrip(builds_dir, three_tables_mixed, order):
    """build_expr / load_expr roundtrip works for every join ordering of
    (database_table, deferred_read, memtable)."""
    tables, _ = three_tables_mixed
    expr = _make_three_table_join(tables, order)
    expected = expr.execute()

    build_path = build_expr(expr, builds_dir=builds_dir)
    roundtrip_expr = load_expr(build_path)
    actual = roundtrip_expr.execute()

    assert_frame_equal(
        actual.sort_values(list(actual.columns), ignore_index=True),
        expected.sort_values(list(expected.columns), ignore_index=True),
    )


@pytest.mark.uv_export
@pytest.mark.parametrize(
    "order",
    tuple(itertools.permutations(range(3))),
    ids=lambda o: "-".join(f"t{i}" for i in o),
)
def test_join_order_permutations_catalog_roundtrip(
    tmp_path: pathlib.Path, three_tables_mixed: tuple, order: tuple
) -> None:
    """Catalog add / entry.expr roundtrip works for every join ordering of
    (database_table, deferred_read, memtable)."""
    repo = Catalog.init_repo_path(tmp_path / f"repo-{''.join(map(str, order))}")
    catalog = Catalog(backend=GitBackend(repo=repo))

    tables, _ = three_tables_mixed
    expr = _make_three_table_join(tables, order)
    expected = expr.execute()

    entry = catalog.add(expr)
    roundtrip_expr = entry.expr
    actual = roundtrip_expr.execute()

    assert_frame_equal(
        actual.sort_values(list(actual.columns), ignore_index=True),
        expected.sort_values(list(expected.columns), ignore_index=True),
    )


def _build_fitted_pipeline_entry(catalog):
    """Build a FittedPipeline predict entry exercising the tokenize side-channel.
    Returns the ``preds`` entry."""
    from xorq.catalog.bind import bind  # noqa: PLC0415
    from xorq.vendor.ibis.expr import operations as ops  # noqa: PLC0415

    sk_pipeline = pytest.importorskip("sklearn.pipeline")
    sk_preprocessing = pytest.importorskip("sklearn.preprocessing")
    sk_linear_model = pytest.importorskip("sklearn.linear_model")

    training = catalog.add(
        xo.memtable({"f": [1.0, 2.0, 3.0, 4.0], "t": [0.0, 0.0, 1.0, 1.0]}),
        aliases=("training",),
    )
    scoring = catalog.add(
        xo.memtable({"f": [1.5, 2.5], "t": [0.0, 1.0]}),
        aliases=("scoring",),
    )
    unbound = ops.UnboundTable(name="p", schema=training.expr.schema()).to_expr()
    identity = catalog.add(unbound.select("f", "t"), aliases=("identity",))
    sk = sk_pipeline.make_pipeline(
        sk_preprocessing.StandardScaler(),
        sk_linear_model.LinearRegression(),
    )
    pipeline = xo.Pipeline.from_instance(sk)
    fitted = pipeline.fit(bind(training, identity), features=("f",), target="t")
    predict_expr = fitted.predict(bind(scoring, identity))
    _ = scoring  # referenced in predict_expr graph; silence unused-warnings
    return catalog.add(predict_expr, aliases=("preds",))


@pytest.mark.uv_export
def test_tokenize_survives_side_channel_read(tmp_path: pathlib.Path) -> None:
    """Canonical repro: the FittedPipeline UDF closure hosts a pre-d2m Expr
    whose Read has a catalog-relative `hash_path`. Before Plan B,
    ``normalize_read`` would raise NotImplementedError on that path. With
    ``read_path`` preferred, tokenize goes through the stable content-addressed
    key."""
    repo = Catalog.init_repo_path(tmp_path / "repo")
    catalog = Catalog(backend=GitBackend(repo=repo))
    preds = _build_fitted_pipeline_entry(catalog)

    token = tokenize(preds.lazy_expr)
    assert isinstance(token, str) and token


@pytest.mark.uv_export
def test_tokenize_stable_across_reload(tmp_path: pathlib.Path) -> None:
    """Loading the same catalog entry twice produces distinct extract tempdirs
    (`xorq-catalog-*`), so `hash_path` differs between reloads. The stable,
    catalog-relative `read_path` must make the tokens match anyway."""
    repo = Catalog.init_repo_path(tmp_path / "repo")
    catalog = Catalog(backend=GitBackend(repo=repo))
    preds = _build_fitted_pipeline_entry(catalog)

    load1 = preds.lazy_expr
    load2 = preds.lazy_expr
    assert load1 is not load2
    assert tokenize(load1) == tokenize(load2)


def test_tokenize_non_catalog_read_unchanged(parquet_dir):
    """User-created `deferred_read_parquet` has no `read_path` kwarg and must
    keep taking the existing `hash_path` branch (path-existence check +
    content-md5sum). Non-catalog Reads are unaffected by Plan B."""
    parquet_path = parquet_dir / "awards_players.parquet"
    backend = xo.duckdb.connect()
    t = deferred_read_parquet(parquet_path, backend, table_name="awards_players")

    reads = tuple(walk_nodes((Read,), t))
    assert reads, "deferred_read_parquet must produce a Read"
    assert "read_path" not in dict(reads[0].read_kwargs)

    assert tokenize(t) == tokenize(t)


def test_tokenize_missing_path_still_raises(parquet_dir):
    """A Read without `read_path` whose `hash_path` is a bogus relative path
    must still raise FileNotFoundError. The read_path-preferring branch only
    kicks in when the catalog contract is in effect."""
    parquet_path = parquet_dir / "awards_players.parquet"
    backend = xo.duckdb.connect()
    t = deferred_read_parquet(parquet_path, backend, table_name="awards_players")
    op = t.op()
    bogus = tuple(
        (k, "memtables/does-not-exist.parquet" if k == "hash_path" else v)
        for k, v in op.read_kwargs
    )
    bad = op.__recreate__(
        dict(zip(op.__argnames__, op.__args__)) | {"read_kwargs": bogus}
    )

    with pytest.raises(FileNotFoundError, match="memtables/does-not-exist"):
        tokenize(bad.to_expr())


@pytest.fixture
def sample_parquet(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3]}), path)
    return path


def test_relocatable_read_parquet(
    builds_dir: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A relocatable Read should survive deletion of the original file."""
    table = pa.table({"x": [1, 2, 3], "y": [4, 5, 6]})
    parquet_path = tmp_path / "input.parquet"
    pq.write_table(table, parquet_path)

    t = deferred_read_parquet(parquet_path, relocatable=True)
    expr = t.filter(t.x > 1)
    build_path = build_expr(expr, builds_dir=builds_dir)

    reads_dir = build_path / "reads"
    assert reads_dir.exists(), "reads/ directory should be created"
    parquet_files = list(reads_dir.glob("*.parquet"))
    assert len(parquet_files) == 1

    parquet_path.unlink()

    loaded = load_expr(build_path)
    result = loaded.execute()
    assert len(result) == 2
    assert list(result.x) == [2, 3]


def test_relocatable_read_via_relocate_reads_flag(
    builds_dir: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """--relocate-reads should bundle even non-relocatable Read nodes."""
    table = pa.table({"a": [10, 20], "b": [30, 40]})
    parquet_path = tmp_path / "data.parquet"
    pq.write_table(table, parquet_path)

    t = deferred_read_parquet(parquet_path)
    build_path = build_expr(t, builds_dir=builds_dir, relocate_reads=True)

    reads_dir = build_path / "reads"
    assert reads_dir.exists()
    assert list(reads_dir.glob("*.parquet"))

    parquet_path.unlink()

    loaded = load_expr(build_path)
    result = loaded.execute()
    assert len(result) == 2


def test_relocatable_read_csv(builds_dir: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """A CSV Read with relocatable=True should copy the CSV into the archive."""
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("x,y\n1,4\n2,5\n3,6\n")

    t = deferred_read_csv(csv_path, relocatable=True)
    expr = t.filter(t.x > 1)
    build_path = build_expr(expr, builds_dir=builds_dir)

    reads_dir = build_path / "reads"
    assert reads_dir.exists()
    assert list(reads_dir.glob("*.csv"))

    csv_path.unlink()

    loaded = load_expr(build_path)
    result = loaded.execute()
    assert len(result) == 2
    assert sorted(result.x.tolist()) == [2, 3]


def test_relocatable_read_multiple_joined(
    builds_dir: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Two relocatable reads joined in one expression should both be bundled."""
    pq.write_table(pa.table({"key": [1, 2], "val_a": [10, 20]}), tmp_path / "a.parquet")
    pq.write_table(pa.table({"key": [1, 2], "val_b": [30, 40]}), tmp_path / "b.parquet")

    a = deferred_read_parquet(tmp_path / "a.parquet", relocatable=True)
    b = deferred_read_parquet(tmp_path / "b.parquet", relocatable=True)
    expr = a.join(b, "key")
    build_path = build_expr(expr, builds_dir=builds_dir)

    reads_dir = build_path / "reads"
    assert len(list(reads_dir.glob("*.parquet"))) == 2

    (tmp_path / "a.parquet").unlink()
    (tmp_path / "b.parquet").unlink()

    loaded = load_expr(build_path)
    result = loaded.execute()
    assert len(result) == 2
    assert sorted(result.val_a.tolist()) == [10, 20]
    assert sorted(result.val_b.tolist()) == [30, 40]


def test_relocatable_changes_build_hash(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """relocatable=True must produce a different build hash than a lean read.

    Built with ``relocate_reads=False`` (build_expr now defaults to True; see
    #2133) so the only difference is the read's own ``relocatable=`` kwarg.
    """
    plain = deferred_read_parquet(sample_parquet)
    reloc = deferred_read_parquet(sample_parquet, relocatable=True)

    plain_path = build_expr(plain, builds_dir=builds_dir, relocate_reads=False)
    reloc_path = build_expr(reloc, builds_dir=builds_dir, relocate_reads=False)
    assert plain_path.name != reloc_path.name


def test_relocate_reads_flag_changes_build_hash(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """relocate_reads=True must produce a different build hash than =False."""
    t = deferred_read_parquet(sample_parquet)
    lean_path = build_expr(t, builds_dir=builds_dir, relocate_reads=False)
    reloc_path = build_expr(t, builds_dir=builds_dir, relocate_reads=True)
    assert lean_path.name != reloc_path.name


def test_relocate_reads_build_is_load_rebuild_hash_stable(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """A relocated build must be load+rebuild hash-stable.

    The fresh build's hash is taken after read_path is baked in (see
    _prepare_relocatable_reads), so it equals every later load+rebuild --
    otherwise pin/unpin (which reload+rebuild) could never restore the original
    `xorq build` hash for a file-backed build.
    """
    t = deferred_read_parquet(sample_parquet)
    fresh = build_expr(t, builds_dir=builds_dir / "fresh", relocate_reads=True)
    rebuilt = build_expr(
        load_expr(fresh), builds_dir=builds_dir / "rebuilt", relocate_reads=True
    )
    assert fresh.name == rebuilt.name


def _remote_join(right: Callable[[ir.Table], ir.Table] = identity) -> ir.Table:
    # into_backend twice: two twin RemoteTables, which differ only in their
    # generated names, so they share a token. ``right`` changes what the
    # right side moves: a table of the same name elsewhere, or a filter of
    # this one.
    source, into = xo.connect(), xo.connect()
    table = source.create_table("t", pd.DataFrame({"a": [1, 2, 3], "b": [2, 3, 1]}))
    left = table.into_backend(into)
    other = right(table).into_backend(into).view()
    return left.join(other, left.b == other.a)


def test_a_join_of_twin_remote_tables_is_load_rebuild_hash_stable(
    builds_dir: pathlib.Path,
) -> None:
    """expr.yaml names the two RemoteTables apart, so the loaded join has the
    two leaves the built one had, and hashes as it did."""
    fresh = build_expr(_remote_join(), builds_dir=builds_dir / "fresh")
    loaded = load_expr(fresh)
    rebuilt = build_expr(loaded, builds_dir=builds_dir / "rebuilt")
    assert fresh.name == rebuilt.name == get_expr_hash(loaded)


def test_a_cached_join_of_twin_remote_tables_keeps_its_cache_key(
    tmp_path: pathlib.Path,
) -> None:
    """A loaded build finds what a live run cached: the loaded join keeps both
    RemoteTables, so its cache key is the live one."""
    database = str(tmp_path / "t.db")
    xo.sqlite.connect(database=database).create_table(
        "t", pd.DataFrame({"a": [1, 2, 3], "b": [2, 3, 1]})
    )
    table = xo.sqlite.connect(database=database).table("t")
    into = xo.connect()
    left, right = table.into_backend(into), table.into_backend(into).view()
    expr = left.join(right, left.b == right.a).cache(
        ParquetCache.from_kwargs(base_path=tmp_path / "cache")
    )
    loaded = load_expr(build_expr(expr, builds_dir=tmp_path / "builds"))
    live_key, loaded_key = (
        tuple(node.cache.calc_key(node.parent) for node in walk_nodes(CachedNode, e))
        for e in (expr, loaded)
    )
    assert live_key == loaded_key


@pytest.mark.parametrize(
    "right",
    [
        pytest.param(
            lambda table: xo.connect().create_table(
                "t", pd.DataFrame({"a": [1, 2, 3], "b": [3, 1, 2]})
            ),
            id="other-table",
        ),
        pytest.param(lambda table: table.filter(table.a > 1), id="other-remote-expr"),
    ],
)
def test_a_join_of_two_remote_tables_hashes_apart_from_a_twin_join(
    right: Callable[[ir.Table], ir.Table],
) -> None:
    # a control: the structural SQL of the two joins can match, and only the
    # leaves tell them apart
    assert get_expr_hash(_remote_join(right)) != get_expr_hash(_remote_join())


def test_relocatable_api_and_flag_produce_same_hash(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """relocatable=True at construction and --relocate-reads at build time produce the same build hash."""
    api_t = deferred_read_parquet(sample_parquet, relocatable=True)
    api_path = build_expr(api_t, builds_dir=builds_dir / "api")

    plain_t = deferred_read_parquet(sample_parquet)
    flag_path = build_expr(plain_t, builds_dir=builds_dir / "flag", relocate_reads=True)

    assert api_path.name == flag_path.name


def test_relocatable_read_no_local_path_warning(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """Relocatable reads should not emit the local-path warning during build."""
    t = deferred_read_parquet(sample_parquet, relocatable=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_expr(t, builds_dir=builds_dir)

    local_path_warnings = [
        w for w in caught if "local filesystem path" in str(w.message)
    ]
    assert local_path_warnings == [], [str(w.message) for w in local_path_warnings]


def test_relocatable_survives_round_trip(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """A relocatable Read should stay relocatable after build → load."""
    t = deferred_read_parquet(sample_parquet, relocatable=True)
    build_path = build_expr(t, builds_dir=builds_dir)
    loaded = load_expr(build_path)

    reads = list(walk_nodes(Read, loaded))
    assert len(reads) == 1
    kw = dict(reads[0].read_kwargs)
    assert kw.get("relocatable") is True
    assert "read_path" in kw


def test_read_kwargs_keys_are_plain_str(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """read_kwargs keys must never be StrEnum members: they reach op state and repr."""

    def assert_plain(expr):
        reads = list(walk_nodes(Read, expr))
        assert reads
        for node in reads:
            assert all(type(name) is str for name, _ in node.read_kwargs), (
                node.read_kwargs
            )

    t = deferred_read_parquet(sample_parquet, relocatable=True)
    assert_plain(_prepare_relocatable_reads(t, mark=True))
    assert_plain(load_expr(build_expr(t, builds_dir=builds_dir)))

    dr_op = make_read_op(
        parquet_path=sample_parquet,
        read_kwargs={ReadKwarg.table_name: "t", ReadKwarg.read_path: "reads/t.parquet"},
    )
    assert all(type(name) is str for name, _ in dr_op.read_kwargs)


def test_relocatable_rebuild_from_loaded_expr(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """A loaded relocatable expr can be re-built and the result still executes.

    This is why relocatable reads stay as Read nodes after load rather than
    being eagerly resolved to DatabaseTable: the relocatable marker must
    survive so a subsequent build_expr can re-bundle the file.
    """
    t = deferred_read_parquet(sample_parquet, relocatable=True)
    first_build = build_expr(t, builds_dir=builds_dir / "first")
    loaded = load_expr(first_build)

    second_build = build_expr(loaded, builds_dir=builds_dir / "second")

    sample_parquet.unlink()
    first_build_reads = list((first_build / "reads").glob("*"))
    for f in first_build_reads:
        f.unlink()

    result = load_expr(second_build).execute()
    assert len(result) == 3
    assert sorted(result.x.tolist()) == [1, 2, 3]


def test_prepare_relocatable_reads_skips_remote(sample_parquet: pathlib.Path) -> None:
    """_prepare_relocatable_reads(mark=True) should not inject relocatable for remote paths."""
    local_t = deferred_read_parquet(sample_parquet)
    local_read = list(walk_nodes(Read, local_t))[0]

    remote_read = Read(
        method_name=local_read.method_name,
        name="remote_table",
        schema=local_read.schema,
        source=local_read.source,
        read_kwargs=(("hash_path", "s3://bucket/data.parquet"),),
        normalize_method=local_read.normalize_method,
    )
    expr = local_t.join(remote_read.to_expr(), "x")

    marked = _prepare_relocatable_reads(expr, mark=True)
    reads = list(walk_nodes(Read, marked))
    for read in reads:
        kw = dict(read.read_kwargs)
        if kw.get("hash_path") == "s3://bucket/data.parquet":
            assert not kw.get("relocatable", False)
        else:
            assert kw.get("relocatable") is True


# ---------------------------------------------------------------------------
# IDENTITY_KEYS — relocatable affects tokenization and snapshot keys
# ---------------------------------------------------------------------------


def test_tokenize_differs_by_relocatable(sample_parquet: pathlib.Path) -> None:
    """Two Reads differing only in relocatable should produce different tokens."""
    plain = deferred_read_parquet(sample_parquet)
    reloc = deferred_read_parquet(sample_parquet, relocatable=True)

    assert tokenize(plain) != tokenize(reloc)


def test_snapshot_normalize_read_differs_by_relocatable(
    sample_parquet: pathlib.Path,
) -> None:
    """snapshot_normalize_read should yield different results when relocatable differs."""
    plain = deferred_read_parquet(sample_parquet)
    reloc = deferred_read_parquet(sample_parquet, relocatable=True)

    plain_read = list(walk_nodes(Read, plain))[0]
    reloc_read = list(walk_nodes(Read, reloc))[0]

    assert snapshot_normalize_read(plain_read) != snapshot_normalize_read(reloc_read)


@pytest.mark.parametrize(
    "connect",
    [
        pytest.param(lambda: xo.duckdb.connect(), id="duckdb"),
        pytest.param(lambda: xo.connect(), id="datafusion"),
    ],
)
def test_csv_read_identity_survives_build_round_trip(
    builds_dir, tmp_path, connect
) -> None:
    """The schema bears identity and loads back as a plain mapping (duckdb's
    ``columns``) or as a Schema (``schema``); the read must keep its token
    and cache keys either way."""
    path = tmp_path / "a.csv"
    path.write_text("x,y\n1,2\n")
    expr = deferred_read_csv(
        path,
        connect(),
        schema=xo.schema({"x": "int64", "y": "int64"}),
        skip=1,
    )
    loaded = load_expr(build_expr(expr, builds_dir=builds_dir, relocate_reads=False))
    assert tokenize(loaded.op()) == tokenize(expr.op())
    assert SnapshotStrategy().calc_key(loaded) == SnapshotStrategy().calc_key(expr)


# ---------------------------------------------------------------------------
# _is_relocatable_candidate edge cases
# ---------------------------------------------------------------------------


def test_is_relocatable_candidate_not_a_read() -> None:
    """Non-Read nodes are never candidates."""
    node = rel.DatabaseTable(
        name="t",
        schema=ibis.schema({"x": "int64"}),
        source=ibis.duckdb.connect(),
        namespace=rel.Namespace(database=None, catalog=None),
    )
    assert not _is_relocatable_candidate(node)


def test_is_relocatable_candidate_already_relocatable(
    sample_parquet: pathlib.Path,
) -> None:
    """A Read that is already relocatable is not a candidate (no double-marking)."""
    t = deferred_read_parquet(sample_parquet, relocatable=True)
    read = list(walk_nodes(Read, t))[0]
    assert not _is_relocatable_candidate(read)


def test_is_relocatable_candidate_no_hash_path(sample_parquet: pathlib.Path) -> None:
    """A Read with no hash_path is not a candidate."""
    t = deferred_read_parquet(sample_parquet)
    read = list(walk_nodes(Read, t))[0]
    no_hash = Read(
        method_name=read.method_name,
        name=read.name,
        schema=read.schema,
        source=read.source,
        read_kwargs=tuple((k, v) for k, v in read.read_kwargs if k != "hash_path"),
        normalize_method=read.normalize_method,
    )
    assert not _is_relocatable_candidate(no_hash)


def test_is_relocatable_candidate_local_path(sample_parquet: pathlib.Path) -> None:
    """A normal local-file Read IS a candidate."""
    t = deferred_read_parquet(sample_parquet)
    read = list(walk_nodes(Read, t))[0]
    assert _is_relocatable_candidate(read)


# ---------------------------------------------------------------------------
# ArtifactStore.copy_file
# ---------------------------------------------------------------------------


def test_artifact_store_copy_file(tmp_path: pathlib.Path) -> None:
    """copy_file should copy the file and create parent directories."""
    source = tmp_path / "source.txt"
    source.write_text("hello")

    store = ArtifactStore(root_path=tmp_path / "store")
    dest = store.copy_file(source, "sub", "copied.txt")

    assert dest.exists()
    assert dest.read_text() == "hello"
    assert dest == store.get_path("sub", "copied.txt")


def test_artifact_store_copy_file_overwrites(tmp_path: pathlib.Path) -> None:
    """copy_file should overwrite an existing destination."""
    source = tmp_path / "source.txt"
    source.write_text("new content")

    store = ArtifactStore(root_path=tmp_path / "store")
    dest = store.get_path("out.txt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("old content")

    store.copy_file(source, "out.txt")
    assert dest.read_text() == "new content"


def test_artifact_store_copy_file_missing_source(tmp_path: pathlib.Path) -> None:
    """copy_file should raise when the source file does not exist."""
    store = ArtifactStore(root_path=tmp_path / "store")
    with pytest.raises(FileNotFoundError):
        store.copy_file(tmp_path / "nonexistent.txt", "out.txt")


def test_artifact_store_copy_file_same_path_is_noop(tmp_path: pathlib.Path) -> None:
    """copy_file must no-op (not SameFileError) when source resolves to dest.

    Rebuilding a relocated build into its own builds_dir resolves a bundled
    read's source to the very dest it would write (e.g. a no-op pin, now that
    relocated builds are hash-stable); shutil.copy2 raises SameFileError on that
    self-copy, so the guard skips it. Pins this branch at the copy_file layer so
    a future get_path/resolve change that breaks the equality check goes red
    here, not only via a high-level pin round-trip.
    """
    store = ArtifactStore(root_path=tmp_path / "store")
    dest = store.get_path("reads", "same.parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("frozen content")

    # source IS the dest (same resolved path) -- copy2 would raise SameFileError
    result = store.copy_file(dest, "reads", "same.parquet")
    assert result == dest
    assert dest.read_text() == "frozen content"


# ---------------------------------------------------------------------------
# warn_on_local_path changes
# ---------------------------------------------------------------------------


def test_warn_on_local_path_skips_when_relocatable(tmp_path: pathlib.Path) -> None:
    """warn_on_local_path should not warn when relocatable=True."""
    local_file = tmp_path / "file.parquet"
    local_file.write_bytes(b"data")
    items = (
        ("hash_path", str(local_file)),
        ("relocatable", True),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_on_local_path(items)
    assert caught == []


def test_warn_on_local_path_warns_when_read_path_but_not_relocatable(
    tmp_path: pathlib.Path,
) -> None:
    """read_path alone does not suppress the warning — only relocatable does."""
    local_file = tmp_path / "file.parquet"
    local_file.write_bytes(b"data")
    items = (
        ("hash_path", str(local_file)),
        ("read_path", "database_tables/abc123.parquet"),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_on_local_path(items)
    assert len(caught) == 1


def test_warn_on_local_path_warns_for_non_relocatable_local(
    tmp_path: pathlib.Path,
) -> None:
    """Non-relocatable local reads should still warn with the updated message."""
    local_file = tmp_path / "file.parquet"
    local_file.write_bytes(b"data")
    items = (("hash_path", str(local_file)),)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_on_local_path(items)
    assert [w.category for w in caught] == [LocalReadPathWarning]
    assert "relocatable=True" in str(caught[0].message)
    assert "--relocate-reads" in str(caught[0].message)


# ---------------------------------------------------------------------------
# ExprLoader — relocatable reads stay as Read nodes, not DatabaseTable
# ---------------------------------------------------------------------------


def test_loaded_relocatable_is_read_not_database_table(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """After load, a relocatable Read should remain a Read node, not DatabaseTable."""
    t = deferred_read_parquet(sample_parquet, relocatable=True)
    build_path = build_expr(t, builds_dir=builds_dir)
    loaded = load_expr(build_path)

    reads = list(walk_nodes(Read, loaded))
    assert len(reads) == 1, "relocatable Read should survive as Read, not be converted"

    dts = [
        n
        for n in walk_nodes((rel.DatabaseTable,), loaded)
        if type(n) is rel.DatabaseTable and not isinstance(n, Read)
    ]
    assert dts == [], (
        "relocatable Read should not be converted to a plain DatabaseTable"
    )


def test_loaded_non_relocatable_becomes_database_table(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """After load, a non-relocatable Read should be resolved to a DatabaseTable.

    Built with ``relocate_reads=False`` (build_expr now defaults to True, which
    would mark the read relocatable and keep it a lazy Read; see #2133).
    """
    t = deferred_read_parquet(sample_parquet)
    build_path = build_expr(t, builds_dir=builds_dir, relocate_reads=False)
    loaded = load_expr(build_path)

    reads = [r for r in walk_nodes(Read, loaded) if "read_path" in dict(r.read_kwargs)]
    assert reads == [], "non-relocatable Read should be resolved to DatabaseTable"


# ---------------------------------------------------------------------------
# load_expr's con_cache shares same-profile connections across independent loads
# ---------------------------------------------------------------------------


def test_load_expr_con_cache_shares_same_profile_connections(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """Two independent `load_expr` calls sharing a `con_cache` dict get the
    *same* connection object for a matching profile, instead of two distinct
    objects that a later rebind pass has to reconcile. This is the proactive
    counterpart to `combine.py`'s `_rebind_same_profile_sources` -- callers
    that load several builds up front (join_builds/union_builds, catalog
    join/union) share one cache across all their loads."""
    left = deferred_read_parquet(sample_parquet, xo.connect(), table_name="t")
    right = deferred_read_parquet(sample_parquet, xo.connect(), table_name="t")
    left_path = build_expr(left, builds_dir=builds_dir)
    right_path = build_expr(right, builds_dir=builds_dir)

    con_cache: dict = {}
    loaded_left = load_expr(left_path, con_cache=con_cache)
    loaded_right = load_expr(right_path, con_cache=con_cache)

    left_backends, _ = loaded_left._find_backends()
    right_backends, _ = loaded_right._find_backends()
    assert left_backends[0] is right_backends[0]


@pytest.mark.parametrize(
    ("make_con", "shared"),
    (
        (lambda tmp_path: xo.duckdb.connect(), False),
        (lambda tmp_path: xo.duckdb.connect(str(tmp_path / "f.duckdb")), True),
        (lambda tmp_path: xo.sqlite.connect(str(tmp_path / "f.sqlite")), True),
        (lambda tmp_path: xo.connect(), True),
    ),
    ids=("duckdb-memory", "duckdb-file", "sqlite", "xorq"),
)
def test_hydrate_cons_con_cache_shares_every_backend_but_in_memory_duckdb(
    tmp_path: pathlib.Path, make_con, shared: bool
) -> None:
    """w4c7: duckdb streams one result per connection, so ``con_cache`` does
    not share an unnamed in-memory duckdb connection -- two hydrations of one
    such profile get two connections, both held in ``con_cache`` for its owner
    to close -- while every other backend, file-backed duckdb included, shares
    one. ``hydrate_cons`` itself never warns: its internal callers (catalog
    join/union, join_builds) did not ask to share."""
    profiles = dehydrate_cons((make_con(tmp_path),))
    con_cache: dict = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ((first,), (second,)) = (
            tuple(hydrate_cons(profiles, con_cache=con_cache).values())
            for _ in range(2)
        )
    duckdb_warnings = tuple(
        w for w in caught if issubclass(w.category, ConCacheDuckDBWarning)
    )
    held = tuple(map(id, con_cache.values()))
    assert (first is second, held, duckdb_warnings) == (
        shared,
        (id(first),) if shared else (id(first), id(second)),
        (),
    )


@pytest.mark.parametrize(
    "make_con",
    (
        lambda tmp_path: xo.duckdb.connect(),
        lambda tmp_path: xo.duckdb.connect(str(tmp_path / "f.duckdb")),
    ),
    ids=("duckdb-memory", "duckdb-file"),
)
def test_hydrate_cons_uses_a_duckdb_connection_the_caller_put_in_con_cache(
    tmp_path: pathlib.Path, make_con
) -> None:
    """A caller that seeds ``con_cache`` itself (as rebase seeds connections a
    swap left, unconnected) gets that connection back, in-memory duckdb
    included, and nothing else is added to the dict."""
    con = make_con(tmp_path)
    profiles = dehydrate_cons((con,))
    seeded = con._profile.get_con(lazy=True)
    con_cache = {profile_content_key(con._profile): seeded}
    (hydrated,) = hydrate_cons(profiles, con_cache=con_cache).values()
    assert (hydrated is seeded, tuple(con_cache.values())) == (True, (seeded,))


def test_load_expr_without_con_cache_keeps_connections_independent(
    builds_dir: pathlib.Path, sample_parquet: pathlib.Path
) -> None:
    """Default behavior (no `con_cache` passed) is unchanged: each `load_expr`
    call still constructs its own fresh connection, matching every caller
    that predates this parameter (e.g. `catalog run`, `compose`)."""
    left = deferred_read_parquet(sample_parquet, xo.duckdb.connect(), table_name="t")
    right = deferred_read_parquet(sample_parquet, xo.duckdb.connect(), table_name="t")
    left_path = build_expr(left, builds_dir=builds_dir)
    right_path = build_expr(right, builds_dir=builds_dir)

    loaded_left = load_expr(left_path)
    loaded_right = load_expr(right_path)

    left_backends, _ = loaded_left._find_backends()
    right_backends, _ = loaded_right._find_backends()
    assert left_backends[0] is not right_backends[0]


# ---------------------------------------------------------------------------
# _prepare_relocatable_reads(mark=True) is idempotent
# ---------------------------------------------------------------------------


def test_prepare_relocatable_reads_is_idempotent(sample_parquet: pathlib.Path) -> None:
    """Calling _prepare_relocatable_reads(mark=True) twice should not double-wrap."""
    t = deferred_read_parquet(sample_parquet)
    once = _prepare_relocatable_reads(t, mark=True)
    twice = _prepare_relocatable_reads(once, mark=True)

    once_reads = list(walk_nodes(Read, once))
    twice_reads = list(walk_nodes(Read, twice))
    assert len(once_reads) == len(twice_reads) == 1

    once_kw = dict(once_reads[0].read_kwargs)
    twice_kw = dict(twice_reads[0].read_kwargs)
    assert once_kw == twice_kw

    assert tokenize(once) == tokenize(twice)


def test_cache_dir_reaches_remote_expr_nested_cache(tmp_path: pathlib.Path) -> None:
    cona = xo.connect()
    conb = xo.connect()
    t = cona.register(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), "t")
    cache = ParquetSnapshotCache.from_kwargs(
        source=cona, relative_path="c", base_path=tmp_path / "buildcache"
    )
    cached = t.mutate(s=t.a + t.b).cache(cache=cache)
    expr = cached.into_backend(conb, "moved")

    assert any(
        walk_nodes((CachedNode,), rt.remote_expr)
        for rt in walk_nodes((RemoteTable,), expr)
    )

    build_path = build_expr(expr, builds_dir=tmp_path / "builds")
    target = tmp_path / "cache_target"
    loaded = load_expr(build_path, cache_dir=str(target))

    cached_nodes = walk_nodes((CachedNode,), loaded)
    assert cached_nodes
    for cn in cached_nodes:
        assert cn.cache.storage.base_path == target


# ---------------------------------------------------------------------------
# Execution pipeline descends into opaque sub-expressions
# ---------------------------------------------------------------------------


def test_execution_handles_cache_in_remote_expr(tmp_path: pathlib.Path) -> None:
    """Caches nested inside RemoteTable.remote_expr must be executed."""
    cona = xo.connect()
    conb = xo.connect()
    t = cona.register(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), "t")
    cache = ParquetSnapshotCache.from_kwargs(
        source=cona, relative_path="c", base_path=tmp_path
    )
    cached = t.mutate(s=t.a + t.b).cache(cache=cache)
    expr = cached.into_backend(conb, "moved")

    # Verify that there really is a CachedNode nested inside a RemoteTable
    remote_tables = walk_nodes((RemoteTable,), expr)
    assert remote_tables, "expected at least one RemoteTable"
    nested_caches = [
        cn for rt in remote_tables for cn in walk_nodes((CachedNode,), rt.remote_expr)
    ]
    assert nested_caches, "expected a CachedNode nested in remote_expr"

    # Should execute without error — the cache inside remote_expr gets found
    result = expr.execute()
    assert len(result) == 3


def test_hashing_handles_remote_table_in_opaque_subexpr(tmp_path: pathlib.Path) -> None:
    """SnapshotStrategy.calc_key must handle RemoteTables nested in opaque
    sub-exprs: the tokenizer recurses into remote_expr / CachedNode.parent on its
    own, so the key is computed without raising and is stable."""
    cona = xo.connect()
    conb = xo.connect()
    t = cona.register(pd.DataFrame({"x": [10, 20]}), "t")
    inner_cache = ParquetSnapshotCache.from_kwargs(
        source=cona, relative_path="inner", base_path=tmp_path / "inner"
    )
    cached = t.cache(cache=inner_cache)
    expr = cached.into_backend(conb, "moved")

    # Hashing the expression should not raise, and the key should be stable
    strategy = SnapshotStrategy(key_prefix="test-")
    key1 = strategy.calc_key(expr)
    key2 = strategy.calc_key(expr)
    assert key1 == key2
    assert key1.startswith("test-snapshot-")


def test_execution_handles_remote_table_in_computed_kwargs_expr(
    tmp_path: pathlib.Path,
) -> None:
    """RemoteTables nested inside ExprScalarUDF.computed_kwargs_expr must be
    materialized lazily when the UDF is compiled, not during the outer
    REMOTE_PASS (the remote pass, which intentionally skips
    opaque sub-expressions)."""
    cona = xo.connect()
    conb = xo.connect()

    df = pd.DataFrame({"x": [1, 2, 3]})
    data = cona.register(df, "data").select("x")
    schema = data.schema()

    @udf.agg.pandas_df(schema=schema, return_type=dt.float64, name="my_sum")
    def my_sum(frame):
        return frame["x"].astype(float).sum()

    # Build computed_kwargs_expr with a RemoteTable: aggregate on data moved
    # to a different backend, so the expression tree contains a RemoteTable.
    remote_data = data.into_backend(conb, "remote_data")
    computed_kwargs_expr = my_sum.on_expr(remote_data).name("my_sum").as_table()

    # Verify the RemoteTable is actually nested inside the computed_kwargs_expr
    assert walk_nodes((RemoteTable,), computed_kwargs_expr), (
        "expected a RemoteTable in computed_kwargs_expr"
    )

    predict_udf = udf.make_pandas_expr_udf(
        computed_kwargs_expr=computed_kwargs_expr,
        fn=lambda value, frame, **kw: (frame["x"] + float(value)).astype(float),
        schema=ibis.schema({"x": dt.float64}),
        name="add_remote_sum",
        return_type=dt.float64,
        post_process_fn=identity,
    )

    expr = data.mutate(out=predict_udf.on_expr(data)).as_table()

    # The outer expression contains an ExprScalarUDF whose computed_kwargs_expr
    # holds a RemoteTable — this RemoteTable is opaque to op.replace and must
    # be materialized lazily during _compile_pyarrow_expr_udf.
    assert walk_nodes((ExprScalarUDF,), expr)

    result = expr.execute()
    assert len(result) == 3
    # my_sum(1+2+3) = 6.0; each row: x + 6.0
    expected_out = [7.0, 8.0, 9.0]
    assert list(result["out"]) == expected_out


def test_write_phases_run_data_then_expr_then_metadata() -> None:
    # ExprDumper._execute_write_plans sorts plans by phase. The expr YAML must
    # follow DATA because it tokenizes the DATA parquets by content, and
    # expr_metadata.json must follow EXPR because its lineage reads the expr
    # YAML's translation. Lock the full order so a new phase can't reorder it.
    assert sorted(WritePhase) == [
        WritePhase.DATA,
        WritePhase.ARTIFACT,
        WritePhase.EXPR,
        WritePhase.METADATA,
    ]


def test_execute_write_plans_non_dedupable_collision_raises(
    tmp_path: pathlib.Path,
) -> None:
    # Two non-dedupable plans on the same path is a bug: must raise, and the
    # error must name every colliding path (here, one).
    path = tmp_path / "collision"
    plans = (
        WritePlan(path, lambda: None, WritePhase.ARTIFACT, dedupable=False),
        WritePlan(path, lambda: None, WritePhase.EXPR, dedupable=False),
    )
    with pytest.raises(ValueError, match=str(path)):
        ExprDumper._execute_write_plans(plans)


def test_execute_write_plans_dedupable_writes_once(
    tmp_path: pathlib.Path,
) -> None:
    # Two dedupable plans on the same path collapse to one: only the kept
    # plan's writer runs, exactly once.
    path = tmp_path / "dupe"
    calls = []
    plans = (
        WritePlan(path, lambda: calls.append("a"), WritePhase.DATA, dedupable=True),
        WritePlan(path, lambda: calls.append("b"), WritePhase.DATA, dedupable=True),
    )
    ExprDumper._execute_write_plans(plans)
    assert calls == ["a"]


def test_duckdb_mutate_drop_join_roundtrip(builds_dir, parquet_dir):
    """GH #1519: a column renamed by mutate+drop that keys a join and a group_by survives build_expr/load_expr on duckdb."""
    con = xo.duckdb.connect()
    batting_raw = con.read_parquet(
        parquet_dir / "batting.parquet", table_name="batting"
    )
    people = con.create_table(
        "people",
        pd.DataFrame(
            {"player_id": ["aardsda01", "aaronha01"], "birth_year": [1981, 1934]}
        ),
    )
    renamed = batting_raw.mutate(
        player_id=batting_raw.playerID,
        year_id=batting_raw.yearID,
    ).drop("playerID", "yearID")
    expr = (
        renamed.join(people.select(people.player_id, people.birth_year), "player_id")
        .group_by("player_id")
        .aggregate(seasons=renamed.year_id.nunique(), ab_total=renamed.AB.sum())
    )
    roundtrip_expr = do_roundtrip_expr(expr, builds_dir=builds_dir)
    assert_frame_equal(
        *(
            e.execute().sort_values("player_id", ignore_index=True)
            for e in (expr, roundtrip_expr)
        )
    )


def test_nested_estimator_numpy_params_round_trip(builds_dir: pathlib.Path) -> None:
    """numpy integer, float32 and RandomState params on a nested estimator build, load and refit."""
    sk_compose = pytest.importorskip("sklearn.compose")
    sk_ensemble = pytest.importorskip("sklearn.ensemble")
    sk_pipeline = pytest.importorskip("sklearn.pipeline")
    sk_preprocessing = pytest.importorskip("sklearn.preprocessing")
    sk_tree = pytest.importorskip("sklearn.tree")

    t = xo.memtable({"f": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [0, 1, 0, 1, 0, 1]})
    tree = sk_tree.DecisionTreeClassifier(
        max_depth=np.int64(2),
        min_impurity_decrease=np.float32(0.0),
        random_state=np.random.RandomState(0),
    )
    sk = sk_pipeline.Pipeline(
        [
            (
                "ct",
                sk_compose.ColumnTransformer(
                    [("num", sk_preprocessing.StandardScaler(), ["f"])]
                ),
            ),
            ("clf", sk_ensemble.BaggingClassifier(estimator=tree, n_estimators=2)),
        ]
    )
    expr = xo.Pipeline.from_instance(sk).fit(t, features=("f",), target="y").predict(t)
    loaded = load_expr(build_expr(expr, builds_dir=builds_dir))
    pipeline = get_outermost_pipeline(loaded)
    loaded_tree = pipeline.named_steps["clf"].estimator

    assert loaded_tree.max_depth == 2
    assert isinstance(loaded_tree.max_depth, np.integer)
    assert isinstance(loaded_tree.min_impurity_decrease, np.float32)
    assert np.array_equal(
        loaded_tree.random_state.get_state()[1],
        np.random.RandomState(0).get_state()[1],
    )
    refit = (
        xo.Pipeline.from_instance(pipeline)
        .fit(t, features=("f",), target="y")
        .predict(t)
        .execute()
    )
    assert len(refit) == 6


@pytest.mark.parametrize(
    "value",
    [np.timedelta64(5, "ns"), np.timedelta64("NaT", "D")],
    ids=["ns", "nat"],
)
def test_numpy_timedelta_param_is_refused_not_unit_stripped(value) -> None:
    """np.timedelta64 is an np.signedinteger; writing its .item() would load it back without its unit."""
    with pytest.raises(NotImplementedError, match="No translation rule"):
        translate_to_yaml(value, TranslationContext())


def test_random_state_on_another_bit_generator_is_refused_by_name() -> None:
    """Only MT19937 has the legacy state tuple the NumpyRandomState op writes."""
    with pytest.raises(NotImplementedError, match="PCG64"):
        translate_to_yaml(
            np.random.RandomState(np.random.PCG64(0)), TranslationContext()
        )


def test_build_writes_cache_source_profile_used_nowhere_else(
    builds_dir, tmp_path, parquet_dir
):
    """GH #1216: a backend that only backs the cache storage is still written to profiles.yaml, so the build loads and runs."""
    expr = (
        xo.deferred_read_parquet(parquet_dir / "astronauts.parquet")
        .into_backend(con=xo.duckdb.connect())
        .select(xo._.name, xo._.id, xo._.number)
        .cache(ParquetCache.from_kwargs(source=xo.sqlite.connect(), base_path=tmp_path))
    )
    build_path = build_expr(expr, builds_dir=builds_dir)
    profiles = yaml12.parse_yaml(build_path.joinpath(DumpFiles.profiles).read_text())
    assert {profile["con_name"] for profile in profiles.values()} == {
        "xorq_datafusion",
        "duckdb",
        "sqlite",
    }
    assert_frame_equal(expr.execute(), load_expr(build_path).execute())


@pytest.mark.parametrize(
    "first, second",
    (
        pytest.param(
            {"x": "int64", "y": "string"}, {"y": "string", "x": "int64"}, id="columns"
        ),
        pytest.param(
            {"s": "struct<x: int64, y: string>"},
            {"s": "struct<y: string, x: int64>"},
            id="struct-fields",
        ),
    ),
)
def test_yaml_roundtrip_keeps_order_of_same_column_schemas(compiler, first, second):
    # two schemas that differ only in order must not share a registry entry
    a = xo.table(first, name="a")
    b = xo.table(second, name="b")
    expr = a.cross_join(b.rename(lambda c: f"{c}_b"))

    loaded = compiler().from_yaml(compiler().to_yaml(expr))

    def table_schemas(e):
        return {
            op.name: tuple((name, str(typ)) for name, typ in op.schema.items())
            for op in e.op().find(rel.UnboundTable)
        }

    assert table_schemas(loaded) == table_schemas(expr)


def test_snapshot_pin_on_a_non_pinning_backend_refuses_to_load(builds_dir, tmp_path):
    con = xo.sqlite.connect(str(tmp_path / "db.sqlite"))
    con.create_table("t", pd.DataFrame({"a": [1, 2]}))
    build_path = build_expr(con.table("t"), builds_dir=builds_dir)
    expr_path = build_path / DumpFiles.expr
    text = expr_path.read_text()
    (line,) = (
        line for line in text.splitlines() if line.strip() == "op: DatabaseTable"
    )
    indent = line[: len(line) - len(line.lstrip())]
    expr_path.write_text(text.replace(line, f"{line}\n{indent}snapshot_id: 1"))

    with pytest.raises(ValueError, match="snapshot_id"):
        load_expr(build_path)


def test_to_yaml_round_trips_an_expr_nested_in_tag_metadata() -> None:
    t = ibis.table({"a": "int64"}, name="t")
    expr = t.tag("x", extra=(ibis.literal(7),)).filter(lambda s: s.a > 1)
    yaml_dict = YamlExpressionTranslator.to_yaml(expr)
    tag = YamlExpressionTranslator.from_yaml(yaml_dict).op().parent
    assert tag.metadata["extra"][0].op() == ibis.literal(7).op()


def _translate(expr: ibis.Expr, warm: bool) -> tuple:
    context = TranslationContext()
    with SnapshotStrategy().normalization_context(expr):
        if warm:
            warm_translate_to_yaml(expr.op(), context)
        expr_dict = translate_to_yaml(expr, context)
    return context.definitions, expr_dict


def _shared_read_subquery(tmp_path: Path) -> ibis.Expr:
    # the Read sits both inside a RemoteTable (scoped name) and outside it;
    # the recursive handlers meet it outside first (InSubquery: needle, rel)
    path = tmp_path / "t.csv"
    pd.DataFrame({"a": [1, 2, 3]}).to_csv(path, index=False)
    read = deferred_read_csv(path, xo.connect())
    return read.filter(read.a.isin(read.into_backend(xo.connect()).a))


def _expr_scalar_udf(tmp_path: Path) -> ibis.Expr:
    # the handler registers the UDF dtype (string) before it translates
    # computed_kwargs_expr (int64), so that subtree must not be warmed first
    t = ibis.table({"x": "float64"}, name="t")
    predict_udf = udf.make_pandas_expr_udf(
        computed_kwargs_expr=t.aggregate(n=t.x.count()),
        fn=lambda value, frame, **kw: frame["x"].astype(str),
        schema=ibis.schema({"x": dt.float64}),
        name="to_str",
        return_type=dt.string,
        post_process_fn=identity,
    )
    return t.mutate(out=predict_udf.on_expr(t))


@pytest.mark.parametrize(
    "build",
    [
        _shared_read_subquery,
        _expr_scalar_udf,
        lambda p: (
            ibis.table({"a": "int64"}, name="t").tag("x").filter(lambda s: s.a > 1)
        ),
        lambda p: (
            ibis.table({"a": "int64"}, name="t")
            .filter(lambda s: s.a > 1)
            .union(
                ibis.table({"a": "int64"}, name="t").tag("v1").filter(lambda s: s.a > 1)
            )
        ),
        lambda p: ibis.table({"a": "int64", "k": "int64"}, name="t").mutate(
            s=lambda s: s.a.sum().over(
                ibis.window(group_by="k", order_by="a", preceding=1, following=0)
            )
        ),
    ],
)
def test_warmed_translation_matches_recursive_translation(build, tmp_path) -> None:
    # the warm-up must register nodes in the order the handlers would, so
    # expr.yaml (definition order, first-registered ref) does not change
    expr = build(tmp_path)
    assert _translate(expr, warm=True) == _translate(expr, warm=False)


def test_to_yaml_serializes_a_chain_past_the_old_recursion_limit() -> None:
    # 250 ops: the recursive handlers needed ~5 frames each and failed near 190
    t = ibis.table({"a": "int64"}, name="t")
    for i in range(250):
        t = t.filter(t.a > i)
    assert len(YamlExpressionTranslator.to_yaml(t)["definitions"]["nodes"]) == 251


def test_to_yaml_serializes_a_deep_inline_value_expression() -> None:
    # value ops serialize inline, so the node hash walks 300 nested binary ops
    t = ibis.table({"a": "int64"}, name="t")
    x = t.a
    for _ in range(300):
        x = x + 1
    nodes = YamlExpressionTranslator.to_yaml(t.filter(x > 0))["definitions"]["nodes"]
    assert [ref.split("_")[0] for ref in nodes] == ["@unboundtable", "@filter"]


def _stack_depth() -> int:
    frame, depth = sys._getframe(1), 0
    while frame is not None:
        frame, depth = frame.f_back, depth + 1
    return depth


def test_load_expr_depth_does_not_grow_with_chain_length(tmp_path):
    # translating node by node recursed about 8 frames per op, so a 30-op
    # chain needed ~250 frames and failed under this limit
    expr = xo.memtable({"a": [1, 2, 3]}, name="t")
    for i in range(30):
        expr = (
            expr.mutate(**{f"m{i}": expr.a + i})
            if i % 2 == 0
            else expr.filter(expr.a > -i)
        )
    build_path = build_expr(expr, builds_dir=tmp_path)
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(_stack_depth() + 150)
    try:
        loaded = load_expr(build_path)
    finally:
        sys.setrecursionlimit(limit)
    assert loaded.schema() == expr.schema()


def test_from_yaml_depth_does_not_depend_on_definition_order(compiler):
    expr = ibis.table({"a": "int64"}, name="t")
    for i in range(30):
        expr = expr.filter(expr.a > -i)
    yaml_dict = compiler.to_yaml(expr)
    nodes = yaml_dict["definitions"][RegistryEnum.nodes]
    yaml_dict = toolz.assoc_in(
        yaml_dict,
        ["definitions", RegistryEnum.nodes],
        dict(reversed(tuple(nodes.items()))),
    )
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(_stack_depth() + 150)
    try:
        restored = YamlExpressionTranslator.from_yaml(yaml_dict)
    finally:
        sys.setrecursionlimit(limit)
    assert restored.schema() == expr.schema()


def test_map_literal_with_node_ref_key_round_trips(compiler):
    value = {"node_ref": "value"}
    expr = ibis.literal(value, type="map<string, string>")

    restored = compiler.from_yaml(compiler.to_yaml(expr))

    assert restored.op().value == value


def test_plain_dict_document_with_a_column_named_op_loads(compiler):
    # a Project's values mapping keys "op" to a column node, not an op name
    t = ibis.table({"a": "int64"}, name="t")
    expr = t.select(op=t.a + 1)
    plain = json.loads(json.dumps(compiler.to_yaml(expr), default=str))

    assert compiler.from_yaml(plain).schema() == expr.schema()


def test_plain_dict_document_with_a_column_named_node_ref_loads(compiler):
    # a Project's values mapping keys "node_ref" to a column node, not a ref
    t = ibis.table({"a": "int64"}, name="t")
    expr = t.select(node_ref=t.a + 1)
    plain = json.loads(json.dumps(compiler.to_yaml(expr), default=str))

    assert compiler.from_yaml(plain).schema() == expr.schema()


def test_map_literal_does_not_reach_unused_node_definition(compiler):
    value = {"node_ref": "@unused"}
    expr = ibis.literal(value, type="map<string, string>")
    yaml_dict = toolz.assoc_in(
        compiler.to_yaml(expr),
        ["definitions", RegistryEnum.nodes, "@unused"],
        {"op": "DatabaseTable", "profile": "missing"},
    )

    restored = compiler.from_yaml(yaml_dict)

    assert restored.op().value == value


def test_parameter_default_does_not_reach_node_definition():
    registry = Registry(
        nodes={"@unused": {"op": "DatabaseTable", "profile": "missing"}}
    )
    param = {"op": "NamedScalarParameter", "default": {"node_ref": "@unused"}}

    assert reachable_node_refs(registry, param) == ()


def test_ref_naming_no_registered_node_is_skipped():
    registry = Registry(nodes={"@a": {"op": "DatabaseTable", "profile": "missing"}})
    yaml_obj = {"x": {"node_ref": "@missing"}, "y": {"node_ref": "@a"}}

    assert reachable_node_refs(registry, yaml_obj) == ("@a",)


@pytest.mark.parametrize(
    ("mapping", "expected"),
    [
        pytest.param({"node_ref": "@a"}, ("@a", None), id="str-ref"),
        pytest.param({"node_ref": {"op": "Field"}}, (None, None), id="non-str-ref"),
        pytest.param({"op": "Literal"}, (None, "value"), id="str-op-in-data-keys"),
        pytest.param({"op": "NamedScalarParameter"}, (None, "default"), id="param-op"),
        pytest.param({"op": "Field"}, (None, None), id="str-op-not-in-data-keys"),
        pytest.param({"op": {"op": "Literal"}}, (None, None), id="non-str-op"),
        pytest.param({}, (None, None), id="empty"),
    ],
)
def test_node_ref_and_data_key(mapping, expected):
    assert node_ref_and_data_key(mapping) == expected


def test_from_yaml_ignores_unreachable_node_definitions(compiler):
    table = ibis.table({"a": "int64"}, name="t")
    expr = table.filter(table.a > 0)
    yaml_dict = toolz.assoc_in(
        compiler.to_yaml(expr),
        ["definitions", RegistryEnum.nodes, "@unused"],
        {"op": "DatabaseTable", "profile": "missing"},
    )

    restored = YamlExpressionTranslator.from_yaml(yaml_dict)

    assert restored.schema() == expr.schema()


def test_build_without_an_estimator_does_not_import_sklearn(
    tmp_path: pathlib.Path,
) -> None:
    """sklearn costs about half a second to import, and the test session
    imports it at collection, so only a fresh interpreter can see a build
    pull it in."""
    pytest.importorskip("sklearn")
    script = (
        "import sys\n"
        "import xorq.api as xo\n"
        "from xorq.ibis_yaml.compiler import build_expr\n"
        f"build_expr(xo.memtable({{'a': [1, 2]}}), builds_dir={str(tmp_path)!r})\n"
        "print('sklearn' in sys.modules)\n"
    )

    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[-1] == "False"


def test_nested_sklearn_estimators_round_trip(tmp_path: pathlib.Path) -> None:
    """A ColumnTransformer keeps its nested sklearn Pipeline as a step param,
    so the estimator itself goes through expr.yaml and back."""
    sk_compose = pytest.importorskip("sklearn.compose")
    sk_impute = pytest.importorskip("sklearn.impute")
    sk_pipeline = pytest.importorskip("sklearn.pipeline")
    sk_preprocessing = pytest.importorskip("sklearn.preprocessing")

    table = xo.memtable(
        {"a": [1.0, None, 3.0, 4.0], "b": [0.5, 1.5, None, 2.0], "y": [0, 1, 0, 1]}
    )
    numeric = sk_pipeline.Pipeline(
        [
            ("impute", sk_impute.SimpleImputer(strategy="median")),
            ("scale", sk_preprocessing.StandardScaler(with_mean=False)),
        ]
    )
    sk = sk_pipeline.Pipeline(
        [("columns", sk_compose.ColumnTransformer([("num", numeric, ["a", "b"])]))]
    )
    fitted = xo.Pipeline.from_instance(sk).fit(table, features=("a", "b"), target="y")
    expr = fitted.transform(table)

    loaded = load_expr(build_expr(expr, builds_dir=tmp_path))

    ((_, columns),) = get_outermost_pipeline(loaded).steps
    ((_, nested, _),) = columns.transformers
    assert [(name, repr(step)) for name, step in nested.steps] == [
        (name, repr(step)) for name, step in numeric.steps
    ]
    pd.testing.assert_frame_equal(loaded.execute(), expr.execute())
