"""A SQL Server source through a profile, an expression's YAML and a catalog.

The connection is made with its password as an environment-variable
reference, which is what a saved profile, a build's ``profiles.yaml`` and a
catalog entry must carry: never the password itself.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

import xorq.api as xo
from xorq.backends.mssql import Backend
from xorq.catalog.backend import GitBackend
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli
from xorq.vendor.ibis.backends.profiles import Profile, Profiles
from xorq.vendor.ibis.expr import types as ir


PASSWORD_VAR = "XORQ_TEST_MSSQL_PASSWORD"
PASSWORD_REF = f"${{{PASSWORD_VAR}}}"


@pytest.fixture
def env_con(
    mssql_settings: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Backend]:
    """A connection whose password is the reference ``${XORQ_TEST_MSSQL_PASSWORD}``."""
    monkeypatch.setattr(xo.options.profiles, "profile_dir", tmp_path / "profiles")
    monkeypatch.setenv(PASSWORD_VAR, mssql_settings["password"])
    con = xo.mssql.connect(**(mssql_settings | {"password": PASSWORD_REF}))
    yield con
    con.disconnect()


@pytest.fixture
def expr(env_con: Backend) -> ir.Table:
    t = env_con.table("functional_alltypes")
    return t.filter(t.int_col > 5).select("id", "int_col", "string_col")


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("id").reset_index(drop=True)


def test_literal_password_refused_on_save(mssql_settings: dict) -> None:
    profile = Profile(con_name="mssql", kwargs_tuple=tuple(mssql_settings.items()))
    with pytest.raises(ValueError, match="'password'"):
        profile.save()


def test_profile_round_trip(env_con: Backend, tmp_path: Path) -> None:
    profile = env_con._profile
    assert profile.kwargs_dict["password"] == PASSWORD_REF
    # the env-var reference passes the exposed-secrets check
    profile.save(alias="mssql_env_test")

    loaded = Profiles(profile_dir=tmp_path / "profiles").get("mssql_env_test")
    assert loaded.kwargs_dict["password"] == PASSWORD_REF
    loaded_con = loaded.get_con()
    try:
        assert loaded_con._profile.kwargs_dict["password"] == PASSWORD_REF
        assert "functional_alltypes" in loaded_con.list_tables()
    finally:
        loaded_con.disconnect()


def test_clone_keeps_the_reference(env_con: Backend) -> None:
    clone = env_con.clone()
    try:
        assert clone._profile.kwargs_dict["password"] == PASSWORD_REF
    finally:
        clone.disconnect()


def test_build_yaml_round_trip(
    expr: ir.Table, mssql_settings: dict, tmp_path: Path
) -> None:
    build_path = xo.build_expr(expr, builds_dir=tmp_path / "builds")
    for path in build_path.iterdir():
        if path.is_file():
            assert mssql_settings["password"] not in path.read_text(errors="ignore")
    assert PASSWORD_REF in (build_path / "profiles.yaml").read_text()

    loaded = xo.load_expr(build_path)
    assert _sorted(loaded.execute()).equals(_sorted(expr.execute()))


def test_catalog_add_load_round_trip(expr: ir.Table, tmp_path: Path) -> None:
    catalog = Catalog(
        backend=GitBackend(repo=Catalog.init_repo_path(tmp_path / "catalog"))
    )
    entry = catalog.add(expr, aliases=("mssql-src",))
    # con=None: the backend is rebuilt from the entry's profile, resolving
    # the password reference from the environment
    loaded = catalog.load("mssql-src")
    assert entry.name in catalog.list()
    assert _sorted(loaded.execute()).equals(_sorted(expr.execute()))


def _csv_rows(output: str) -> list[str]:
    header, *lines = output.splitlines()
    return [header, *sorted(lines)]


def test_catalog_cli_add_run_run_cached(expr: ir.Table, tmp_path: Path) -> None:
    build_path = xo.build_expr(expr, builds_dir=tmp_path / "builds")
    catalog_path = str(tmp_path / "catalog")
    runner = CliRunner()

    init = runner.invoke(cli, ["--path", catalog_path, "init"])
    assert init.exit_code == 0, init.output
    added = runner.invoke(
        cli,
        ["--path", catalog_path, "add", str(build_path), "-a", "src", "--no-sync"],
    )
    assert added.exit_code == 0, added.output

    expected = _csv_rows(expr.execute().to_csv(index=False))
    ran = runner.invoke(
        cli,
        ["--path", catalog_path, "run", "--use-this-venv", "src", "-o", "-"]
        + ["-f", "csv"],
    )
    assert ran.exit_code == 0, ran.output
    assert len(_csv_rows(ran.output)) == len(expected)

    # snapshot: the default freshness-keyed cache needs change tracking on
    # the source table, which the shared test tables do not have
    cache_dir = tmp_path / "cache"
    run_cached = [
        "--path",
        catalog_path,
        "run-cached",
        "--use-this-venv",
        "src",
        "--cache-type",
        "snapshot",
        "--cache-dir",
        str(cache_dir),
        "-o",
        "-",
        "-f",
        "csv",
    ]
    miss = runner.invoke(cli, run_cached)
    assert miss.exit_code == 0, miss.output
    written = {p: p.stat().st_mtime_ns for p in cache_dir.rglob("*.parquet")}
    assert written
    hit = runner.invoke(cli, run_cached)
    assert hit.exit_code == 0, hit.output
    assert _csv_rows(hit.output) == _csv_rows(miss.output)
    assert {p: p.stat().st_mtime_ns for p in cache_dir.rglob("*.parquet")} == written
