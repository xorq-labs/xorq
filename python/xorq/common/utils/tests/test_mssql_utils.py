"""SQL Server backend: registration, the driver error, and its cache keys.

Offline: nothing here needs a SQL Server or the ADBC ``mssql`` driver, so it
is sited outside ``backends/mssql/tests/`` (where ``backends/conftest.py``
would mark it ``mssql`` and only the SQL Server job would run it). The live
tests are under ``python/xorq/backends/mssql/tests/``.
"""

from __future__ import annotations

import datetime
import inspect
from collections.abc import Callable
from pathlib import Path

import pytest
import tomlkit
from packaging.requirements import Requirement
from packaging.version import Version


# The backend module imports adbc_driver_manager (the ``mssql`` extra) at
# module scope; every CI job collects this file, so guard before importing it.
adbc_driver_manager = pytest.importorskip("adbc_driver_manager")

from adbc_driver_manager import dbapi  # noqa: E402

import xorq.api as xo  # noqa: E402
import xorq.backends.mssql as mssql_backend  # noqa: E402
import xorq.common.utils.mssql_utils as mssql_utils  # noqa: E402
import xorq.vendor.ibis.expr.operations as ops  # noqa: E402
import xorq.vendor.ibis.expr.schema as sch  # noqa: E402
from xorq.backends import _get_backend_names  # noqa: E402
from xorq.caching.strategy import (  # noqa: E402
    ModificationTimeStrategy,
    SnapshotStrategy,
)
from xorq.common.exceptions import XorqInputError  # noqa: E402
from xorq.common.utils.dasher import HASHER  # noqa: E402
from xorq.common.utils.mssql_utils import (  # noqa: E402
    MSSQLConfig,
    MSSQLDriverNotFound,
    MSSQLFreshnessUnavailable,
    bracket_quote,
    make_connection_kwargs,
    make_uri,
    normalize_mssql_backend,
    rename_statement,
    resolve_mssql_schema,
)
from xorq.vendor.ibis.backends.profiles import Profile  # noqa: E402


HOST = "example.invalid"
DATABASE = "ibis_testing"
SESSION_SCHEMA = "dbo"

Connect = Callable[..., tuple[mssql_backend.Backend, str]]


TRACKED = (
    "U ",
    1221579390,
    datetime.datetime(2026, 12, 20, 17, 32, 33, 753000),
    datetime.datetime(2026, 12, 20, 17, 32, 33, 943000),
    4,
    5,
    3,
)


class RecordingConnection:
    """Answers only what a cache key may ask: the database, the schema, and
    the freshness probe (with ``freshness_rows``).

    Any other statement raises, so a key that started reading table data or
    issuing DDL fails here rather than against a live server.
    """

    def __init__(
        self,
        current_schema: str = SESSION_SCHEMA,
        freshness_rows: list[tuple] | None = None,
    ) -> None:
        self.statements: list[str] = []
        self._current_schema = current_schema
        self.freshness_rows = [TRACKED] if freshness_rows is None else freshness_rows

    def cursor(self) -> _RecordingCursor:
        return _RecordingCursor(self)

    def close(self) -> None:
        pass


class _RecordingCursor:
    def __init__(self, con: RecordingConnection) -> None:
        self._con = con
        self._last = ""

    def execute(self, sql: str, *args: object, **kwargs: object) -> None:
        self._last = sql.upper()
        self._con.statements.append(sql)
        if not any(
            marker in self._last
            for marker in (
                "SCHEMA_NAME()",
                "DB_NAME()",
                "CHANGE_TRACKING_CURRENT_VERSION()",
            )
        ):
            raise AssertionError(f"unexpected statement sent to SQL Server: {sql!r}")

    def fetchall(self) -> list[tuple]:
        if "CHANGE_TRACKING_CURRENT_VERSION()" in self._last:
            return self._con.freshness_rows
        if "SCHEMA_NAME()" in self._last:
            return [(self._con._current_schema,)]
        return [(DATABASE,)]

    def close(self) -> None:
        pass

    def __enter__(self) -> _RecordingCursor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass


@pytest.fixture
def connect(monkeypatch: pytest.MonkeyPatch) -> Connect:
    """``Backend.connect`` with the ADBC connection replaced by a recorder;
    returns ``(backend, uri)`` pairs' factory."""
    uris = []

    def fake_adbc_connect(uri: str, *, autocommit: bool = True) -> object:
        uris.append(uri)
        return RecordingConnection(**fake_adbc_connect.kwargs)

    fake_adbc_connect.kwargs = {}
    monkeypatch.setattr(mssql_backend, "adbc_connect", fake_adbc_connect)

    def _connect(
        current_schema: str = SESSION_SCHEMA,
        freshness_rows: list[tuple] | None = None,
        **kwargs: object,
    ):
        fake_adbc_connect.kwargs = {
            "current_schema": current_schema,
            "freshness_rows": freshness_rows,
        }
        kwargs = {"host": HOST, "database": DATABASE, **kwargs}
        return mssql_backend.connect(**kwargs), uris[-1]

    _connect.uris = uris  # every URI connected to, in order
    return _connect


def make_dt(
    con: mssql_backend.Backend,
    name: str = "offers",
    database: str | None = "sales",
) -> ops.DatabaseTable:
    return ops.DatabaseTable(
        name=name,
        schema=sch.Schema({"id": "int64", "amt": "float64"}),
        source=con,
        namespace=ops.Namespace(catalog=None, database=database),
    )


def snapshot_token(dt: ops.DatabaseTable) -> str:
    return SnapshotStrategy().declared_hasher().tokenize(dt)


# -- registration ---------------------------------------------------------


def test_mssql_is_a_registered_backend() -> None:
    assert "mssql" in _get_backend_names()


def test_the_backend_streams_each_result_on_a_connection_of_its_own() -> None:
    """The decided layout (kata 1m7c): no shared sessions, and an isolated
    stream for RemoteTable reads (``expr/api.py`` looks it up by name)."""
    backend = mssql_backend.Backend
    assert backend.supports_shared_sessions is False
    assert backend._to_isolated_pyarrow_batches is backend.to_pyarrow_batches


def test_password_is_a_declared_secret() -> None:
    assert "password" in mssql_backend.Backend._secret_keys


# -- the connection URI -----------------------------------------------------


def test_the_uri_percent_encodes_credentials() -> None:
    uri = make_uri(
        host="h",
        port="1433",
        user="s a",
        password="p@ss:/w?d#",
        database="ibis_testing",
    )
    assert uri == (
        "sqlserver://s%20a:p%40ss%3A%2Fw%3Fd%23@h:1433?database=ibis_testing"
    )


@pytest.mark.parametrize(
    ("host", "netloc"),
    [
        pytest.param("::1", "[::1]:1433", id="ipv6"),
        pytest.param("[::1]", "[::1]:1433", id="ipv6-bracketed"),
        pytest.param("10.0.0.5", "10.0.0.5:1433", id="ipv4"),
        pytest.param("db.example.invalid", "db.example.invalid:1433", id="name"),
    ],
)
def test_an_ipv6_host_is_bracketed(host: str, netloc: str) -> None:
    uri = make_uri(host=host, port=1433, user=None, password=None, database=None)
    assert uri == f"sqlserver://{netloc}"


def test_a_password_without_a_user_is_refused() -> None:
    with pytest.raises(XorqInputError, match="without a user"):
        make_uri(host="h", port=1433, user=None, password="pw", database=None)


def test_the_rename_quotes_every_identifier() -> None:
    assert rename_statement("o]ld", "n]ew", "cat]x", "dbo") == (
        "EXEC [cat]]x].sys.sp_rename N'[dbo].[o]]ld]', N'n]ew'"
    )
    assert rename_statement("old", "new", None, None) == (
        "EXEC sys.sp_rename N'[old]', N'new'"
    )


def test_certificate_trust_is_off_unless_asked(connect: Connect) -> None:
    _, uri = connect(user="sa", password="pw")
    assert "TrustServerCertificate" not in uri
    _, uri = connect(user="sa", password="pw", trust_server_certificate=True)
    assert "TrustServerCertificate=true" in uri


def test_extra_parameters_reach_the_uri(connect: Connect) -> None:
    _, uri = connect(encrypt="strict", app_name="xorq")
    assert "encrypt=strict" in uri
    assert "app_name=xorq" in uri


def test_extra_parameters_are_profile_arguments_of_their_own(
    connect: Connect,
) -> None:
    """Each one is recorded under its own name, not nested under a
    ``params`` dict the profile cannot hash or pass back (kata 60gy)."""
    con, _ = connect(encrypt="strict", app_name="xorq")
    profile = con._profile
    assert profile.kwargs_dict["encrypt"] == "strict"
    assert profile.kwargs_dict["app_name"] == "xorq"
    assert "params" not in profile.kwargs_dict
    hash(profile)


def same_connection(uri: str, other: str) -> bool:
    """Two URIs naming the same server and parameters, in any order."""
    (base, _, query), (other_base, _, other_query) = (
        uri.partition("?"),
        other.partition("?"),
    )
    return base == other_base and sorted(query.split("&")) == sorted(
        other_query.split("&")
    )


def test_a_clone_keeps_the_extra_parameters(connect: Connect) -> None:
    con, uri = connect(encrypt="strict", app_name="xorq")
    con.clone()
    assert same_connection(connect.uris[-1], uri)


def test_a_reloaded_profile_keeps_the_extra_parameters(
    connect: Connect, tmp_path: Path
) -> None:
    con, uri = connect(encrypt="strict", trust_server_certificate=True)
    profile = con._profile
    # no password to expose: the fake connection takes none
    profile.save(profile_dir=tmp_path, check_secrets=False)
    Profile.load(profile.hash_name, profile_dir=tmp_path).get_con()
    assert same_connection(connect.uris[-1], uri)


# -- connect_env and .env.mssql.template (kata 1vd4) -------------------------

ENV_NAMES = (
    "MSSQL_HOST",
    "MSSQL_PORT",
    "MSSQL_USER",
    "MSSQL_PASSWORD",
    "MSSQL_DATABASE",
    "MSSQL_TRUST_SERVER_CERTIFICATE",
)


@pytest.fixture
def mssql_env(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Clear every MSSQL_* variable (the SQL Server CI job sets them), and
    return a setter: ``mssql_env(HOST="h")`` sets MSSQL_HOST."""
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)

    def set_env(**values: str) -> None:
        for name, value in values.items():
            monkeypatch.setenv(f"MSSQL_{name}", value)

    return set_env


def test_the_template_names_only_connect_parameters() -> None:
    fields = set(MSSQLConfig.get_defaults()) - {"env_file"}
    parameters = inspect.signature(mssql_backend.Backend.do_connect).parameters
    assert {f"MSSQL_{name.upper()}" for name in fields} == set(ENV_NAMES)
    assert fields <= set(parameters)


def test_the_environment_maps_to_connect_arguments(
    mssql_env: Callable[..., None],
) -> None:
    mssql_env(
        HOST="db.example.invalid",
        PORT="14330",
        USER="sa",
        PASSWORD="pw",
        DATABASE="sales",
        TRUST_SERVER_CERTIFICATE="true",
    )
    assert make_connection_kwargs() == {
        "host": "db.example.invalid",
        "port": 14330,
        # references, substituted when the backend connects
        "user": "$MSSQL_USER",
        "password": "$MSSQL_PASSWORD",
        "database": "sales",
        "trust_server_certificate": True,
    }


def test_unset_and_empty_variables_are_left_out(
    mssql_env: Callable[..., None],
) -> None:
    assert make_connection_kwargs() == {}
    mssql_env(HOST="h", PORT="", PASSWORD="", TRUST_SERVER_CERTIFICATE="")
    assert make_connection_kwargs() == {"host": "h"}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("true", True, id="true"),
        pytest.param("1", True, id="one"),
        pytest.param("YES", True, id="yes"),
        pytest.param("false", False, id="false"),
        pytest.param("0", False, id="zero"),
        pytest.param("off", False, id="off"),
    ],
)
def test_certificate_trust_is_read_as_a_bool(
    mssql_env: Callable[..., None], value: str, expected: bool
) -> None:
    mssql_env(TRUST_SERVER_CERTIFICATE=value)
    assert make_connection_kwargs() == {"trust_server_certificate": expected}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("PORT", id="port"),
        pytest.param("TRUST_SERVER_CERTIFICATE", id="trust_server_certificate"),
    ],
)
def test_a_malformed_value_raises(mssql_env: Callable[..., None], name: str) -> None:
    mssql_env(**{name: "maybe"})
    with pytest.raises(ValueError):
        make_connection_kwargs()


def test_keyword_arguments_override_the_environment(
    connect: Connect, mssql_env: Callable[..., None]
) -> None:
    mssql_env(HOST="env.example.invalid", PORT="14330", USER="sa", PASSWORD="pw")
    con = mssql_backend.Backend.connect_env(host=HOST, database="kw")
    assert con.address == (HOST, 14330, "kw")
    assert connect.uris[-1] == f"sqlserver://sa:pw@{HOST}:14330?database=kw"


def test_connect_env_keeps_the_password_out_of_the_profile(
    connect: Connect, mssql_env: Callable[..., None]
) -> None:
    mssql_env(HOST=HOST, USER="sa", PASSWORD="pw")
    con = mssql_backend.Backend.connect_env()
    profile = con._profile
    assert profile.kwargs_dict["password"] == "$MSSQL_PASSWORD"
    profile.check_for_exposed_secrets()


def test_connect_env_is_a_top_level_function() -> None:
    assert xo.mssql.connect_env.__func__ is mssql_backend.Backend.connect_env.__func__


# -- the driver manager floor (kata j34g) ------------------------------------

# The first adbc-driver-manager whose dbapi.connect takes ``uri=``; 1.7 and
# 1.8 raise TypeError on it (measured against SQL Server 2025).
URI_KEYWORD_FLOOR = Version("1.9.0")


def test_the_mssql_extra_floor_takes_the_uri_keyword(root_dir: Path) -> None:
    """``adbc_connect`` passes ``uri=``, so the extra must not admit a
    driver manager without it: lowest-direct resolution picks the floor."""
    pyproject = tomlkit.parse(root_dir.joinpath("pyproject.toml").read_text())
    [requirement] = (
        Requirement(str(dep))
        for dep in pyproject["project"]["optional-dependencies"]["mssql"]
        if Requirement(str(dep)).name == "adbc-driver-manager"
    )
    floor = min(
        Version(spec.version) for spec in requirement.specifier if spec.operator == ">="
    )
    assert floor >= URI_KEYWORD_FLOOR


def test_the_installed_driver_manager_takes_the_uri_keyword() -> None:
    assert "uri" in inspect.signature(dbapi.connect).parameters


# -- the missing driver -----------------------------------------------------


def test_a_missing_driver_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real driver manager, asked for a driver that is not installed."""
    monkeypatch.setattr(mssql_utils, "DRIVER_NAME", "xorq_absent_mssql_driver")
    with pytest.raises(MSSQLDriverNotFound, match="dbc install mssql"):
        mssql_utils.adbc_connect("sqlserver://sa:pw@localhost:1?database=master")


def test_a_driver_error_is_not_mistaken_for_a_missing_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the driver manager's own load failure is translated."""

    def refuse(**_: object) -> None:
        raise adbc_driver_manager.ProgrammingError(
            "[mssql] Login failed for user 'sa'",
            status_code=adbc_driver_manager.AdbcStatusCode.UNAUTHENTICATED,
        )

    monkeypatch.setattr(dbapi, "connect", refuse)
    with pytest.raises(adbc_driver_manager.ProgrammingError, match="Login failed"):
        mssql_utils.adbc_connect("sqlserver://sa:pw@localhost:1433")


# -- cache keys (kata ytjc) ---------------------------------------------------


# -- the freshness key (kata 6wbd) ----------------------------------------------


def freshness_token(con: mssql_backend.Backend, **kwargs: object) -> str:
    return HASHER.tokenize(make_dt(con, **kwargs))


@pytest.mark.parametrize(
    "database",
    (pytest.param("sales", id="qualified"), pytest.param(None, id="unqualified")),
)
def test_the_freshness_key_is_one_metadata_statement(
    connect: Connect, database: str | None
) -> None:
    """Catalog metadata only: the table's rows are never read."""
    con, _ = connect()
    assert freshness_token(con, database=database)
    [statement] = con.con.statements
    assert "CHANGE_TRACKING_MIN_VALID_VERSION" in statement
    assert "FROM sys.objects" in statement
    name = "[sales].[offers]" if database else "[offers]"
    assert f"OBJECT_ID(N'{name}')" in statement


@pytest.mark.parametrize(
    "index",
    (
        pytest.param(1, id="object_id"),
        pytest.param(2, id="create_date"),
        pytest.param(3, id="modify_date"),
        pytest.param(4, id="min_valid_version"),
        pytest.param(5, id="current_version"),
        pytest.param(6, id="row_count"),
    ),
)
def test_every_part_of_the_change_signal_moves_the_key(
    connect: Connect, index: int
) -> None:
    """Each part covers a write the others miss (see ``_FRESHNESS_QUERY``)."""
    changed = list(TRACKED)
    changed[index] = (
        changed[index] + datetime.timedelta(milliseconds=3)
        if isinstance(changed[index], datetime.datetime)
        else changed[index] + 1
    )
    before = freshness_token(connect()[0])
    after = freshness_token(connect(freshness_rows=[tuple(changed)])[0])
    assert before != after


def test_the_same_change_signal_keeps_its_key(connect: Connect) -> None:
    assert freshness_token(connect()[0]) == freshness_token(connect()[0])


def test_a_table_in_another_database_is_probed_in_its_own(connect: Connect) -> None:
    """The change-tracking version is per database."""
    con, _ = connect()
    HASHER.tokenize(
        ops.DatabaseTable(
            name="offers",
            schema=sch.Schema({"id": "int64"}),
            source=con,
            namespace=ops.Namespace(catalog="other", database="sales"),
        )
    )
    [statement] = con.con.statements
    assert statement.startswith("EXEC [other].[sys].[sp_executesql] N'")
    assert "OBJECT_ID(N''[sales].[offers]'')" in statement


def test_an_untracked_table_is_refused(connect: Connect) -> None:
    untracked = (*TRACKED[:4], None, None, 3)
    con, _ = connect(freshness_rows=[untracked])
    with pytest.raises(MSSQLFreshnessUnavailable) as excinfo:
        freshness_token(con)
    message = str(excinfo.value)
    assert "'offers'" in message
    assert "change tracking is not enabled" in message
    assert "ENABLE CHANGE_TRACKING" in message
    assert "ParquetSnapshotCache" in message
    assert "--cache-type snapshot" in message


def test_the_refusal_reaches_the_cache_strategy(connect: Connect) -> None:
    con, _ = connect(freshness_rows=[(*TRACKED[:4], None, None, 3)])
    with pytest.raises(MSSQLFreshnessUnavailable):
        ModificationTimeStrategy().calc_key(make_dt(con).to_expr())


def test_a_view_is_refused(connect: Connect) -> None:
    con, _ = connect(freshness_rows=[("V ", *TRACKED[1:4], None, 7, None)])
    with pytest.raises(MSSQLFreshnessUnavailable, match="not a user table"):
        freshness_token(con)


def test_a_missing_table_is_refused(connect: Connect) -> None:
    con, _ = connect(freshness_rows=[])
    with pytest.raises(MSSQLFreshnessUnavailable, match="no such table"):
        freshness_token(con)


def test_a_temp_table_freshness_key_is_refused_without_a_statement(
    connect: Connect,
) -> None:
    con, _ = connect()
    with pytest.raises(MSSQLFreshnessUnavailable, match="temporary table"):
        freshness_token(con, name="#offers", database=None)
    assert not con.con.statements


# -- the snapshot key (kata ytjc) ---------------------------------------------


def test_the_snapshot_key_computes_through_the_strategy(connect: Connect) -> None:
    """Without the backend rule, dasher's raising default ("no normalization
    rule for backend 'mssql'") fails the snapshot key too."""
    con, _ = connect()
    assert SnapshotStrategy().calc_key(make_dt(con).to_expr())
    assert SnapshotStrategy.normalize_backend(con)


def test_the_backend_identity_is_host_port_and_database(connect: Connect) -> None:
    """Not who connects: two logins to one database share an identity."""
    a, _ = connect(user="alice", password="a")
    b, _ = connect(user="bob", password="b", trust_server_certificate=True)
    assert normalize_mssql_backend(a) == normalize_mssql_backend(b)
    assert normalize_mssql_backend(a) == ("backend.mssql", HOST, 1433, DATABASE)
    c, _ = connect(database="other")
    assert normalize_mssql_backend(c) != normalize_mssql_backend(a)


def test_a_default_database_is_resolved_for_the_identity(connect: Connect) -> None:
    con, _ = connect(database=None)
    assert normalize_mssql_backend(con)[-1] == DATABASE


def test_unqualified_tables_in_different_default_schemas_get_different_keys(
    connect: Connect,
) -> None:
    """``a.offers`` and ``b.offers``, each read unqualified by a login whose
    default schema it is, must not share a snapshot."""
    keys = {
        snapshot_token(make_dt(connect(current_schema=schema)[0], database=None))
        for schema in ("a", "b")
    }
    assert len(keys) == 2


def test_the_same_unqualified_table_keeps_its_snapshot_key(connect: Connect) -> None:
    keys = {
        snapshot_token(make_dt(connect()[0], database=None)),
        snapshot_token(make_dt(connect()[0], database=None)),
    }
    assert len(keys) == 1


def test_a_qualified_table_costs_no_statement_for_its_snapshot_key(
    connect: Connect,
) -> None:
    con, _ = connect()
    assert snapshot_token(make_dt(con))
    assert not con.con.statements


def test_an_unqualified_table_resolves_the_login_default_schema(
    connect: Connect,
) -> None:
    con, _ = connect(current_schema="analytics")
    assert resolve_mssql_schema(make_dt(con, database=None)) == "analytics"


@pytest.mark.parametrize(
    "name",
    (pytest.param("#offers", id="local"), pytest.param("##offers", id="global")),
)
def test_a_temp_table_is_refused_without_a_statement(
    connect: Connect, name: str
) -> None:
    con, _ = connect()
    with pytest.raises(MSSQLFreshnessUnavailable, match="temporary table"):
        snapshot_token(make_dt(con, name=name, database=None))
    assert not con.con.statements


def test_bracket_quote_doubles_closing_brackets() -> None:
    assert bracket_quote("t") == "[t]"
    assert bracket_quote("a]b]]") == "[a]]b]]]]]"
    assert bracket_quote("[x") == "[[x]"
