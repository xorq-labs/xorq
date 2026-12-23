"""Fixtures for the live SQL Server tests.

Settings come from MSSQL_HOST, MSSQL_PORT, MSSQL_USER, MSSQL_PASSWORD and
MSSQL_DATABASE, which the CI job sets; each defaults to the compose service
(``just up-mssql``), whose ``ibis_testing`` database holds the ibis testing
tables. The ADBC driver comes from ``dbc install mssql``.

The defaults live here, not in ``.env.mssql.template``: the template ships in
the wheel, and ``connect_env`` must not log in as ``sa`` with a known password
when nothing is set. ``con`` uses ``connect``, not ``connect_env``, because
``connect_env``'s keyword arguments override the environment, so it cannot take
these defaults without overriding the CI job's variables.
"""

from __future__ import annotations

from collections.abc import Iterator

import attrs
import pytest

import xorq.api as xo
from xorq.backends.mssql import Backend
from xorq.common.utils.env_utils import EnvConfigable
from xorq.vendor.ibis import util
from xorq.vendor.ibis.expr import types as ir


MSSQLTestConfig = EnvConfigable.subclass_from_kwargs(
    prefix="MSSQL_",
    host="localhost",
    port="1433",  # a string, like every value read from the environment
    user="sa",
    # the compose service's throwaway constant, not a secret
    password="1bis_Testing!",
    database="ibis_testing",
)


@pytest.fixture(scope="session")
def mssql_settings() -> dict:
    settings = attrs.asdict(MSSQLTestConfig.from_env())
    # the test container's certificate is self-signed
    return settings | {
        "port": int(settings["port"]),
        "trust_server_certificate": True,
    }


@pytest.fixture(scope="session")
def con(mssql_settings: dict) -> Iterator[Backend]:
    con = xo.mssql.connect(**mssql_settings)
    yield con
    con.disconnect()


@pytest.fixture(scope="session")
def alltypes(con: Backend) -> ir.Table:
    return con.table("functional_alltypes")


@pytest.fixture
def temp_table(con: Backend) -> Iterator[str]:
    """A fresh table name, dropped after the test whether or not it exists."""
    name = util.gen_name("mssql_test")
    yield name
    con.drop_table(name, force=True)
