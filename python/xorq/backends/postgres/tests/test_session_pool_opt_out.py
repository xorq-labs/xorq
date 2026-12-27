"""Postgres keeps out of a ``SessionPool``: interleaved psycopg-fallback
streams on one connection nest transactions out of order (see
``postgres.Backend``). Lives here, not with the pool's tests, so the postgres
job, which installs psycopg, runs it."""

from __future__ import annotations

from xorq.backends.postgres import Backend as PostgresBackend
from xorq.ibis_yaml.compiler import SessionPool


def test_postgres_opts_out() -> None:
    assert PostgresBackend.supports_shared_sessions is False


def test_two_postgres_profiles_of_one_content_get_two_connections(
    pg: PostgresBackend,
) -> None:
    with SessionPool() as pool:
        first, second = pool.get_con(pg._profile), pool.get_con(pg._profile)
        assert first.con is not second.con
        assert pool._shared == {}
