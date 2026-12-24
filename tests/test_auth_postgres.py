"""Postgres auth-store contract tests using a scripted in-process pool (no network)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from psycopg import errors

from src.core import auth_postgres
from src.core.auth_postgres import (
    SCHEMA_STATEMENTS,
    PostgresAuthStore,
    normalize_postgres_url,
)
from src.core.auth_storage import (
    AuthStore,
    DuplicateUserError,
    create_auth_store,
)
from src.core.settings import Settings


class _FakeCursor:
    def __init__(self, row: Any):
        self._row = row

    def fetchone(self) -> Any:
        return self._row


class _FakeConnection:
    def __init__(self, script: list[Any]):
        self._script = list(script)
        self.calls: list[tuple[str, tuple[Any, ...] | None]] = []

    def execute(self, query: str, params: tuple[Any, ...] | None = None) -> _FakeCursor:
        self.calls.append((query, params))
        result = self._script.pop(0) if self._script else None
        if isinstance(result, Exception):
            raise result
        return _FakeCursor(result)

    def __enter__(self) -> _FakeConnection:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


class _FakePool:
    def __init__(self, scripts: list[list[Any]]):
        self._scripts = [list(script) for script in scripts]
        self.connections: list[_FakeConnection] = []
        self.timeouts: list[float | None] = []
        self.closed = False

    @contextmanager
    def connection(self, timeout: float | None = None) -> Iterator[_FakeConnection]:
        self.timeouts.append(timeout)
        script = self._scripts.pop(0) if self._scripts else []
        connection = _FakeConnection(script)
        self.connections.append(connection)
        with connection:
            yield connection

    def close(self) -> None:
        self.closed = True


def _store(*method_scripts: list[Any]) -> tuple[PostgresAuthStore, _FakePool]:
    schema_script: list[Any] = [None] * len(SCHEMA_STATEMENTS)
    pool = _FakePool([schema_script, *method_scripts])
    store = PostgresAuthStore(
        "postgresql://user:secret@ep-test-pooler.us-east-2.aws.neon.tech/neondb",
        pool=pool,
    )
    return store, pool


def test_normalize_postgres_url_requires_tls_and_accepts_both_schemes():
    assert (
        normalize_postgres_url("postgresql://u:p@host/db")
        == "postgresql://u:p@host/db?sslmode=require"
    )
    assert (
        normalize_postgres_url("postgres://u:p@host/db?sslmode=verify-full")
        == "postgresql://u:p@host/db?sslmode=verify-full"
    )
    custom = normalize_postgres_url(
        "postgresql://u:p@host/db?channel_binding=require&sslmode=require"
    )
    assert custom.count("sslmode=") == 1


def test_normalize_postgres_url_rejects_missing_or_non_postgres_values():
    for value in ("", "   ", "sqlite:///tmp/auth.sqlite3", "mysql://u:p@host/db"):
        with pytest.raises(ValueError) as excinfo:
            normalize_postgres_url(value)
        assert "postgres" in str(excinfo.value).lower() or "empty" in str(excinfo.value)


def test_schema_runs_once_and_closes_pool_when_initialization_fails():
    store, pool = _store()
    assert len(pool.connections) == 1
    schema_calls = pool.connections[0].calls
    assert len(schema_calls) == len(SCHEMA_STATEMENTS)
    assert any("lower(username)" in query for query, _params in schema_calls)

    failing_pool = _FakePool([[RuntimeError("schema failed")]])
    with pytest.raises(RuntimeError):
        PostgresAuthStore("postgresql://u:p@host/db", pool=failing_pool)
    assert failing_pool.closed is True
    store.close()
    assert pool.closed is True


def test_find_user_uses_case_insensitive_lookup_and_maps_record():
    row = {
        "id": "u-1",
        "username": "Alice",
        "email": "alice@example.test",
        "created_utc": "2026-01-01T00:00:00+00:00",
    }
    store, pool = _store([row])
    user = store.find_user_by_username("aLiCe")
    assert user is not None
    assert user.id == "u-1"
    assert user.username == "Alice"
    query, params = pool.connections[1].calls[0]
    assert "lower(username) = lower(%s)" in query
    assert params == ("aLiCe",)


def test_create_user_translates_unique_violation_to_shared_error():
    store, pool = _store([None], [errors.UniqueViolation("duplicate")])
    created = store.create_user("Alice", "alice@example.test", "2026-01-01T00:00:00+00:00")
    assert created.username == "Alice"
    query, params = pool.connections[1].calls[0]
    assert query.startswith("INSERT INTO users")
    assert params == (
        created.id,
        "Alice",
        "alice@example.test",
        "2026-01-01T00:00:00+00:00",
    )
    with pytest.raises(DuplicateUserError):
        store.create_user("alice", "other@example.test", "2026-01-01T00:00:00+00:00")


def test_magic_link_save_and_atomic_consume_statements():
    store, pool = _store(
        [None, None, None],
        [
            {
                "token_hash": "hash-1",
                "username": "Alice",
                "email": "alice@example.test",
                "expires_at": 123.5,
            }
        ],
        [None],
    )
    store.save_magic_link(
        token_hash="hash-1",
        username="Alice",
        email="alice@example.test",
        created_at=100.0,
        expires_at=123.5,
    )
    save_calls = pool.connections[1].calls
    assert len(save_calls) == 3
    assert "DELETE FROM magic_links" in save_calls[0][0]
    assert save_calls[0][1] == ("Alice",)
    assert save_calls[1][1] == (100.0,)
    assert save_calls[2][0].strip().startswith("INSERT INTO magic_links")

    record = store.consume_magic_link("hash-1", 110.0)
    assert record is not None
    assert record.token_hash == "hash-1"
    consume_query, consume_params = pool.connections[2].calls[0]
    assert "UPDATE magic_links" in consume_query
    assert "RETURNING token_hash, username, email, expires_at" in consume_query
    assert consume_params == (110.0, "hash-1", 110.0)
    assert store.consume_magic_link("missing", 110.0) is None


def test_sessions_and_trial_usage_queries():
    session_row = {
        "token_hash": "session-hash",
        "user_id": "u-1",
        "expires_at": 999.0,
        "id": "u-1",
        "username": "Alice",
        "email": "alice@example.test",
        "created_utc": "2026-01-01T00:00:00+00:00",
    }
    store, pool = _store(
        [None],
        [session_row],
        [None],
        [None],
        [{"used": 2}],
        [{"used": 1}],
        [None, {"used": 3}],
        [None, None],
    )
    store.create_session(
        token_hash="session-hash",
        user_id="u-1",
        created_at=10.0,
        expires_at=999.0,
    )
    found = store.get_session_with_user("session-hash", 20.0)
    assert found is not None
    session, user = found
    assert session.token_hash == "session-hash"
    assert user.username == "Alice"
    join_query, join_params = pool.connections[2].calls[0]
    assert "JOIN users" in join_query
    assert join_params == ("session-hash", 20.0)

    store.delete_session("session-hash")
    store.delete_expired_sessions(20.0)
    assert store.trial_used("anon:abc") == 2

    consumed, used = store.consume_trial("anon:abc", 3, "2026-01-01T00:00:00+00:00")
    assert (consumed, used) == (True, 1)
    trial_query, trial_params = pool.connections[6].calls[0]
    assert "ON CONFLICT (trial_key) DO UPDATE" in trial_query
    assert "WHERE trial_usage.used < %s" in trial_query
    assert "RETURNING used" in trial_query
    assert trial_params == ("anon:abc", "2026-01-01T00:00:00+00:00", 3)

    exhausted, used = store.consume_trial("anon:abc", 3, "2026-01-01T00:00:00+00:00")
    assert (exhausted, used) == (False, 3)
    assert len(pool.connections[7].calls) == 2

    blocked, used = store.consume_trial("anon:abc", 0, "2026-01-01T00:00:00+00:00")
    assert (blocked, used) == (False, 0)
    assert len(pool.connections[8].calls) == 1
    assert pool.connections[8].calls[0][0].strip().startswith("SELECT used")


def test_factory_selects_sqlite_without_database_url_and_postgres_with_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sqlite_store = create_auth_store(tmp_path / "auth", "")
    assert isinstance(sqlite_store, AuthStore)
    assert (tmp_path / "auth" / "auth.sqlite3").exists()

    calls: list[str] = []

    class _FakePostgresStore:
        def __init__(self, database_url: str):
            calls.append(database_url)

    monkeypatch.setattr(auth_postgres, "PostgresAuthStore", _FakePostgresStore)
    fake_store = create_auth_store(tmp_path / "unused", "  postgresql://u:p@host/db  ")
    assert isinstance(fake_store, _FakePostgresStore)
    assert calls == ["postgresql://u:p@host/db"]


def test_settings_expose_database_backend_without_credentials_in_backend_name():
    sqlite_settings = Settings(_env_file=None, DATABASE_URL="")
    assert sqlite_settings.use_postgres is False
    assert sqlite_settings.auth_backend == "sqlite"

    postgres_settings = Settings(
        _env_file=None, DATABASE_URL="postgresql://user:secret@host/db"
    )
    assert postgres_settings.use_postgres is True
    assert postgres_settings.auth_backend == "postgres"
    assert "secret" not in postgres_settings.auth_backend


def test_sqlite_store_raises_shared_duplicate_error(tmp_path: Path):
    store = AuthStore(tmp_path / "auth")
    store.create_user("Alice", "alice@example.test", "2026-01-01T00:00:00+00:00")
    with pytest.raises(DuplicateUserError):
        store.create_user("alice", "other@example.test", "2026-01-01T00:00:00+00:00")
