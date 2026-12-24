"""Postgres/Neon storage for users, hashed magic links, hashed sessions and trial usage.

Selected automatically when ``DATABASE_URL`` is configured. Only SHA-256 digests of magic-link
and session tokens are stored; raw tokens never reach the database. Schema creation is idempotent
so a fresh Neon branch works on first boot, and every mutation that must be atomic is expressed
as a single statement or a single transaction.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from psycopg import Connection, errors
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from src.core.auth_storage import (
    DuplicateUserError,
    MagicLinkRecord,
    SessionRecord,
    UserRecord,
)

POOL_MIN_SIZE = 1
POOL_MAX_SIZE = 5
POOL_TIMEOUT_S = 10.0

SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        username TEXT NOT NULL,
        email TEXT NOT NULL,
        created_utc TEXT NOT NULL
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_lower
    ON users (lower(username))
    """,
    """
    CREATE TABLE IF NOT EXISTS magic_links (
        token_hash TEXT PRIMARY KEY,
        username TEXT NOT NULL,
        email TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        expires_at DOUBLE PRECISION NOT NULL,
        consumed_at DOUBLE PRECISION
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        token_hash TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        expires_at DOUBLE PRECISION NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS trial_usage (
        trial_key TEXT PRIMARY KEY,
        used INTEGER NOT NULL DEFAULT 0,
        updated_utc TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_magic_links_expires ON magic_links(expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at)",
)

CONSUME_MAGIC_LINK_SQL = """
UPDATE magic_links
SET consumed_at = %s
WHERE token_hash = %s AND consumed_at IS NULL AND expires_at > %s
RETURNING token_hash, username, email, expires_at
"""

CONSUME_TRIAL_SQL = """
INSERT INTO trial_usage (trial_key, used, updated_utc)
VALUES (%s, 1, %s)
ON CONFLICT (trial_key) DO UPDATE
SET used = trial_usage.used + 1, updated_utc = EXCLUDED.updated_utc
WHERE trial_usage.used < %s
RETURNING used
"""


def normalize_postgres_url(database_url: str) -> str:
    """Return a ``postgresql://`` URL that requires TLS unless the URL already sets ``sslmode``.

    Raises:
        ValueError: when the URL is blank or not a Postgres connection string.
    """
    clean_url = (database_url or "").strip()
    if not clean_url:
        raise ValueError("DATABASE_URL must not be empty")
    parsed = urlsplit(clean_url)
    if parsed.scheme not in ("postgres", "postgresql"):
        raise ValueError("DATABASE_URL must use the postgresql:// or postgres:// scheme")
    query = parse_qsl(parsed.query, keep_blank_values=True)
    if not any(key.lower() == "sslmode" for key, _value in query):
        query.append(("sslmode", "require"))
    return urlunsplit(
        ("postgresql", parsed.netloc, parsed.path, urlencode(query), parsed.fragment)
    )


def _user_from_row(row: Mapping[str, Any]) -> UserRecord:
    return UserRecord(
        id=str(row["id"]),
        username=str(row["username"]),
        email=str(row["email"]),
        created_utc=str(row["created_utc"]),
    )


def _open_pool(conninfo: str) -> ConnectionPool:
    pool = ConnectionPool(
        conninfo,
        min_size=POOL_MIN_SIZE,
        max_size=POOL_MAX_SIZE,
        timeout=POOL_TIMEOUT_S,
        kwargs={"row_factory": dict_row},
        open=False,
    )
    pool.open(wait=True, timeout=POOL_TIMEOUT_S)
    return pool


class PostgresAuthStore:
    """Pooled Postgres store with the same contract as the SQLite ``AuthStore``."""

    def __init__(self, database_url: str, *, pool: ConnectionPool | None = None):
        conninfo = normalize_postgres_url(database_url)
        self._pool = pool if pool is not None else _open_pool(conninfo)
        try:
            self._init_schema()
        except Exception:
            self._pool.close()
            raise

    @contextmanager
    def _connection(self) -> Iterator[Connection[Any]]:
        with self._pool.connection(timeout=POOL_TIMEOUT_S) as connection:
            yield connection

    def _init_schema(self) -> None:
        with self._connection() as connection:
            for statement in SCHEMA_STATEMENTS:
                connection.execute(statement)

    def close(self) -> None:
        """Close the connection pool; safe to call more than once."""
        self._pool.close()

    # ------------------------------------------------------------------ users

    def find_user_by_username(self, username: str) -> UserRecord | None:
        """Return the account whose username matches case-insensitively, if any."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, username, email, created_utc
                FROM users
                WHERE lower(username) = lower(%s)
                LIMIT 1
                """,
                (username,),
            ).fetchone()
        return _user_from_row(row) if row is not None else None

    def create_user(self, username: str, email: str, created_utc: str) -> UserRecord:
        """Insert a new verified account; raises ``DuplicateUserError`` if the username is taken."""
        record = UserRecord(
            id=uuid.uuid4().hex,
            username=username,
            email=email,
            created_utc=created_utc,
        )
        try:
            with self._connection() as connection:
                connection.execute(
                    "INSERT INTO users (id, username, email, created_utc) VALUES (%s, %s, %s, %s)",
                    (record.id, record.username, record.email, record.created_utc),
                )
        except errors.UniqueViolation as exc:
            raise DuplicateUserError("username already exists") from exc
        return record

    # ------------------------------------------------------------- magic links

    def save_magic_link(
        self,
        *,
        token_hash: str,
        username: str,
        email: str,
        created_at: float,
        expires_at: float,
    ) -> None:
        """Store a hashed magic link, superseding any earlier pending link for the username."""
        with self._connection() as connection:
            connection.execute(
                """
                DELETE FROM magic_links
                WHERE lower(username) = lower(%s) AND consumed_at IS NULL
                """,
                (username,),
            )
            connection.execute(
                "DELETE FROM magic_links WHERE expires_at <= %s",
                (created_at,),
            )
            connection.execute(
                """
                INSERT INTO magic_links (token_hash, username, email, created_at, expires_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (token_hash, username, email, created_at, expires_at),
            )

    def consume_magic_link(self, token_hash: str, now: float) -> MagicLinkRecord | None:
        """Atomically mark a live unconsumed magic link as used and return its row."""
        with self._connection() as connection:
            row = connection.execute(
                CONSUME_MAGIC_LINK_SQL,
                (now, token_hash, now),
            ).fetchone()
        if row is None:
            return None
        return MagicLinkRecord(
            token_hash=str(row["token_hash"]),
            username=str(row["username"]),
            email=str(row["email"]),
            expires_at=float(row["expires_at"]),
        )

    # ---------------------------------------------------------------- sessions

    def create_session(
        self, *, token_hash: str, user_id: str, created_at: float, expires_at: float
    ) -> None:
        """Persist a hashed session token for a user."""
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO sessions (token_hash, user_id, created_at, expires_at)
                VALUES (%s, %s, %s, %s)
                """,
                (token_hash, user_id, created_at, expires_at),
            )

    def get_session_with_user(
        self, token_hash: str, now: float
    ) -> tuple[SessionRecord, UserRecord] | None:
        """Return the live session and its user, or ``None`` when missing/expired."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT s.token_hash, s.user_id, s.expires_at,
                       u.id, u.username, u.email, u.created_utc
                FROM sessions AS s
                JOIN users AS u ON u.id = s.user_id
                WHERE s.token_hash = %s AND s.expires_at > %s
                """,
                (token_hash, now),
            ).fetchone()
        if row is None:
            return None
        session = SessionRecord(
            token_hash=str(row["token_hash"]),
            user_id=str(row["user_id"]),
            expires_at=float(row["expires_at"]),
        )
        return session, _user_from_row(row)

    def delete_session(self, token_hash: str) -> None:
        """Remove one session by its token hash; deleting a missing session is a no-op."""
        with self._connection() as connection:
            connection.execute("DELETE FROM sessions WHERE token_hash = %s", (token_hash,))

    def delete_expired_sessions(self, now: float) -> None:
        """Prune expired sessions; called opportunistically when issuing new ones."""
        with self._connection() as connection:
            connection.execute("DELETE FROM sessions WHERE expires_at <= %s", (now,))

    # ------------------------------------------------------------ trial usage

    def trial_used(self, trial_key: str) -> int:
        """Return how many free prompts this visitor key has consumed."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT used FROM trial_usage WHERE trial_key = %s", (trial_key,)
            ).fetchone()
        return int(row["used"]) if row is not None else 0

    def consume_trial(self, trial_key: str, limit: int, updated_utc: str) -> tuple[bool, int]:
        """Atomically consume one trial prompt if fewer than ``limit`` were used."""
        with self._connection() as connection:
            if limit <= 0:
                row = connection.execute(
                    "SELECT used FROM trial_usage WHERE trial_key = %s", (trial_key,)
                ).fetchone()
                return False, int(row["used"]) if row is not None else 0
            row = connection.execute(
                CONSUME_TRIAL_SQL,
                (trial_key, updated_utc, limit),
            ).fetchone()
            if row is not None:
                return True, int(row["used"])
            row = connection.execute(
                "SELECT used FROM trial_usage WHERE trial_key = %s", (trial_key,)
            ).fetchone()
            return False, int(row["used"]) if row is not None else 0
