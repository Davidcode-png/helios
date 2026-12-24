"""Auth storage contract plus the SQLite fallback for local development and tests.

Only SHA-256 digests of magic-link and session tokens are stored; raw tokens exist solely in the
email link / response that delivers them. Production deployments can set ``DATABASE_URL`` to use
the pooled Postgres/Neon implementation; otherwise the database lives under ``<data_dir>/auth``.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

AUTH_DB_FILENAME = "auth.sqlite3"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL COLLATE NOCASE UNIQUE,
    email TEXT NOT NULL,
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS magic_links (
    token_hash TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    email TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    consumed_at REAL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS trial_usage (
    trial_key TEXT PRIMARY KEY,
    used INTEGER NOT NULL DEFAULT 0,
    updated_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_magic_links_expires ON magic_links(expires_at);
CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);
"""


@dataclass(frozen=True)
class UserRecord:
    """One registered Helios account."""

    id: str
    username: str
    email: str
    created_utc: str


@dataclass(frozen=True)
class MagicLinkRecord:
    """A consumed magic-link row (token hash only) carrying its pending username/email."""

    token_hash: str
    username: str
    email: str
    expires_at: float


@dataclass(frozen=True)
class SessionRecord:
    """One active session row (token hash only) linked to a user."""

    token_hash: str
    user_id: str
    expires_at: float


class DuplicateUserError(Exception):
    """Raised when a username is already taken by another account."""


class AuthStoreProtocol(Protocol):
    """Backend-agnostic contract implemented by the SQLite and Postgres stores."""

    def find_user_by_username(self, username: str) -> UserRecord | None: ...

    def create_user(self, username: str, email: str, created_utc: str) -> UserRecord: ...

    def save_magic_link(
        self,
        *,
        token_hash: str,
        username: str,
        email: str,
        created_at: float,
        expires_at: float,
    ) -> None: ...

    def consume_magic_link(self, token_hash: str, now: float) -> MagicLinkRecord | None: ...

    def create_session(
        self, *, token_hash: str, user_id: str, created_at: float, expires_at: float
    ) -> None: ...

    def get_session_with_user(
        self, token_hash: str, now: float
    ) -> tuple[SessionRecord, UserRecord] | None: ...

    def delete_session(self, token_hash: str) -> None: ...

    def delete_expired_sessions(self, now: float) -> None: ...

    def trial_used(self, trial_key: str) -> int: ...

    def consume_trial(self, trial_key: str, limit: int, updated_utc: str) -> tuple[bool, int]: ...


def _user_from_row(row: sqlite3.Row) -> UserRecord:
    return UserRecord(
        id=str(row["id"]),
        username=str(row["username"]),
        email=str(row["email"]),
        created_utc=str(row["created_utc"]),
    )


class AuthStore:
    """Thread-safe-by-connection SQLite store for auth and trial data."""

    def __init__(self, auth_dir: Path | str):
        self.auth_dir = Path(auth_dir)
        self.auth_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.auth_dir / AUTH_DB_FILENAME
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA busy_timeout = 5000")
            yield connection
        finally:
            connection.close()

    def _init_schema(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA)

    # ------------------------------------------------------------------ users

    def find_user_by_username(self, username: str) -> UserRecord | None:
        """Return the account whose username matches case-insensitively, if any."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, username, email, created_utc FROM users WHERE username = ? COLLATE NOCASE",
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
            with self._connect() as connection:
                with connection:
                    connection.execute(
                        "INSERT INTO users (id, username, email, created_utc) VALUES (?, ?, ?, ?)",
                        (record.id, record.username, record.email, record.created_utc),
                    )
        except sqlite3.IntegrityError as exc:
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
        with self._connect() as connection:
            with connection:
                connection.execute(
                    "DELETE FROM magic_links WHERE username = ? COLLATE NOCASE AND consumed_at IS NULL",
                    (username,),
                )
                connection.execute(
                    "DELETE FROM magic_links WHERE expires_at <= ?",
                    (created_at,),
                )
                connection.execute(
                    """
                    INSERT INTO magic_links (token_hash, username, email, created_at, expires_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (token_hash, username, email, created_at, expires_at),
                )

    def consume_magic_link(self, token_hash: str, now: float) -> MagicLinkRecord | None:
        """Atomically mark a live unconsumed magic link as used and return its row."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    """
                    SELECT token_hash, username, email, expires_at
                    FROM magic_links
                    WHERE token_hash = ? AND consumed_at IS NULL AND expires_at > ?
                    """,
                    (token_hash, now),
                ).fetchone()
                if row is None:
                    return None
                connection.execute(
                    "UPDATE magic_links SET consumed_at = ? WHERE token_hash = ?",
                    (now, token_hash),
                )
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
        with self._connect() as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO sessions (token_hash, user_id, created_at, expires_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (token_hash, user_id, created_at, expires_at),
                )

    def get_session_with_user(
        self, token_hash: str, now: float
    ) -> tuple[SessionRecord, UserRecord] | None:
        """Return the live session and its user, or ``None`` when missing/expired."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT s.token_hash, s.user_id, s.expires_at,
                       u.id, u.username, u.email, u.created_utc
                FROM sessions AS s
                JOIN users AS u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?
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
        with self._connect() as connection:
            with connection:
                connection.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    def delete_expired_sessions(self, now: float) -> None:
        """Prune expired sessions; called opportunistically when issuing new ones."""
        with self._connect() as connection:
            with connection:
                connection.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))

    # ------------------------------------------------------------ trial usage

    def trial_used(self, trial_key: str) -> int:
        """Return how many free prompts this visitor key has consumed."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT used FROM trial_usage WHERE trial_key = ?", (trial_key,)
            ).fetchone()
        return int(row["used"]) if row is not None else 0

    def consume_trial(self, trial_key: str, limit: int, updated_utc: str) -> tuple[bool, int]:
        """Atomically consume one trial prompt if fewer than ``limit`` were used."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT used FROM trial_usage WHERE trial_key = ?", (trial_key,)
                ).fetchone()
                used = int(row["used"]) if row is not None else 0
                if used >= limit:
                    return False, used
                new_used = used + 1
                connection.execute(
                    """
                    INSERT INTO trial_usage (trial_key, used, updated_utc)
                    VALUES (?, ?, ?)
                    ON CONFLICT(trial_key)
                    DO UPDATE SET used = excluded.used, updated_utc = excluded.updated_utc
                    """,
                    (trial_key, new_used, updated_utc),
                )
        return True, new_used


def create_auth_store(
    auth_dir: Path | str, database_url: str = ""
) -> AuthStoreProtocol:
    """Build the Postgres store when ``DATABASE_URL`` is set, else the SQLite fallback."""
    clean_url = (database_url or "").strip()
    if clean_url:
        from src.core.auth_postgres import PostgresAuthStore

        return PostgresAuthStore(clean_url)
    return AuthStore(auth_dir)
