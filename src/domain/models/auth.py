"""Auth domain models: request principal, trial state and issued sessions."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Literal

VISITOR_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
USER_OWNER_PREFIX = "user:"
ANON_OWNER_PREFIX = "anon:"
ANON_IP_OWNER_PREFIX = "anon-ip:"
ANON_HASH_CHARS = 40


@dataclass(frozen=True)
class Principal:
    """Who is making one API request: a signed-in user or an anonymous visitor."""

    kind: Literal["user", "anon"]
    owner_key: str
    trial_key: str
    user_id: str | None = None
    username: str | None = None

    @property
    def is_authenticated(self) -> bool:
        return self.kind == "user"


@dataclass(frozen=True)
class TrialState:
    """Free-prompt allowance for an anonymous visitor."""

    limit: int
    used: int
    remaining: int
    exhausted: bool


@dataclass(frozen=True)
class IssuedSession:
    """A freshly issued bearer session returned once to the client."""

    token: str
    user_id: str
    username: str
    expires_utc: str


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:ANON_HASH_CHARS]


def anon_owner_key(visitor_id: str | None, client_key: str) -> str:
    """Stable, non-reversible scope for anonymous visitors.

    A valid client-generated visitor id is preferred so a visitor sees their own runs across
    requests; when it is missing or malformed we fall back to the hashed client host.
    """
    clean = (visitor_id or "").strip()
    if VISITOR_ID_PATTERN.fullmatch(clean):
        return f"{ANON_OWNER_PREFIX}{_digest(clean)}"
    return f"{ANON_IP_OWNER_PREFIX}{_digest(client_key)}"


__all__ = [
    "ANON_OWNER_PREFIX",
    "USER_OWNER_PREFIX",
    "VISITOR_ID_PATTERN",
    "IssuedSession",
    "Principal",
    "TrialState",
    "anon_owner_key",
]
