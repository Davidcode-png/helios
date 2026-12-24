"""Authentication service: magic links via Brevo, hashed sessions and trial accounting.

Tokens (magic-link and session) are generated with ``secrets.token_urlsafe`` and only their
SHA-256 digests are persisted. Magic links are single-use, expire quickly, and are verified via a
POST body so mail scanners that prefetch links cannot consume them.
"""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
import threading
import time
from collections import deque
from datetime import UTC, datetime
from urllib.parse import quote

from helios.brevo import BrevoClient, BrevoError, MagicLinkEmail
from helios.cost import utc_now_iso
from src.core.auth_storage import (
    AuthStoreProtocol,
    DuplicateUserError,
    UserRecord,
    create_auth_store,
)
from src.core.config import settings
from src.domain.models.auth import (
    ANON_OWNER_PREFIX,
    USER_OWNER_PREFIX,
    IssuedSession,
    Principal,
    TrialState,
    anon_owner_key,
)
from src.domain.services.errors import (
    RateLimitError,
    ServiceUnavailableError,
    TrialExhaustedError,
    UnauthorizedError,
    ValidationError,
)

logger = logging.getLogger(__name__)

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,31}$")
EMAIL_PATTERN = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[A-Za-z]{2,24}$")
TOKEN_BYTES = 32
MAGIC_LINK_WINDOW_S = 900.0
INVALID_LINK_MESSAGE = "This sign-in link is invalid or has expired. Request a new one."
MAGIC_LINK_SENT_DETAIL = (
    "If that username and email match, a sign-in link is on its way. Check your inbox."
)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds")


class AuthService:
    """Synchronous auth core used by the API routes and the investigation service."""

    def __init__(self, store: AuthStoreProtocol | None = None):
        self.store = store or create_auth_store(settings.auth_dir, settings.database_url)
        self._lock = threading.Lock()
        self._magic_link_requests: dict[str, deque[float]] = {}

    # ------------------------------------------------------------- identity

    def anon_owner(self, visitor_id: str | None, client_key: str) -> str:
        """Scope key for anonymous data: hashed visitor id, else hashed client host."""
        return anon_owner_key(visitor_id, client_key)

    def resolve_principal(
        self,
        *,
        session_token: str | None,
        visitor_id: str | None,
        client_key: str,
        strict: bool = True,
    ) -> Principal:
        """Resolve a bearer session into a user, or fall back to the anonymous visitor.

        With ``strict=True`` a supplied but invalid/expired token raises ``UnauthorizedError`` so
        clients clear stale credentials; permissive mode is used only by the session bootstrap.
        """
        if session_token:
            found = self.store.get_session_with_user(_hash_token(session_token), time.time())
            if found is not None:
                _session, user = found
                return Principal(
                    kind="user",
                    owner_key=f"{USER_OWNER_PREFIX}{user.id}",
                    trial_key=f"{ANON_OWNER_PREFIX}{user.id}",
                    user_id=user.id,
                    username=user.username,
                )
            if strict:
                raise UnauthorizedError("Your session has expired. Sign in again.")
        owner_key = self.anon_owner(visitor_id, client_key)
        return Principal(kind="anon", owner_key=owner_key, trial_key=owner_key)

    # ---------------------------------------------------------------- trial

    def trial_status(self, trial_key: str) -> TrialState:
        """Current free-prompt allowance for an anonymous visitor key."""
        limit = settings.trial_runs
        used = self.store.trial_used(trial_key)
        remaining = max(0, limit - used)
        return TrialState(limit=limit, used=used, remaining=remaining, exhausted=used >= limit)

    def _trial_exhausted_message(self) -> str:
        return (
            f"You've used all {settings.trial_runs} free prompts. Sign in with your username and "
            "add your Roboflow key to keep investigating."
        )

    def require_trial(self, trial_key: str) -> TrialState:
        """Raise ``TrialExhaustedError`` when the visitor has no free prompts left."""
        status = self.trial_status(trial_key)
        if status.exhausted:
            raise TrialExhaustedError(self._trial_exhausted_message())
        return status

    def consume_trial(self, trial_key: str) -> TrialState:
        """Atomically consume one free prompt, raising when the allowance is exhausted."""
        limit = settings.trial_runs
        ok, used = self.store.consume_trial(trial_key, limit, utc_now_iso())
        if not ok:
            raise TrialExhaustedError(self._trial_exhausted_message())
        remaining = max(0, limit - used)
        return TrialState(limit=limit, used=used, remaining=remaining, exhausted=used >= limit)

    # ---------------------------------------------------------- magic links

    @staticmethod
    def _normalize_credentials(username: str, email: str) -> tuple[str, str]:
        clean_username = (username or "").strip()
        clean_email = (email or "").strip().lower()
        if not USERNAME_PATTERN.fullmatch(clean_username):
            raise ValidationError(
                "username must be 3-32 characters: letters, digits, dots, dashes or underscores, "
                "starting with a letter or digit"
            )
        if not EMAIL_PATTERN.fullmatch(clean_email):
            raise ValidationError("enter a valid email address")
        return clean_username, clean_email

    def _check_magic_link_rate(self, client_key: str) -> None:
        now = time.monotonic()
        limit = settings.magic_links_per_window
        with self._lock:
            history = self._magic_link_requests.setdefault(client_key, deque())
            while history and now - history[0] > MAGIC_LINK_WINDOW_S:
                history.popleft()
            if len(history) >= limit:
                raise RateLimitError(
                    "too many sign-in emails requested; wait a few minutes before trying again"
                )
            history.append(now)

    def request_magic_link(self, *, username: str, email: str, client_key: str) -> int:
        """Email a single-use sign-in link when the username/email pair is valid and free.

        Returns the link lifetime in minutes. The response is intentionally generic: a username
        already tied to a different email is silently ignored, never emailed.
        """
        clean_username, clean_email = self._normalize_credentials(username, email)
        if not settings.magic_link_ready:
            raise ServiceUnavailableError(
                "email sign-in is not configured on this server: "
                "missing BREVO_API_KEY or BREVO_SENDER_EMAIL"
            )
        self._check_magic_link_rate(client_key)

        existing = self.store.find_user_by_username(clean_username)
        if existing is not None and existing.email.lower() != clean_email:
            logger.info("magic link request ignored for username=%s (email mismatch)", clean_username)
            return settings.magic_link_ttl_minutes

        now = time.time()
        expires_minutes = settings.magic_link_ttl_minutes
        expires_at = now + expires_minutes * 60.0
        token = secrets.token_urlsafe(TOKEN_BYTES)
        self.store.save_magic_link(
            token_hash=_hash_token(token),
            username=clean_username,
            email=clean_email,
            created_at=now,
            expires_at=expires_at,
        )
        magic_link = f"{settings.magic_link_callback_url}?token={quote(token, safe='')}"
        message = MagicLinkEmail(
            to_email=clean_email,
            username=clean_username,
            magic_link=magic_link,
            expires_minutes=expires_minutes,
        )
        try:
            with BrevoClient(
                api_key=settings.BREVO_API_KEY,
                sender_email=settings.BREVO_SENDER_EMAIL,
                sender_name=settings.BREVO_SENDER_NAME,
            ) as brevo:
                brevo.send_magic_link(message)
        except BrevoError as exc:
            logger.error(
                "Brevo rejected the sign-in email: status=%s message=%s",
                exc.status_code,
                exc.message,
            )
            raise ServiceUnavailableError(
                "could not send the sign-in email right now; try again in a moment"
            ) from None
        logger.info("magic link email sent for username=%s", clean_username)
        return expires_minutes

    # ------------------------------------------------------ verify / logout

    def _resolve_or_create_user(self, username: str, email: str) -> UserRecord:
        existing = self.store.find_user_by_username(username)
        if existing is not None:
            if existing.email.lower() == email.lower():
                return existing
            raise UnauthorizedError(INVALID_LINK_MESSAGE)
        try:
            return self.store.create_user(username, email, utc_now_iso())
        except DuplicateUserError:
            # Another request created the username first; only honour it for the same email.
            raced = self.store.find_user_by_username(username)
            if raced is not None and raced.email.lower() == email.lower():
                return raced
            raise UnauthorizedError(INVALID_LINK_MESSAGE) from None

    def verify_magic_link(self, token: str) -> IssuedSession:
        """Consume a magic link once and issue a fresh bearer session."""
        clean_token = (token or "").strip()
        if not clean_token or len(clean_token) > 512:
            raise UnauthorizedError(INVALID_LINK_MESSAGE)
        now = time.time()
        link = self.store.consume_magic_link(_hash_token(clean_token), now)
        if link is None:
            raise UnauthorizedError(INVALID_LINK_MESSAGE)
        user = self._resolve_or_create_user(link.username, link.email)
        session_token = secrets.token_urlsafe(TOKEN_BYTES)
        expires_at = now + settings.session_ttl_days * 86400.0
        self.store.delete_expired_sessions(now)
        self.store.create_session(
            token_hash=_hash_token(session_token),
            user_id=user.id,
            created_at=now,
            expires_at=expires_at,
        )
        logger.info("signed in user=%s via magic link", user.id)
        return IssuedSession(
            token=session_token,
            user_id=user.id,
            username=user.username,
            expires_utc=_iso_utc(expires_at),
        )

    def logout(self, session_token: str | None) -> None:
        """Revoke one session token; unknown or missing tokens are ignored."""
        clean_token = (session_token or "").strip()
        if clean_token:
            self.store.delete_session(_hash_token(clean_token))
