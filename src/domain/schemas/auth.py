"""Schemas for magic-link sign-in, sessions and trial status."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class MagicLinkRequest(BaseModel):
    """Username + email submitted to request a one-time sign-in link."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=32)
    email: str = Field(min_length=3, max_length=254)


class MagicLinkSent(BaseModel):
    """Generic acknowledgement that never reveals whether the username/email matched."""

    detail: str
    expires_minutes: int


class VerifyRequest(BaseModel):
    """Single-use token from the magic link, submitted in the request body."""

    model_config = ConfigDict(extra="forbid")

    token: str = Field(min_length=1, max_length=512)


class AuthUser(BaseModel):
    """Public account identity."""

    id: str
    username: str


class TrialInfo(BaseModel):
    """Free prompts remaining for this visitor."""

    limit: int
    used: int
    remaining: int
    exhausted: bool


class AuthSessionResponse(BaseModel):
    """Response to a successful magic-link verification; ``token`` is shown only here."""

    token: str
    expires_utc: str
    user: AuthUser
    trial: TrialInfo


class SessionInfo(BaseModel):
    """Current session and trial state for frontend bootstrap."""

    authenticated: bool
    user: AuthUser | None = None
    trial: TrialInfo
    magic_link_ready: bool
    roboflow_server_ready: bool


__all__ = [
    "AuthSessionResponse",
    "AuthUser",
    "MagicLinkRequest",
    "MagicLinkSent",
    "SessionInfo",
    "TrialInfo",
    "VerifyRequest",
]
