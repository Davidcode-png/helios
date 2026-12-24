"""Shared FastAPI dependencies for route handlers: service, client key, auth principal."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from src.domain.models.auth import Principal
from src.domain.services.auth import AuthService
from src.domain.services.investigations import InvestigationService


def get_service(request: Request) -> InvestigationService:
    """Return the process-wide investigation service stored on the app state."""
    return request.app.state.service


def get_auth(request: Request) -> AuthService:
    """Return the process-wide auth service stored on the app state."""
    return request.app.state.auth


def get_client_key(request: Request) -> str:
    """Per-client rate-limit key: first ``X-Forwarded-For`` hop when behind a proxy (Render)."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client and request.client.host else "unknown"


def bearer_token_from_header(authorization: str | None) -> str | None:
    """Extract the token from an ``Authorization: Bearer <token>`` header, if well formed."""
    if not authorization:
        return None
    scheme, _, token = authorization.strip().partition(" ")
    if scheme.lower() != "bearer":
        return None
    cleaned = token.strip()
    return cleaned or None


def get_session_token(request: Request) -> str | None:
    """Return the bearer token supplied on the request, if any."""
    return bearer_token_from_header(request.headers.get("authorization"))


def get_visitor_id(request: Request) -> str | None:
    """Return the client-generated anonymous visitor id header, if present."""
    value = request.headers.get("x-helios-visitor", "").strip()
    return value or None


ServiceDep = Annotated[InvestigationService, Depends(get_service)]
AuthDep = Annotated[AuthService, Depends(get_auth)]
ClientKeyDep = Annotated[str, Depends(get_client_key)]
SessionTokenDep = Annotated[str | None, Depends(get_session_token)]
VisitorIdDep = Annotated[str | None, Depends(get_visitor_id)]


def get_principal(request: Request, auth: AuthDep) -> Principal:
    """Resolve the caller to a signed-in user or anonymous visitor.

    Any supplied ``Authorization`` header must carry a valid session: an invalid or expired token
    yields ``401`` so the client clears it instead of silently acting as a different visitor.
    """
    authorization = request.headers.get("authorization", "").strip()
    return auth.resolve_principal(
        session_token=bearer_token_from_header(authorization),
        visitor_id=get_visitor_id(request),
        client_key=get_client_key(request),
        strict=bool(authorization),
    )


PrincipalDep = Annotated[Principal, Depends(get_principal)]
