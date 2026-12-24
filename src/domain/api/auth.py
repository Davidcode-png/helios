"""Auth routes: session bootstrap, magic-link request/verify and logout."""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from src.core.config import settings
from src.domain.api.dependencies import (
    AuthDep,
    ClientKeyDep,
    SessionTokenDep,
    VisitorIdDep,
)
from src.domain.models.auth import TrialState
from src.domain.schemas.auth import (
    AuthSessionResponse,
    AuthUser,
    MagicLinkRequest,
    MagicLinkSent,
    SessionInfo,
    TrialInfo,
    VerifyRequest,
)
from src.domain.services.auth import MAGIC_LINK_SENT_DETAIL

router = APIRouter(prefix="/auth", tags=["auth"])


def _trial_info(state: TrialState) -> TrialInfo:
    return TrialInfo(
        limit=state.limit,
        used=state.used,
        remaining=state.remaining,
        exhausted=state.exhausted,
    )


@router.get("/session", response_model=SessionInfo)
def read_session(
    auth: AuthDep,
    client: ClientKeyDep,
    visitor: VisitorIdDep,
    token: SessionTokenDep,
) -> SessionInfo:
    """Report the current user (if any), free prompts remaining and sign-in readiness."""
    principal = auth.resolve_principal(
        session_token=token,
        visitor_id=visitor,
        client_key=client,
        strict=False,
    )
    trial = auth.trial_status(auth.anon_owner(visitor, client))
    user = (
        AuthUser(id=principal.user_id or "", username=principal.username or "")
        if principal.is_authenticated
        else None
    )
    return SessionInfo(
        authenticated=principal.is_authenticated,
        user=user,
        trial=_trial_info(trial),
        magic_link_ready=settings.magic_link_ready,
        roboflow_server_ready=settings.roboflow_server_ready,
    )


@router.post("/magic-link", response_model=MagicLinkSent, status_code=status.HTTP_202_ACCEPTED)
def request_magic_link(
    payload: MagicLinkRequest,
    auth: AuthDep,
    client: ClientKeyDep,
) -> MagicLinkSent:
    """Email a one-time sign-in link; the response is generic to avoid account enumeration."""
    expires_minutes = auth.request_magic_link(
        username=payload.username,
        email=payload.email,
        client_key=client,
    )
    return MagicLinkSent(detail=MAGIC_LINK_SENT_DETAIL, expires_minutes=expires_minutes)


@router.post("/verify", response_model=AuthSessionResponse)
def verify_magic_link(
    payload: VerifyRequest,
    auth: AuthDep,
    client: ClientKeyDep,
    visitor: VisitorIdDep,
) -> AuthSessionResponse:
    """Consume the emailed token and return a fresh bearer session token once."""
    issued = auth.verify_magic_link(payload.token)
    trial = auth.trial_status(auth.anon_owner(visitor, client))
    return AuthSessionResponse(
        token=issued.token,
        expires_utc=issued.expires_utc,
        user=AuthUser(id=issued.user_id, username=issued.username),
        trial=_trial_info(trial),
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(auth: AuthDep, token: SessionTokenDep) -> Response:
    """Revoke the presented session token; idempotent when absent or already revoked."""
    auth.logout(token)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
