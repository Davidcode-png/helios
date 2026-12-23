"""Shared FastAPI dependencies for route handlers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from src.domain.services.investigations import InvestigationService


def get_service(request: Request) -> InvestigationService:
    """Return the process-wide investigation service stored on the app state."""
    return request.app.state.service


def get_client_key(request: Request) -> str:
    """Per-client rate-limit key: first ``X-Forwarded-For`` hop when behind a proxy (Render)."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client and request.client.host else "unknown"


ServiceDep = Annotated[InvestigationService, Depends(get_service)]
ClientKeyDep = Annotated[str, Depends(get_client_key)]
