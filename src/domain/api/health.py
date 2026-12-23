"""System routes: health and readiness."""

from __future__ import annotations

from fastapi import APIRouter

from src.domain.schemas.health import HealthResponse
from src.domain.services import health as health_service

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def read_health() -> HealthResponse:
    """Report key availability, ledger budget and server limits without exposing secrets."""
    return health_service.get_health()
