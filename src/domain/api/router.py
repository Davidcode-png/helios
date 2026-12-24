"""Aggregate all API route modules under one router."""

from __future__ import annotations

from fastapi import APIRouter

from src.domain.api.auth import router as auth_router
from src.domain.api.health import router as health_router
from src.domain.api.investigations import router as investigations_router
from src.domain.api.samples import router as samples_router
from src.domain.schemas.health import ServiceIndex
from src.domain.services import health as health_service

api_router = APIRouter()


@api_router.get("", response_model=ServiceIndex, tags=["system"])
def read_index() -> ServiceIndex:
    """Return service metadata and links to docs and health at the API root."""
    return health_service.get_index()


api_router.include_router(health_router)
api_router.include_router(auth_router)
api_router.include_router(samples_router)
api_router.include_router(investigations_router)
