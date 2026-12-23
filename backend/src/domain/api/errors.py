"""Map service-layer exceptions onto JSON HTTP responses."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse

from src.domain.services.errors import ServiceError


async def service_error_handler(_request: Request, exc: ServiceError) -> JSONResponse:
    """Render a ``ServiceError`` as ``{"detail": ...}`` with its status code and headers."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": str(exc)},
        headers=exc.headers,
    )
