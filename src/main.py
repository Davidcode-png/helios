"""FastAPI application for the Helios investigation API.

Run locally with ``uv run helios-web`` (or ``uvicorn src.main:app --app-dir backend``). Importing
this module exposes ``app`` built from the shared settings; tests monkeypatch settings attributes
and call ``create_app()`` for isolated temporary storage, limits and fake keys.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.core.config import API_PREFIX, settings
from src.core.lifespan import lifespan
from src.domain.api.errors import service_error_handler
from src.domain.api.router import api_router
from src.domain.services.auth import AuthService
from src.domain.services.errors import ServiceError
from src.domain.services.investigations import InvestigationService


def create_app() -> FastAPI:
    """Build the API app around a fresh investigation service."""
    app = FastAPI(
        lifespan=lifespan,
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        summary="Evidence-grounded autonomous VideoQA",
        description=(
            "Upload a short video (or run a bundled sample), ask a question, and poll the "
            "investigation for sampled frames, the answer, tool observations, the controller "
            "trace and imputed cost."
        ),
    )
    auth_service = AuthService()
    app.state.auth = auth_service
    app.state.service = InvestigationService(auth=auth_service)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Retry-After"],
    )
    app.add_exception_handler(ServiceError, service_error_handler)
    app.include_router(api_router, prefix=API_PREFIX)
    return app


app = create_app()
