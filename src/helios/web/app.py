"""FastAPI app for the Helios investigation API.

Routes stay thin: parse/validate transport details, delegate to ``InvestigationService``, and map
``ServiceError`` subclasses to JSON errors with the right HTTP status. The app is created by
``create_app`` so tests can inject their own ``WebSettings`` and temporary directories.

Run locally with ``uv run helios-web`` (or ``uvicorn helios.web.app:app``); on Render the
``helios-web`` script binds ``$PORT`` from the process environment.
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from helios import config
from helios.web.models import (
    HealthResponse,
    InvestigationCreated,
    InvestigationDetail,
    InvestigationSummary,
    SampleInfo,
    SampleRunRequest,
)
from helios.web.service import (
    InvestigationService,
    ServiceError,
    ValidationError,
    WebSettings,
)

logger = logging.getLogger(__name__)

API_VERSION = "0.1.0"
DEFAULT_LIST_LIMIT = 20
MAX_LIST_LIMIT = 100

VIDEO_MEDIA_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".ts": "video/mp2t",
    ".flv": "video/x-flv",
    ".wmv": "video/x-ms-wmv",
    ".3gp": "video/3gpp",
}


def _client_key(request: Request) -> str:
    """Per-client rate-limit key: first ``X-Forwarded-For`` hop when behind a proxy (Render)."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client and request.client.host else "unknown"


def _parse_int(name: str, raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        raise ValidationError(f"{name} must be an integer") from None


def _parse_optional_float(name: str, raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        raise ValidationError(f"{name} must be a number") from None
    if not math.isfinite(value):
        raise ValidationError(f"{name} must be a finite number")
    return value


def _video_media_type(path: Path) -> str:
    return VIDEO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")


def create_app(settings: WebSettings | None = None) -> FastAPI:
    """Build the FastAPI application; ``settings`` defaults to ``WebSettings.from_env()``."""
    if settings is None:
        config.load_env()
        settings = WebSettings.from_env()
    service = InvestigationService(settings)

    app = FastAPI(
        title="Helios API",
        version=API_VERSION,
        summary="Evidence-grounded autonomous VideoQA",
        description=(
            "Upload a short video (or run a bundled sample), ask a question, and poll the "
            "investigation for sampled frames, the answer, tool observations, the controller "
            "trace and imputed cost."
        ),
    )
    app.state.service = service
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Retry-After"],
    )

    @app.exception_handler(ServiceError)
    async def _service_error(_request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content={"detail": str(exc)}, headers=exc.headers
        )

    @app.get("/", tags=["system"])
    def index() -> dict[str, str]:
        return {
            "service": "helios",
            "version": API_VERSION,
            "docs": "/docs",
            "health": "/api/health",
        }

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return service.health()

    @app.get("/api/samples", response_model=list[SampleInfo], tags=["samples"])
    def list_samples() -> list[SampleInfo]:
        return service.samples()

    @app.get("/api/samples/{sample_id}/poster", tags=["samples"])
    def sample_poster(sample_id: str) -> FileResponse:
        path = service.sample_file(sample_id, "poster")
        return FileResponse(
            path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/samples/{sample_id}/video", tags=["samples"])
    def sample_video(sample_id: str) -> FileResponse:
        path = service.sample_file(sample_id, "video")
        return FileResponse(
            path,
            media_type=_video_media_type(path),
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.post(
        "/api/investigations",
        response_model=InvestigationCreated,
        status_code=202,
        tags=["investigations"],
    )
    def create_investigation(
        request: Request,
        video: Annotated[UploadFile, File()],
        question: Annotated[str, Form()] = "",
        strategy: Annotated[str, Form()] = "agent",
        frames: Annotated[str | None, Form()] = None,
        start_s: Annotated[str | None, Form()] = None,
        end_s: Annotated[str | None, Form()] = None,
        max_steps: Annotated[str | None, Form()] = None,
        thinking_level: Annotated[str | None, Form()] = None,
    ) -> InvestigationCreated:
        options = service.validate_options(
            question=question,
            strategy=strategy,
            frames=_parse_int("frames", frames, 8),
            start_s=_parse_optional_float("start_s", start_s),
            end_s=_parse_optional_float("end_s", end_s),
            max_steps=_parse_int("max_steps", max_steps, 6),
            thinking_level=(thinking_level or "").strip() or None,
        )
        try:
            return service.create_upload(
                client_key=_client_key(request),
                upload=video.file,
                filename=video.filename or "",
                options=options,
            )
        finally:
            video.file.close()

    @app.post(
        "/api/investigations/samples",
        response_model=InvestigationCreated,
        status_code=202,
        tags=["investigations"],
    )
    def create_sample_investigation(
        payload: SampleRunRequest, request: Request
    ) -> InvestigationCreated:
        entry = service.sample_entry(payload.sample_id)
        frames = payload.frames if payload.frames is not None else entry.suggested_frames
        options = service.validate_options(
            question=(
                payload.question if payload.question is not None else entry.suggested_question
            ),
            strategy=payload.strategy,
            frames=frames,
            start_s=payload.start_s,
            end_s=payload.end_s,
            max_steps=payload.max_steps,
            thinking_level=payload.thinking_level,
        )
        return service.create_sample(
            client_key=_client_key(request), sample_id=payload.sample_id, options=options
        )

    @app.get(
        "/api/investigations",
        response_model=list[InvestigationSummary],
        tags=["investigations"],
    )
    def list_investigations(
        limit: int = Query(DEFAULT_LIST_LIMIT, ge=1, le=MAX_LIST_LIMIT),
    ) -> list[InvestigationSummary]:
        return service.list_summaries(limit=limit)

    @app.get(
        "/api/investigations/{run_id}",
        response_model=InvestigationDetail,
        tags=["investigations"],
    )
    def get_investigation(run_id: str) -> InvestigationDetail:
        return service.get_detail(run_id)

    @app.get("/api/investigations/{run_id}/frames/{index}", tags=["investigations"])
    def get_frame(run_id: str, index: int) -> FileResponse:
        path = service.frame_file(run_id, index)
        return FileResponse(
            path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400, immutable"},
        )

    @app.get("/api/investigations/{run_id}/video", tags=["investigations"])
    def get_video(run_id: str) -> FileResponse:
        path = service.video_file(run_id)
        return FileResponse(
            path,
            media_type=_video_media_type(path),
            headers={"Cache-Control": "private, max-age=300"},
        )

    return app


app = create_app()


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: ``helios-web [--host HOST] [--port PORT]`` (Render sets ``$PORT``)."""
    parser = argparse.ArgumentParser(prog="helios-web", description="Run the Helios API server.")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    parser.add_argument("--log-level", default="info", help="uvicorn log level (default: info)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")

    import uvicorn

    config.load_env()
    uvicorn.run(
        create_app(WebSettings.from_env()),
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
