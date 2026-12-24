"""Investigation routes: uploads, sample runs, polling detail, history, frames and video."""

from __future__ import annotations

import math
from typing import Annotated

from fastapi import APIRouter, File, Form, Header, Query, UploadFile, status
from fastapi.responses import FileResponse

from src.core.storage import video_media_type
from src.domain.api.dependencies import ClientKeyDep, PrincipalDep, ServiceDep
from src.domain.schemas.investigation import (
    InvestigationCreated,
    InvestigationDetail,
    InvestigationSummary,
)
from src.domain.schemas.sample import SampleRunRequest
from src.domain.services import samples as samples_service
from src.domain.services.errors import ValidationError

router = APIRouter(prefix="/investigations", tags=["investigations"])

DEFAULT_LIST_LIMIT = 20
MAX_LIST_LIMIT = 100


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


@router.post("", response_model=InvestigationCreated, status_code=status.HTTP_202_ACCEPTED)
def create_investigation(
    service: ServiceDep,
    client: ClientKeyDep,
    principal: PrincipalDep,
    video: Annotated[UploadFile, File()],
    question: Annotated[str, Form()] = "",
    strategy: Annotated[str, Form()] = "agent",
    frames: Annotated[str | None, Form()] = None,
    start_s: Annotated[str | None, Form()] = None,
    end_s: Annotated[str | None, Form()] = None,
    max_steps: Annotated[str | None, Form()] = None,
    thinking_level: Annotated[str | None, Form()] = None,
    roboflow_key: Annotated[str | None, Header(alias="X-Roboflow-Key")] = None,
) -> InvestigationCreated:
    """Validate an uploaded video and queue its investigation job."""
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
            client_key=client,
            principal=principal,
            roboflow_key=roboflow_key,
            upload=video.file,
            filename=video.filename or "",
            options=options,
        )
    finally:
        video.file.close()


@router.post("/samples", response_model=InvestigationCreated, status_code=status.HTTP_202_ACCEPTED)
def create_sample_investigation(
    payload: SampleRunRequest,
    service: ServiceDep,
    client: ClientKeyDep,
    principal: PrincipalDep,
    roboflow_key: Annotated[str | None, Header(alias="X-Roboflow-Key")] = None,
) -> InvestigationCreated:
    """Queue an investigation for a bundled sample clip, filling in suggested defaults."""
    entry = samples_service.get_sample_entry(payload.sample_id)
    frames = payload.frames if payload.frames is not None else entry.suggested_frames
    options = service.validate_options(
        question=payload.question if payload.question is not None else entry.suggested_question,
        strategy=payload.strategy,
        frames=frames,
        start_s=payload.start_s,
        end_s=payload.end_s,
        max_steps=payload.max_steps,
        thinking_level=payload.thinking_level,
    )
    return service.create_sample(
        client_key=client,
        principal=principal,
        roboflow_key=roboflow_key,
        sample_id=payload.sample_id,
        options=options,
    )


@router.get("", response_model=list[InvestigationSummary])
def list_investigations(
    service: ServiceDep,
    principal: PrincipalDep,
    limit: int = Query(DEFAULT_LIST_LIMIT, ge=1, le=MAX_LIST_LIMIT),
) -> list[InvestigationSummary]:
    """Return newest-first summaries of the caller's own investigations."""
    return service.list_summaries(owner_key=principal.owner_key, limit=limit)


@router.get("/{run_id}", response_model=InvestigationDetail)
def get_investigation(
    run_id: str, service: ServiceDep, principal: PrincipalDep
) -> InvestigationDetail:
    """Return the full state of one investigation for polling clients."""
    return service.get_detail(run_id, owner_key=principal.owner_key)


@router.get("/{run_id}/frames/{index}")
def get_frame(
    run_id: str, index: int, service: ServiceDep, principal: PrincipalDep
) -> FileResponse:
    """Serve one sampled frame as a private-cacheable JPEG preview."""
    path = service.frame_file(run_id, index, owner_key=principal.owner_key)
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/{run_id}/video")
def get_video(run_id: str, service: ServiceDep, principal: PrincipalDep) -> FileResponse:
    """Serve the stored source video (Range requests are handled by FileResponse)."""
    path = service.video_file(run_id, owner_key=principal.owner_key)
    return FileResponse(
        path,
        media_type=video_media_type(path),
        headers={"Cache-Control": "private, max-age=300"},
    )
