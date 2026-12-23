"""Routes for bundled sample clips."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import FileResponse

from src.core.storage import video_media_type
from src.domain.schemas.sample import SampleInfo
from src.domain.services import samples as samples_service

router = APIRouter(prefix="/samples", tags=["samples"])


@router.get("", response_model=list[SampleInfo])
def list_samples() -> list[SampleInfo]:
    """List bundled demo clips with URLs for their posters and videos."""
    return samples_service.list_samples()


@router.get("/{sample_id}/poster")
def get_sample_poster(sample_id: str) -> FileResponse:
    """Serve the poster JPEG of a bundled sample."""
    path = samples_service.sample_file(sample_id, "poster")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/{sample_id}/video")
def get_sample_video(sample_id: str) -> FileResponse:
    """Serve a bundled sample video (Range requests are handled by FileResponse)."""
    path = samples_service.sample_file(sample_id, "video")
    return FileResponse(
        path,
        media_type=video_media_type(path),
        headers={"Cache-Control": "public, max-age=3600"},
    )
