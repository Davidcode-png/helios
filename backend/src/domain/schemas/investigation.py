"""Schemas for investigation creation, summaries, detail, frames and video."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.domain.schemas.base import RunStatus, StrategyName


class InvestigationCreated(BaseModel):
    """Returned with HTTP 202 as soon as a run is queued."""

    id: str
    run_id: str
    status: RunStatus
    status_url: str


class FrameRef(BaseModel):
    """One sampled frame with its timestamp label and image URL."""

    index: int
    timestamp_s: float
    label: str
    image_url: str


class VideoDetail(BaseModel):
    """Facts about the source video and the sampled frames derived from it."""

    filename: str
    source: Literal["upload", "sample"]
    sample_id: str | None = None
    duration_s: float
    width: int
    height: int
    fps: float | None = None
    codec: str | None = None
    n_frames_sampled: int
    frame_width: int | None = None
    frame_height: int | None = None
    size_bytes: int
    browser_playable: bool


class InvestigationSummary(BaseModel):
    """Compact history row for the run list."""

    id: str
    status: RunStatus
    stage: str
    created_utc: str
    question: str
    strategy: StrategyName
    video_filename: str | None = None
    duration_s: float | None = None
    n_frames: int = 0
    answer: str | None = None
    error_message: str | None = None
    usd: float = 0.0
    wall_s: float | None = None


class InvestigationDetail(BaseModel):
    """Everything known about one run: request, sampled frames, evidence, trace and cost."""

    id: str
    run_id: str
    status: RunStatus
    stage: str
    created_utc: str
    updated_utc: str
    started_utc: str | None = None
    finished_utc: str | None = None
    question: str
    strategy: StrategyName
    config: dict[str, Any] = Field(default_factory=dict)
    video: VideoDetail | None = None
    sampling: dict[str, Any] | None = None
    frames: list[FrameRef] = Field(default_factory=list)
    answer: str | None = None
    raw_answer: str = ""
    error: dict[str, Any] | None = None
    controller: dict[str, Any] | None = None
    observations: list[dict[str, Any]] = Field(default_factory=list)
    strategy_config: dict[str, Any] = Field(default_factory=dict)
    cost: dict[str, Any] | None = None
    n_calls: int = 0
    usd: float = 0.0
    credits: float = 0.0
    wall_s: float | None = None
    video_url: str | None = None


__all__ = [
    "FrameRef",
    "InvestigationCreated",
    "InvestigationDetail",
    "InvestigationSummary",
    "VideoDetail",
]
