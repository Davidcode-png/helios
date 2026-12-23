"""Helios web API: Pydantic request/response models shared by the FastAPI app."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

StrategyName = Literal["agent", "one_shot"]
ThinkingLevel = Literal["minimal", "low", "medium", "high"]
RunStatus = Literal["queued", "running", "done", "failed"]


class SampleEntry(BaseModel):
    """One bundled demo clip from ``assets/samples/index.json``."""

    model_config = ConfigDict(extra="ignore")

    id: str
    title: str
    description: str
    filename: str
    poster: str
    duration_s: float
    width: int
    height: int
    suggested_question: str
    suggested_frames: int
    source: str


class SampleInfo(SampleEntry):
    """Sample clip plus the API URLs that serve it."""

    poster_url: str
    video_url: str


class SampleRunRequest(BaseModel):
    """JSON body for running a bundled sample clip."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1, max_length=64)
    question: str | None = Field(default=None, max_length=2000)
    strategy: StrategyName = "agent"
    frames: int | None = Field(default=None, ge=1, le=32)
    start_s: float | None = Field(default=None, ge=0)
    end_s: float | None = Field(default=None, gt=0)
    max_steps: int = Field(default=6, ge=1, le=16)
    thinking_level: ThinkingLevel | None = None

    @model_validator(mode="after")
    def _check_window(self) -> SampleRunRequest:
        if self.start_s is not None and self.end_s is not None and self.end_s <= self.start_s:
            raise ValueError("end_s must be greater than start_s")
        return self


class KeysStatus(BaseModel):
    """Which provider keys are visible to the server (never the key values)."""

    roboflow: bool
    gemini: bool


class BudgetStatus(BaseModel):
    """Imputed spend from the shared cost ledger, valued at list prices."""

    spent_usd: float
    budget_usd: float
    remaining_usd: float
    roboflow_credits_used: float
    roboflow_free_credits_per_month: float
    ledger_ok: bool


class LimitsInfo(BaseModel):
    """Server-side request limits enforced by the API."""

    max_upload_mb: float
    max_video_seconds: float
    max_frames: int
    max_question_chars: int
    max_steps: int
    runs_per_hour: int
    max_concurrent: int


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "helios"
    live_ready: bool
    keys: KeysStatus
    budget: BudgetStatus
    limits: LimitsInfo


class InvestigationCreated(BaseModel):
    """Returned with HTTP 202 as soon as a run is queued."""

    id: str
    run_id: str
    status: RunStatus
    status_url: str


class FrameRef(BaseModel):
    index: int
    timestamp_s: float
    label: str
    image_url: str


class VideoDetail(BaseModel):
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
