"""Schemas for bundled sample clips and sample-run requests."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.domain.schemas.base import StrategyName, ThinkingLevel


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


__all__ = ["SampleEntry", "SampleInfo", "SampleRunRequest"]
