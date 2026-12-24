"""Schemas for the service index, health, budget and server limits."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ServiceIndex(BaseModel):
    """Service metadata returned at the API root."""

    service: str = "helios"
    version: str
    docs: str = "/docs"
    health: str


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
    trial_runs: int


class AuthStatus(BaseModel):
    """Auth readiness exposed without secrets: Brevo configured and free-prompt allowance."""

    magic_link_ready: bool
    trial_runs: int


class HealthResponse(BaseModel):
    """Readiness summary: key availability, ledger budget, limits and auth readiness."""

    status: Literal["ok"] = "ok"
    service: str = "helios"
    live_ready: bool
    keys: KeysStatus
    budget: BudgetStatus
    limits: LimitsInfo
    auth: AuthStatus


__all__ = [
    "AuthStatus",
    "BudgetStatus",
    "HealthResponse",
    "KeysStatus",
    "LimitsInfo",
    "ServiceIndex",
]
