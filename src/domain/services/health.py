"""Service index, health, ledger budget and limit reporting."""

from __future__ import annotations

import logging

from helios import config
from helios.cost import CostLedger
from src.core.config import API_PREFIX, settings
from src.domain.schemas.health import (
    AuthStatus,
    BudgetStatus,
    HealthResponse,
    KeysStatus,
    LimitsInfo,
    ServiceIndex,
)

logger = logging.getLogger(__name__)


def get_index() -> ServiceIndex:
    """Return service metadata so clients can discover docs and health URLs."""
    return ServiceIndex(version=settings.app_version, health=f"{API_PREFIX}/health")


def _keys_status() -> KeysStatus:
    """Report only whether each provider key is configured, never the key itself."""
    return KeysStatus(
        roboflow=bool(settings.ROBOFLOW_API_KEY.strip()),
        gemini=bool(settings.GEMINI_API_KEY.strip()),
    )


def _budget_status() -> BudgetStatus:
    """Summarise imputed ledger spend, reporting zeros when the ledger is unreadable."""
    ledger = CostLedger(settings.ledger_path)
    try:
        spent = ledger.total_usd()
        credits = ledger.roboflow_credits()
        ledger_ok = True
    except ValueError:
        logger.warning("cost ledger %s is unreadable; reporting zero spend", ledger.path)
        spent, credits, ledger_ok = 0.0, 0.0, False
    return BudgetStatus(
        spent_usd=round(spent, 6),
        budget_usd=ledger.budget_usd,
        remaining_usd=round(ledger.budget_usd - spent, 6),
        roboflow_credits_used=round(credits, 8),
        roboflow_free_credits_per_month=config.ROBOFLOW_FREE_CREDITS_PER_MONTH,
        ledger_ok=ledger_ok,
    )


def _limits_info() -> LimitsInfo:
    return LimitsInfo(
        max_upload_mb=settings.max_upload_mb,
        max_video_seconds=settings.max_video_seconds,
        max_frames=settings.max_frames,
        max_question_chars=settings.max_question_chars,
        max_steps=settings.max_steps,
        runs_per_hour=settings.runs_per_hour,
        max_concurrent=settings.max_concurrent,
        trial_runs=settings.trial_runs,
    )


def get_health() -> HealthResponse:
    """Build the readiness payload from current keys, ledger and limits."""
    keys = _keys_status()
    return HealthResponse(
        live_ready=keys.roboflow and keys.gemini,
        keys=keys,
        budget=_budget_status(),
        limits=_limits_info(),
        auth=AuthStatus(
            magic_link_ready=settings.magic_link_ready,
            trial_runs=settings.trial_runs,
        ),
    )
