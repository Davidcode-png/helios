"""Investigate one question over already-sampled frames and record the evidence trace."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from PIL import Image

from helios import config
from helios.agent import AgentError
from helios.bench import SmokeCase
from helios.cost import (
    GEMINI_COST_ASSUMPTIONS,
    ROBOFLOW_COST_ASSUMPTIONS,
    CostLedger,
    utc_now_iso,
)
from helios.eval_suite import Strategy
from helios.gemini import GeminiError
from helios.roboflow import RoboflowError
from helios.tools import FrameTools

INVESTIGATION_SCHEMA_VERSION = 1
STRATEGY_NAMES = ("agent", "one_shot")


def _controller_cost(trace: dict[str, Any] | None) -> dict[str, Any]:
    if not trace:
        return {
            "controller_calls": 0,
            "controller_prompt_tokens": 0,
            "controller_completion_tokens": 0,
            "controller_thought_tokens": 0,
        }
    return {
        "controller_calls": int(trace["n_calls"]),
        "controller_prompt_tokens": int(trace["prompt_tokens"]),
        "controller_completion_tokens": int(trace["completion_tokens"]),
        "controller_thought_tokens": int(trace["thought_tokens"]),
    }


def _case_for(question: str, n_frames: int, case_id: str) -> SmokeCase:
    """Wrap a free-form video question in the same case shape the strategies already accept."""
    return SmokeCase(
        case_id=case_id,
        description=f"video investigation: {question[:120]}",
        category="multi_image",
        scene=None,
        frame_indices=tuple(range(n_frames)),
        question=question,
        expected="",
        answer_type="freeform",
    )


def run_investigation(
    frames: Sequence[Image.Image],
    *,
    question: str,
    strategy: Strategy,
    client: Any,
    timestamps_s: Sequence[float] | None = None,
    ledger: CostLedger | None = None,
    run_id: str = "",
    model_id: str | None = None,
    max_new_tokens: int = config.VLM_MAX_NEW_TOKENS,
    case_id: str = "video",
) -> dict[str, Any]:
    """Run ``strategy`` on ``frames`` for ``question`` and return a JSON-ready result document.

    Provider failures (Roboflow, Gemini) and an exhausted controller (``AgentError``) are recorded
    in ``error`` while keeping every observation and controller step gathered so far. Failed calls
    are not billed or logged to the ledger.

    Args:
        frames: Sampled video frames in chronological order.
        question: The user's question about the video.
        strategy: ``OneShotBaseline`` or ``AgentController``.
        client: Roboflow client used by the vision tools.
        timestamps_s: Optional real source-video time for each frame, in seconds.
        ledger: Cost ledger receiving one entry per successful paid call.
        run_id: Ledger run id shared with the caller.
        model_id: Optional hosted VLM override.
        max_new_tokens: Output-token cap for hosted VLM calls.
        case_id: Identifier recorded in the result.
    """
    if not question.strip():
        raise ValueError("question must not be empty")
    if not frames:
        raise ValueError("at least one frame is required")
    tools = FrameTools(
        frames,
        client,
        ledger=ledger,
        run_id=run_id,
        model_id=model_id,
        max_new_tokens=max_new_tokens,
        timestamps_s=timestamps_s,
    )
    case = _case_for(question.strip(), len(frames), case_id)
    error: dict[str, Any] | None = None
    raw_answer = ""
    started_utc = utc_now_iso()
    started = time.perf_counter()
    try:
        raw_answer = strategy.answer(case, tools)
    except RoboflowError as exc:
        error = {"type": "RoboflowError", "status_code": exc.status_code, "message": exc.message}
    except GeminiError as exc:
        error = {"type": "GeminiError", "status_code": exc.status_code, "message": exc.message}
    except AgentError as exc:
        error = {"type": "AgentError", "status_code": None, "message": str(exc)[:300]}
    wall_s = time.perf_counter() - started

    get_trace = getattr(strategy, "last_trace", None)
    controller: dict[str, Any] | None = get_trace() if callable(get_trace) else None
    describe = getattr(strategy, "describe", None)
    strategy_config: dict[str, Any] = describe() if callable(describe) else {}
    observations = [observation.to_dict() for observation in tools.observations]
    credits = sum(observation.credits for observation in tools.observations)
    tools_usd = sum(observation.usd for observation in tools.observations)
    controller_usd = float(controller["usd"]) if controller else 0.0
    total_usd = tools_usd + controller_usd
    cost = {
        "basis": "estimate",
        "provider_reported_timing": all(
            observation.cost["provider_reported_timing"] for observation in tools.observations
        ),
        "credits": round(credits, 8),
        "usd": round(total_usd, 6),
        "usd_roboflow": round(tools_usd, 6),
        "usd_controller": round(controller_usd, 6),
        "usd_per_credit": config.ROBOFLOW_CREDIT_USD,
        "free_tier_credits_per_month": config.ROBOFLOW_FREE_CREDITS_PER_MONTH,
        **_controller_cost(controller),
        "assumptions": list(ROBOFLOW_COST_ASSUMPTIONS),
        "controller_assumptions": list(GEMINI_COST_ASSUMPTIONS),
    }
    model_used = observations[0]["model_id"] if observations else (model_id or client.model_id)
    return {
        "schema_version": INVESTIGATION_SCHEMA_VERSION,
        "kind": "video_investigation",
        "run_id": run_id,
        "strategy": strategy.name,
        "model_id": model_used,
        "case_id": case.case_id,
        "question": question.strip(),
        "answer": raw_answer.strip(),
        "raw_answer": raw_answer,
        "error": error,
        "wall_s": round(wall_s, 4),
        "n_calls": len(observations),
        "credits": round(credits, 8),
        "usd": round(total_usd, 6),
        "usd_roboflow": round(tools_usd, 6),
        "usd_controller": round(controller_usd, 6),
        "cost": cost,
        "strategy_config": strategy_config,
        "controller": controller,
        "observations": observations,
        "timestamps_s": (
            None if timestamps_s is None else [round(float(value), 4) for value in timestamps_s]
        ),
        "started_utc": started_utc,
    }
