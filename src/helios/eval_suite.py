"""Evaluate an answering strategy on the synthetic smoke cases with Roboflow hosted inference.

CLI: ``uv run helios-bench`` (``--strategy one_shot|agent``, ``--case ID``, ``--out PATH``).
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from helios import config
from helios.agent import AgentController
from helios.answers import normalise_answer
from helios.bench import SmokeCase, summarize, write_json_atomic
from helios.cost import (
    GEMINI_COST_ASSUMPTIONS,
    ROBOFLOW_COST_ASSUMPTIONS,
    CostLedger,
    utc_now_iso,
)
from helios.gemini import GeminiClient, GeminiError
from helios.roboflow import RoboflowClient, RoboflowError
from helios.synthetic import CASES, frames_for
from helios.tools import FrameTools

SCHEMA_VERSION = 1
CATEGORIES = ("text", "single_image", "multi_image")
AUTH_STATUS = frozenset({401, 403})


class Strategy(Protocol):
    """Maps a question about ``tools.frames`` to a raw answer string using the tools."""

    name: str

    def answer(self, case: SmokeCase, tools: FrameTools) -> str: ...


class OneShotBaseline:
    """Baseline A: one VLM call per question.

    Text questions go as text-only; a single frame is sent as-is; several frames are tiled into one
    labelled contact sheet because the hosted endpoint accepts only one image per request.
    """

    name = "one_shot"

    def answer(self, case: SmokeCase, tools: FrameTools) -> str:
        count = len(case.frame_indices)
        if count == 0:
            return tools.ask_text(case.question).answer
        if count == 1:
            return tools.look(0, case.question).answer
        return tools.storyboard(list(range(count)), case.question).answer


def run_case(
    strategy: Strategy,
    case: SmokeCase,
    client: RoboflowClient,
    *,
    ledger: CostLedger | None,
    run_id: str,
    model_id: str | None,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Run one case; failures are recorded in the result instead of aborting the suite."""
    tools = FrameTools(
        frames_for(case),
        client,
        ledger=ledger,
        run_id=run_id,
        model_id=model_id,
        max_new_tokens=max_new_tokens,
    )
    error: dict[str, Any] | None = None
    raw_answer = ""
    started = time.perf_counter()
    try:
        raw_answer = strategy.answer(case, tools)
    except RoboflowError as exc:
        error = {"type": "RoboflowError", "status_code": exc.status_code, "message": exc.message}
    except GeminiError as exc:
        error = {"type": "GeminiError", "status_code": exc.status_code, "message": exc.message}
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:300]}
    wall_s = time.perf_counter() - started
    passed = error is None and case.validate(raw_answer)
    credits = sum(o.credits for o in tools.observations)
    tools_usd = sum(o.usd for o in tools.observations)
    get_trace = getattr(strategy, "last_trace", None)
    controller = get_trace() if callable(get_trace) else None
    controller_usd = float(controller["usd"]) if controller else 0.0
    return {
        "case_id": case.case_id,
        "category": case.category,
        "description": case.description,
        "scene": case.scene,
        "frame_indices": list(case.frame_indices),
        "question": case.question,
        "expected": case.expected,
        "answer_type": case.answer_type,
        "raw_answer": raw_answer,
        "answer": normalise_answer(raw_answer) if raw_answer else "",
        "passed": passed,
        "error": error,
        "wall_s": round(wall_s, 4),
        "n_calls": len(tools.observations),
        "credits": round(credits, 8),
        "usd": round(tools_usd + controller_usd, 6),
        "controller_usd": round(controller_usd, 6),
        "controller": controller,
        "observations": [o.to_dict() for o in tools.observations],
    }


def _summarize(doc_cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    observations = [o for case in doc_cases for o in case["observations"]]
    controllers = [case["controller"] for case in doc_cases if case.get("controller")]
    by_category: dict[str, dict[str, Any]] = {}
    for category in CATEGORIES:
        group = [case for case in doc_cases if case["category"] == category]
        if group:
            passed = sum(1 for case in group if case["passed"])
            by_category[category] = {
                "n_cases": len(group),
                "n_passed": passed,
                "accuracy": round(passed / len(group), 4),
            }
    n_cases = len(doc_cases)
    n_passed = sum(1 for case in doc_cases if case["passed"])
    credits = sum(o["credits"] for o in observations)
    roboflow_usd = sum(o["usd"] for o in observations)
    controller_usd = sum(float(c["usd"]) for c in controllers)
    return {
        "n_cases": n_cases,
        "n_passed": n_passed,
        "accuracy": round(n_passed / n_cases, 4) if n_cases else None,
        "n_errors": sum(1 for case in doc_cases if case["error"] is not None),
        "by_category": by_category,
        "n_calls": len(observations),
        "provider_execution_seconds": round(sum(o["execution_seconds"] for o in observations), 4),
        "call_wall_s": summarize(o["wall_s"] for o in observations),
        "cost": {
            "basis": "estimate",
            "provider_reported_timing": all(o["provider_reported_timing"] for o in observations),
            "credits": round(credits, 8),
            "usd": round(roboflow_usd + controller_usd, 6),
            "usd_roboflow": round(roboflow_usd, 6),
            "usd_controller": round(controller_usd, 6),
            "usd_per_credit": config.ROBOFLOW_CREDIT_USD,
            "free_tier_credits_per_month": config.ROBOFLOW_FREE_CREDITS_PER_MONTH,
            "controller_calls": sum(int(c["n_calls"]) for c in controllers),
            "controller_prompt_tokens": sum(int(c["prompt_tokens"]) for c in controllers),
            "controller_completion_tokens": sum(int(c["completion_tokens"]) for c in controllers),
            "controller_thought_tokens": sum(int(c["thought_tokens"]) for c in controllers),
            "assumptions": list(ROBOFLOW_COST_ASSUMPTIONS),
            "controller_assumptions": list(GEMINI_COST_ASSUMPTIONS),
        },
    }


def run_suite(
    strategy: Strategy,
    client: RoboflowClient,
    *,
    cases: Sequence[SmokeCase] = CASES,
    ledger: CostLedger | None = None,
    model_id: str | None = None,
    max_new_tokens: int = 128,
    stamp: str | None = None,
) -> dict[str, Any]:
    """Run ``strategy`` over ``cases``; stops early on an authentication error."""
    stamp = stamp or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"roboflow-{strategy.name}-{stamp}"
    started_utc = utc_now_iso()
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    aborted: dict[str, Any] | None = None
    for case in cases:
        result = run_case(
            strategy,
            case,
            client,
            ledger=ledger,
            run_id=run_id,
            model_id=model_id,
            max_new_tokens=max_new_tokens,
        )
        results.append(result)
        status = (result["error"] or {}).get("status_code")
        if status in AUTH_STATUS:
            aborted = {
                "case_id": case.case_id,
                "status_code": status,
                "message": result["error"]["message"],
            }
            break
    describe = getattr(strategy, "describe", None)
    strategy_config = describe() if callable(describe) else {}
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "strategy": strategy.name,
        "provider": "roboflow_serverless",
        "base_url": client.base_url,
        "config": {
            "model_id": model_id or client.model_id,
            "max_new_tokens": max_new_tokens,
            "n_cases_requested": len(cases),
            **strategy_config,
        },
        "started_utc": started_utc,
        "finished_utc": utc_now_iso(),
        "wall_s": round(time.perf_counter() - started, 4),
        "aborted": aborted,
        "summary": _summarize(results),
        "cases": results,
    }


def format_report(doc: dict[str, Any]) -> str:
    summary = doc["summary"]
    has_controller = any(case.get("controller") for case in doc["cases"])
    steps_header = f" {'steps':>5}" if has_controller else ""
    lines = [
        f"Strategy: {doc['strategy']}   Model: {doc['config']['model_id']}   Run: {doc['run_id']}",
        "",
        f"{'case':<24} {'category':<13} {'ok':<4} {'answer':<28} {'calls':>5}{steps_header} "
        f"{'credits':>9} {'usd':>9} {'wall_s':>7}",
    ]
    for case in doc["cases"]:
        answer = case["raw_answer"].replace("\n", " ")
        if len(answer) > 26:
            answer = answer[:23] + "..."
        outcome = "yes" if case["passed"] else ("err" if case["error"] else "no")
        steps_col = ""
        if has_controller:
            steps = case["controller"]["n_calls"] if case.get("controller") else 0
            steps_col = f" {steps:>5}"
        lines.append(
            f"{case['case_id']:<24} {case['category']:<13} {outcome:<4} {answer:<28} "
            f"{case['n_calls']:>5}{steps_col} {case['credits']:>9.4f} {case['usd']:>9.4f} "
            f"{case['wall_s']:>7.2f}"
        )
    accuracy = summary["accuracy"]
    lines.append("")
    parts = [
        f"{name} {group['n_passed']}/{group['n_cases']}"
        for name, group in summary["by_category"].items()
    ]
    lines.append(
        f"Accuracy: {summary['n_passed']}/{summary['n_cases']} ({accuracy * 100:.1f}%)"
        if accuracy is not None
        else "Accuracy: n/a"
    )
    if parts:
        lines.append("  " + "   ".join(parts))
    wall = summary["call_wall_s"]
    lines.append(
        f"Calls: {summary['n_calls']}   provider execution: {summary['provider_execution_seconds']:.3f} s   "
        f"call wall mean: {wall['mean']} s   errors: {summary['n_errors']}"
    )
    cost = summary["cost"]
    lines.append(
        f"Estimated cost: ${cost['usd']:.4f} ({cost['credits']:.4f} credits at ${cost['usd_per_credit']:.2f}/credit; "
        f"free tier includes {cost['free_tier_credits_per_month']:g} credits/month)"
    )
    if has_controller:
        controller_model = doc["config"].get("controller_model") or next(
            (case["controller"]["model"] for case in doc["cases"] if case.get("controller")), "?"
        )
        lines.append(
            f"Controller: {cost['controller_calls']} calls, {cost['controller_prompt_tokens']} in / "
            f"{cost['controller_completion_tokens']} out tokens "
            f"(incl. {cost['controller_thought_tokens']} thinking), "
            f"est ${cost['usd_controller']:.4f} at paid-tier list ({controller_model}; free tier $0)"
        )
    if doc["aborted"]:
        lines.append(f"ABORTED after {doc['aborted']['case_id']}: {doc['aborted']['message']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="helios-bench",
        description="Run a Helios answering strategy over the synthetic cases with Roboflow inference.",
    )
    parser.add_argument("--strategy", choices=["one_shot", "agent"], default="one_shot")
    parser.add_argument("--model", default=None, help="hosted Roboflow model id (default: config)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--controller-model",
        default=None,
        help=f"Gemini controller model for --strategy agent (default: {config.GEMINI_MODEL})",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=6,
        help="agent controller replies per case, including the final answer (default: 6)",
    )
    parser.add_argument(
        "--thinking-level",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help=f"Gemini thinking level for --strategy agent (default: {config.GEMINI_THINKING_LEVEL})",
    )
    parser.add_argument("--case", action="append", default=None, help="case id to run (repeatable)")
    parser.add_argument(
        "--out", default=None, help="result JSON path (default: results/<run_id>.json)"
    )
    parser.add_argument("--ledger", default=None, help="ledger path (default: config)")
    parser.add_argument("--no-ledger", action="store_true", help="do not append to the cost ledger")
    args = parser.parse_args(argv)

    cases: Sequence[SmokeCase] = CASES
    if args.case:
        known = {case.case_id: case for case in CASES}
        unknown = [case_id for case_id in args.case if case_id not in known]
        if unknown:
            parser.error(f"unknown case id(s): {', '.join(unknown)}; known: {', '.join(known)}")
        cases = tuple(known[case_id] for case_id in args.case)
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    ledger = None if args.no_ledger else CostLedger(args.ledger)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    try:
        with RoboflowClient(model_id=args.model) as client:
            if args.strategy == "agent":
                with GeminiClient(model=args.controller_model) as gemini:
                    strategy: Strategy = AgentController(
                        gemini,
                        model=args.controller_model,
                        max_steps=args.max_steps,
                        thinking_level=args.thinking_level,
                    )
                    doc = run_suite(
                        strategy,
                        client,
                        cases=cases,
                        ledger=ledger,
                        model_id=args.model,
                        max_new_tokens=args.max_new_tokens,
                        stamp=stamp,
                    )
            else:
                doc = run_suite(
                    OneShotBaseline(),
                    client,
                    cases=cases,
                    ledger=ledger,
                    model_id=args.model,
                    max_new_tokens=args.max_new_tokens,
                    stamp=stamp,
                )
    except (RoboflowError, GeminiError) as exc:
        raise SystemExit(f"error: {exc}") from None
    out = write_json_atomic(
        Path(args.out) if args.out else config.RESULTS_DIR / f"{doc['run_id']}.json", doc
    )
    print(format_report(doc))
    print(f"Result: {out}")


if __name__ == "__main__":
    main()
