"""Evaluate an answering strategy on the synthetic smoke cases with Roboflow hosted inference.

CLI: ``uv run helios-bench`` (``--strategy one_shot|agent``, ``--case ID``, ``--out PATH``).
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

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
from helios.video import VideoError, extract_frames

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
        count = len(tools.frames)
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
    frames: Sequence[Image.Image] | None = None,
    source: dict[str, Any] | None = None,
    ledger: CostLedger | None,
    run_id: str,
    model_id: str | None,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Run one case; failures are recorded in the result instead of aborting the suite.

    ``frames`` overrides the synthetic frame source (used for ``--video`` cases) and ``source``
    records where the frames came from in the result JSON. Ungraded (``freeform``) cases report
    ``passed: null`` and are excluded from the accuracy summary.
    """
    if frames is None:
        frames = frames_for(case)
    tools = FrameTools(
        frames,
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
    if error is not None:
        passed = False
    elif case.answer_type == "freeform":
        passed = None
    else:
        passed = case.validate(raw_answer)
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
        "source": source,
    }


def _summarize(doc_cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    observations = [o for case in doc_cases for o in case["observations"]]
    controllers = [case["controller"] for case in doc_cases if case.get("controller")]
    graded = [case for case in doc_cases if case["passed"] is not None]
    by_category: dict[str, dict[str, Any]] = {}
    for category in CATEGORIES:
        group = [case for case in graded if case["category"] == category]
        if group:
            passed = sum(1 for case in group if case["passed"])
            by_category[category] = {
                "n_cases": len(group),
                "n_passed": passed,
                "accuracy": round(passed / len(group), 4),
            }
    n_cases = len(doc_cases)
    n_passed = sum(1 for case in graded if case["passed"])
    credits = sum(o["credits"] for o in observations)
    roboflow_usd = sum(o["usd"] for o in observations)
    controller_usd = sum(float(c["usd"]) for c in controllers)
    return {
        "n_cases": n_cases,
        "n_passed": n_passed,
        "accuracy": round(n_passed / len(graded), 4) if graded else None,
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
    max_new_tokens: int = config.VLM_MAX_NEW_TOKENS,
    stamp: str | None = None,
    case_frames: Mapping[str, Sequence[Image.Image]] | None = None,
    case_sources: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run ``strategy`` over ``cases``; stops early on an authentication error.

    ``case_frames``/``case_sources`` let the caller inject frames for a case (``--video`` mode)
    and record where they came from, bypassing the synthetic frame source.
    """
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
            frames=(case_frames or {}).get(case.case_id),
            source=(case_sources or {}).get(case.case_id),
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


def _final_step_truncated(controller: dict[str, Any] | None) -> bool:
    """True when the agent controller's final reply was cut off by the output-token budget."""
    if not controller:
        return False
    return any(
        step.get("truncated") and step.get("action") == "final"
        for step in controller.get("steps") or []
    )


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
        outcome = (
            "n/a"
            if case["passed"] is None
            else "yes"
            if case["passed"]
            else ("err" if case["error"] else "no")
        )
        steps_col = ""
        if has_controller:
            steps = case["controller"]["n_calls"] if case.get("controller") else 0
            steps_col = f" {steps:>5}"
        truncated = _final_step_truncated(case.get("controller"))
        lines.append(
            f"{case['case_id']:<24} {case['category']:<13} {outcome:<4} {answer:<28} "
            f"{case['n_calls']:>5}{steps_col} {case['credits']:>9.4f} {case['usd']:>9.4f} "
            f"{case['wall_s']:>7.2f}{'  [final answer truncated by MAX_TOKENS]' if truncated else ''}"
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
    long_answers = [
        (case["case_id"], case["raw_answer"])
        for case in doc["cases"]
        if len(case["raw_answer"].replace("\n", " ")) > 26
    ]
    if long_answers:
        lines.append("")
        lines.append(
            "Full answers (table rows are compacted; the result JSON always has the whole reply):"
        )
        for case_id, raw in long_answers:
            lines.append(f"  {case_id}: {raw.replace(chr(10), chr(10) + '  ')}")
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
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=config.VLM_MAX_NEW_TOKENS,
    )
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
        "--video",
        default=None,
        help=(
            "run a question against your own video file (mp4/mov/...): frames are sampled with "
            "PyAV (bundled FFmpeg libraries) and fed to the strategy. Mutually exclusive with --case."
        ),
    )
    parser.add_argument(
        "--question", default=None, help="question to ask about --video (required with --video)"
    )
    parser.add_argument(
        "--expected", default="", help="optional expected answer; grades the run when given"
    )
    parser.add_argument(
        "--answer-type",
        choices=["integer", "yes_no", "choice"],
        default=None,
        help="how to grade --expected (required when --expected is given)",
    )
    parser.add_argument(
        "--options",
        default=None,
        help="comma-separated option list, required for --answer-type choice (e.g. before,after)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="sample this many frames evenly across the whole video (default: 12 when --fps "
        "not given)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help=(
            "per-second sampling rate instead of --frames (e.g. 2 = 2 frames per second of video; "
            "mutually exclusive with --frames)"
        ),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="hard cap on the number of sampled video frames (default: no cap)",
    )
    parser.add_argument(
        "--out", default=None, help="result JSON path (default: results/<run_id>.json)"
    )
    parser.add_argument("--ledger", default=None, help="ledger path (default: config)")
    parser.add_argument("--no-ledger", action="store_true", help="do not append to the cost ledger")
    args = parser.parse_args(argv)

    cases: Sequence[SmokeCase] = CASES
    case_frames: dict[str, Sequence[Image.Image]] | None = None
    case_sources: dict[str, dict[str, Any]] | None = None
    if args.question and not args.video:
        parser.error("--question requires --video")
    if args.video:
        if args.case:
            parser.error("--video and --case are mutually exclusive")
        if not args.question:
            parser.error("--video requires --question")
        if args.expected and not args.answer_type:
            parser.error("--expected requires --answer-type (integer, yes_no or choice)")
        if args.answer_type and not args.expected:
            parser.error("--answer-type requires --expected")
        if args.answer_type == "choice" and not args.options:
            parser.error(
                '--answer-type choice requires --options (comma-separated, e.g. "before,after")'
            )
        if args.answer_type != "choice" and args.options:
            parser.error("--options only applies to --answer-type choice")
        if args.fps is not None and args.frames is not None:
            parser.error("--fps and --frames are mutually exclusive")
        if args.fps is not None and args.fps <= 0:
            parser.error("--fps must be > 0")
        if args.frames is not None and args.frames < 1:
            parser.error("--frames must be >= 1")
        if args.max_frames is not None and args.max_frames < 1:
            parser.error("--max-frames must be >= 1")
        video_path = Path(args.video)
        try:
            frames, video_meta = extract_frames(
                video_path, fps=args.fps, n_frames=args.frames, max_frames=args.max_frames
            )
        except VideoError as exc:
            raise SystemExit(f"error: {exc}") from None
        options = (
            tuple(option.strip() for option in args.options.split(",")) if args.options else ()
        )
        if not frames:
            raise SystemExit(f"error: no frames extracted from {video_path}")
        sample_desc = (
            f"{args.fps:g} fps"
            if args.fps is not None
            else f"{args.frames if args.frames is not None else 12} frames across"
        )
        case = SmokeCase(
            case_id=f"video_{video_path.stem}",
            description=f"user video: {video_path.name} ({len(frames)} frames, {sample_desc})",
            category="multi_image",
            scene=None,
            frame_indices=tuple(range(len(frames))),
            question=args.question,
            expected=args.expected,
            answer_type=args.answer_type or "freeform",
            options=options,
        )
        cases = (case,)
        case_frames = {case.case_id: frames}
        case_sources = {case.case_id: video_meta}
    elif args.case:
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
                        case_frames=case_frames,
                        case_sources=case_sources,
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
                    case_frames=case_frames,
                    case_sources=case_sources,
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
