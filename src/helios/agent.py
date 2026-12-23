"""Evidence-grounded agent loop: a controller LLM picks FrameTools actions until it answers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from helios import config
from helios.answers import parse_yes_no
from helios.bench import SmokeCase
from helios.cost import CostEntry, CostLedger, gemini_call_cost, utc_now_iso
from helios.gemini import THINKING_LEVELS, GeminiClient, GeminiResponse
from helios.tools import FrameTools

ACTIONS = ("ask_text", "look", "storyboard", "scan", "final")


class ActionError(ValueError):
    """Controller reply that does not match the action contract."""


class AgentError(RuntimeError):
    """The controller failed to produce a final answer."""


@dataclass(frozen=True)
class ControllerAction:
    action: str
    prompt: str = ""
    frame_indices: tuple[int, ...] = ()
    answer: str = ""


def action_schema(*, final_only: bool = False) -> dict[str, Any]:
    """Gemini ``responseSchema`` for one controller reply."""
    if final_only:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["final"]},
                "answer": {"type": "string"},
            },
            "required": ["action", "answer"],
            "propertyOrdering": ["action", "answer"],
        }
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(ACTIONS)},
            "frame_indices": {"type": "array", "items": {"type": "integer"}},
            "prompt": {"type": "string"},
            "answer": {"type": "string"},
        },
        "required": ["action"],
        "propertyOrdering": ["action", "frame_indices", "prompt", "answer"],
    }


def _parse_frame_indices(
    data: Mapping[str, Any], n_frames: int, action: str, *, exactly_one: bool
) -> tuple[int, ...]:
    raw = data.get("frame_indices")
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise ActionError(f"{action} requires frame_indices as a list of frame numbers")
    if exactly_one and len(raw) != 1:
        raise ActionError(f"{action} requires exactly one index in frame_indices")
    if not exactly_one and not raw:
        raise ActionError(f"{action} requires at least one index in frame_indices")
    indices: list[int] = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ActionError(f"{action} frame_indices must be whole numbers")
        if not 0 <= value < n_frames:
            if not n_frames:
                raise ActionError(f"{action} needs video frames, but this question has none")
            raise ActionError(
                f"{action} frame index {value} is out of range (valid: 0..{n_frames - 1})"
            )
        indices.append(value)
    return tuple(indices)


def parse_action(text: str, *, n_frames: int, final_only: bool = False) -> ControllerAction:
    """Validate one controller reply (a JSON object) against the tool contract."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ActionError(f"reply is not valid JSON ({exc.msg})") from None
    if not isinstance(data, dict):
        raise ActionError("reply must be a JSON object")
    action = data.get("action")
    if final_only:
        if action != "final":
            raise ActionError("no tool calls remain; reply with action 'final'")
        answer = data.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ActionError("final requires a non-empty string 'answer'")
        return ControllerAction(action="final", answer=answer.strip())
    if not isinstance(action, str) or action not in ACTIONS:
        raise ActionError(f"action must be one of {list(ACTIONS)}")
    if action == "final":
        answer = data.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ActionError("final requires a non-empty string 'answer'")
        return ControllerAction(action="final", answer=answer.strip())
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ActionError(f"{action} requires a non-empty string 'prompt'")
    prompt = prompt.strip()
    if action == "ask_text":
        return ControllerAction(action="ask_text", prompt=prompt)
    indices = _parse_frame_indices(data, n_frames, action, exactly_one=action == "look")
    return ControllerAction(action=action, prompt=prompt, frame_indices=indices)


def _format_timestamps(timestamps: Sequence[float]) -> str:
    return ", ".join(f"{index}={value:.2f}s" for index, value in enumerate(timestamps))


def _frame_list(indices: Sequence[int], timestamps: Sequence[float] | None) -> str:
    if timestamps is None:
        return ", ".join(str(index) for index in indices)
    return ", ".join(f"{index} (t={timestamps[index]:.2f}s)" for index in indices)


def _system_prompt(
    *, final_only: bool, n_frames: int, timestamps: Sequence[float] | None = None
) -> str:
    lines = [
        "You are Helios, controller of a video investigation agent. You answer a question by "
        "directing a vision-model tool one call at a time, reading each observation, then "
        "stopping with a final answer.",
        "",
        "Reply with exactly one JSON object using one action:",
        '- "look": inspect ONE frame; "frame_indices": [i], "prompt": a focused question about it.',
        '- "storyboard": show SEVERAL frames at once as one labelled contact sheet; '
        '"frame_indices": [i, j, ...], "prompt": a question about them.',
        '- "scan": ask the same yes/no predicate about EACH listed frame separately; '
        '"frame_indices": [i, ...], "prompt": a predicate answerable with yes or no.',
        '- "ask_text": ask a text-only question; "prompt": the question.',
        '- "final": stop and answer; "answer": the final answer. Use only when the observations '
        "support it.",
        "",
        "Rules:",
    ]
    if n_frames:
        lines.append(f"- Frames are numbered 0 to {n_frames - 1}.")
        if timestamps is not None:
            lines.append(
                "- The frames are sampled from a real video. Timestamps in seconds: "
                f"{_format_timestamps(timestamps)}. Use them when the question asks about time."
            )
    else:
        lines.append(
            "- There are no frames (text-only question): only ask_text or final are valid."
        )
    lines += [
        "- Observations come from a small vision model and can be wrong on details. When a detail "
        "matters, check it with a focused look or a per-frame scan instead of trusting a "
        "storyboard overview.",
        "- Do not repeat a tool call whose result did not settle the point.",
        '- "answer" is read verbatim by a strict checker: follow the answer-format instruction in '
        'the question exactly and put only the requested answer (for example "4", "yes", or '
        '"before") in it.',
    ]
    if final_only:
        lines += [
            "",
            'No tool calls remain. Reply with action "final" and your best-supported "answer" now.',
        ]
    return "\n".join(lines)


def _initial_prompt(
    question: str,
    n_frames: int,
    max_steps: int,
    timestamps: Sequence[float] | None = None,
) -> str:
    if n_frames:
        context = f"The video is available as {n_frames} frames numbered 0 to {n_frames - 1}."
        if timestamps is not None:
            context += f" Timestamps in seconds: {_format_timestamps(timestamps)}."
    else:
        context = "This is a text-only question; no video frames are available."
    return (
        f"{context} You may make at most {max_steps - 1} tool call(s) before your final reply.\n\n"
        f"Question: {question}"
    )


def _run_tool(action: ControllerAction, tools: FrameTools) -> str:
    if action.action == "ask_text":
        obs = tools.ask_text(action.prompt)
        return f"Observation from ask_text:\n{obs.answer}"
    if action.action == "look":
        index = action.frame_indices[0]
        obs = tools.look(index, action.prompt)
        at = f"frame {index}"
        if tools.timestamps_s is not None:
            at += f" (t={tools.timestamps_s[index]:.2f}s)"
        return f"Observation from look at {at}:\n{obs.answer}"
    if action.action == "storyboard":
        frames = _frame_list(action.frame_indices, tools.timestamps_s)
        obs = tools.storyboard(list(action.frame_indices), action.prompt)
        return f"Observation from storyboard of frames {frames}:\n{obs.answer}"
    frames = _frame_list(action.frame_indices, tools.timestamps_s)
    observations = tools.scan(list(action.frame_indices), action.prompt)
    lines = [f"Observation from scan of frames {frames} for predicate {action.prompt!r}:"]
    yes: list[int] = []
    no: list[int] = []
    unclear: list[int] = []
    for obs in observations:
        index = obs.frame_indices[0]
        lines.append(f"  frame {index}: {obs.answer}")
        parsed = parse_yes_no(obs.answer)
        (yes if parsed is True else no if parsed is False else unclear).append(index)
    lines.append(
        f"Deterministic yes/no read: yes={yes or 'none'}, no={no or 'none'}, "
        f"unclear={unclear or 'none'}."
    )
    return "\n".join(lines)


class AgentController:
    """Strategy: a Gemini controller chooses FrameTools actions, observes, and stops with an answer.

    ``max_steps`` bounds the controller replies per case, including the final answer; the last
    reply is constrained to the ``final`` action so the loop always terminates with an answer.
    Every successful controller call is logged to ``tools.ledger`` as a ``controller_call``.
    """

    name = "agent"

    def __init__(
        self,
        client: GeminiClient,
        *,
        model: str | None = None,
        max_steps: int = 6,
        max_output_tokens: int = config.CONTROLLER_MAX_OUTPUT_TOKENS,
        thinking_level: str | None = None,
    ):
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be >= 1")
        level = config.GEMINI_THINKING_LEVEL if thinking_level is None else (thinking_level or None)
        if level is not None and level not in THINKING_LEVELS:
            raise ValueError(f"thinking_level must be one of {sorted(THINKING_LEVELS)}")
        self.client = client
        self.model = model or client.model
        self.max_steps = max_steps
        self.max_output_tokens = max_output_tokens
        self.thinking_level = level
        self._last_trace: dict[str, Any] | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "controller_model": self.model,
            "max_steps": self.max_steps,
            "thinking_level": self.thinking_level,
            "max_controller_output_tokens": self.max_output_tokens,
        }

    def last_trace(self) -> dict[str, Any] | None:
        return self._last_trace

    def answer(self, case: SmokeCase, tools: FrameTools) -> str:
        self._last_trace = None
        n_frames = len(tools.frames)
        max_tool_calls = self.max_steps - 1
        contents: list[dict[str, Any]] = [
            {
                "role": "user",
                "parts": [
                    {
                        "text": _initial_prompt(
                            case.question, n_frames, self.max_steps, tools.timestamps_s
                        )
                    }
                ],
            }
        ]
        steps: list[dict[str, Any]] = []
        n_calls = 0
        tool_calls = 0
        prompt_tokens = candidate_tokens = thought_tokens = 0
        usd = 0.0
        try:
            for step in range(1, self.max_steps + 1):
                final_only = step == self.max_steps
                response = self.client.generate(
                    contents,
                    system_instruction=_system_prompt(
                        final_only=final_only, n_frames=n_frames, timestamps=tools.timestamps_s
                    ),
                    model=self.model,
                    temperature=0.0,
                    max_output_tokens=self.max_output_tokens,
                    response_schema=action_schema(final_only=final_only),
                    thinking_level=self.thinking_level,
                )
                cost = gemini_call_cost(
                    model=self.model,
                    prompt_tokens=response.prompt_tokens,
                    candidate_tokens=response.candidate_tokens,
                    thought_tokens=response.thought_tokens,
                )
                n_calls += 1
                prompt_tokens += response.prompt_tokens
                candidate_tokens += response.candidate_tokens
                thought_tokens += response.thought_tokens
                usd += cost["estimated_usd"]
                self._log_call(tools.ledger, tools.run_id, step, response, cost)
                record: dict[str, Any] = {
                    "step": step,
                    "forced_final": final_only,
                    "controller_reply": response.text,
                    "wall_s": round(response.wall_s, 4),
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.output_tokens,
                    "candidate_tokens": response.candidate_tokens,
                    "thought_tokens": response.thought_tokens,
                    "finish_reason": response.finish_reason,
                    "truncated": response.finish_reason == "MAX_TOKENS",
                    "usd": cost["estimated_usd"],
                }
                steps.append(record)

                try:
                    action = parse_action(response.text, n_frames=n_frames, final_only=final_only)
                except ActionError as exc:
                    record["error"] = str(exc)
                    if final_only:
                        raise AgentError(f"controller gave no valid final answer: {exc}") from None
                    contents.append({"role": "model", "parts": [{"text": response.text}]})
                    contents.append(
                        {
                            "role": "user",
                            "parts": [
                                {
                                    "text": (
                                        f"Your reply was not a valid action: {exc}. "
                                        "Reply with one valid JSON action."
                                    )
                                }
                            ],
                        }
                    )
                    continue

                record["action"] = action.action
                if action.action == "final":
                    record["answer"] = action.answer
                    return action.answer

                record["prompt"] = action.prompt
                if action.frame_indices:
                    record["frame_indices"] = list(action.frame_indices)
                tool_calls += 1
                observation = _run_tool(action, tools)
                record["observation"] = observation
                remaining = max_tool_calls - tool_calls
                footer = (
                    "Tool-call budget exhausted: your next reply must be action 'final'."
                    if remaining <= 0
                    else f"Tool calls used: {tool_calls} of {max_tool_calls}."
                )
                contents.append({"role": "model", "parts": [{"text": response.text}]})
                contents.append({"role": "user", "parts": [{"text": f"{observation}\n\n{footer}"}]})
            raise AssertionError("unreachable: the last step is forced to final")
        finally:
            self._last_trace = {
                "model": self.model,
                "thinking_level": self.thinking_level,
                "max_steps": self.max_steps,
                "n_steps": len(steps),
                "n_calls": n_calls,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": candidate_tokens + thought_tokens,
                "candidate_tokens": candidate_tokens,
                "thought_tokens": thought_tokens,
                "usd": round(usd, 6),
                "steps": steps,
            }

    def _log_call(
        self,
        ledger: CostLedger | None,
        run_id: str,
        step: int,
        response: GeminiResponse,
        cost: dict[str, Any],
    ) -> None:
        if ledger is None:
            return
        ledger.log(
            CostEntry(
                ts=utc_now_iso(),
                run_id=run_id,
                kind="controller_call",
                label=f"step_{step}",
                usd=cost["estimated_usd"],
                wall_seconds=round(response.wall_s, 4),
                model=response.model_id,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.output_tokens,
                meta={
                    "provider": "google_ai_studio",
                    "basis": cost["basis"],
                    "pricing": cost["pricing"],
                    "free_tier_eligible": cost["free_tier_eligible"],
                    "candidate_tokens": response.candidate_tokens,
                    "thought_tokens": response.thought_tokens,
                    "total_tokens": response.total_tokens,
                    "input_usd_per_million": cost["input_usd_per_million"],
                    "output_usd_per_million": cost["output_usd_per_million"],
                    "thinking_level": self.thinking_level,
                    "finish_reason": response.finish_reason,
                    "response_id": response.response_id,
                    "attempts": response.attempts,
                    "forced_final": step == self.max_steps,
                },
            )
        )
