"""VLM-backed examination tools over a fixed list of frames, with per-call cost logging."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image

from helios import config
from helios.cost import CostEntry, CostLedger, roboflow_vlm_call_cost, utc_now_iso
from helios.media import contact_sheet
from helios.roboflow import RoboflowClient


@dataclass(frozen=True)
class Observation:
    """One tool call: what was asked, what came back, and what it cost."""

    tool: str
    prompt: str
    answer: str
    frame_indices: tuple[int, ...]
    model_id: str
    wall_s: float
    cost: dict[str, Any]
    inference_id: str | None = None
    attempts: int = 1

    @property
    def credits(self) -> float:
        return float(self.cost["credits"])

    @property
    def usd(self) -> float:
        return float(self.cost["estimated_usd"])

    @property
    def execution_seconds(self) -> float:
        return float(self.cost["execution_seconds"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "frame_indices": list(self.frame_indices),
            "prompt": self.prompt,
            "answer": self.answer,
            "model_id": self.model_id,
            "inference_id": self.inference_id,
            "wall_s": round(self.wall_s, 4),
            "execution_seconds": self.cost["execution_seconds"],
            "seconds_basis": self.cost["seconds_basis"],
            "provider_reported_timing": self.cost["provider_reported_timing"],
            "credits": self.cost["credits"],
            "usd": self.cost["estimated_usd"],
            "attempts": self.attempts,
        }


class FrameTools:
    """Examine frames with a hosted VLM. Frame indices are positions in ``frames``.

    Every successful call is appended to ``observations`` and, when a ledger is given, logged as
    one ``vlm_call`` entry.
    """

    def __init__(
        self,
        frames: Sequence[Image.Image],
        client: RoboflowClient,
        *,
        ledger: CostLedger | None = None,
        run_id: str = "",
        model_id: str | None = None,
        max_new_tokens: int = config.VLM_MAX_NEW_TOKENS,
        timestamps_s: Sequence[float] | None = None,
    ):
        self.frames = list(frames)
        self.client = client
        self.ledger = ledger
        self.run_id = run_id
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        if timestamps_s is not None and len(timestamps_s) != len(self.frames):
            raise ValueError("timestamps_s must match frames in length")
        self.timestamps_s: tuple[float, ...] | None = (
            None if timestamps_s is None else tuple(float(t) for t in timestamps_s)
        )
        self.observations: list[Observation] = []

    def frame_label(self, index: int) -> str:
        """Human label for a frame, including its source timestamp when known."""
        if self.timestamps_s is None:
            return f"Frame {index}"
        return f"Frame {index} ({self.timestamps_s[index]:.2f}s)"

    @property
    def credits(self) -> float:
        return sum(o.credits for o in self.observations)

    @property
    def usd(self) -> float:
        return sum(o.usd for o in self.observations)

    def _call(
        self, tool: str, image: Image.Image | None, prompt: str, frame_indices: Sequence[int]
    ) -> Observation:
        response = self.client.lmm(
            image, prompt, model_id=self.model_id, max_new_tokens=self.max_new_tokens
        )
        cost = roboflow_vlm_call_cost(
            processing_time_s=response.processing_time_s,
            provider_time_s=response.provider_time_s,
            wall_seconds=response.wall_s,
        )
        observation = Observation(
            tool=tool,
            prompt=prompt,
            answer=response.text,
            frame_indices=tuple(frame_indices),
            model_id=response.model_id,
            wall_s=response.wall_s,
            cost=cost,
            inference_id=response.inference_id,
            attempts=response.attempts,
        )
        self.observations.append(observation)
        if self.ledger is not None:
            self.ledger.log(
                CostEntry(
                    ts=utc_now_iso(),
                    run_id=self.run_id,
                    kind="vlm_call",
                    label=tool,
                    usd=cost["estimated_usd"],
                    wall_seconds=round(response.wall_s, 4),
                    model=response.model_id,
                    meta={
                        "provider": "roboflow_serverless",
                        "basis": cost["basis"],
                        "credits": cost["credits"],
                        "execution_seconds": cost["execution_seconds"],
                        "seconds_basis": cost["seconds_basis"],
                        "provider_reported_timing": cost["provider_reported_timing"],
                        "inference_id": response.inference_id,
                        "frame_indices": list(frame_indices),
                        "n_frames": len(frame_indices),
                        "attempts": response.attempts,
                    },
                )
            )
        return observation

    def ask_text(self, prompt: str) -> Observation:
        """Text-only question; the hosted endpoint requires an image, so a blank one is sent."""
        return self._call("ask_text", None, prompt, ())

    def look(self, frame_index: int, prompt: str) -> Observation:
        """Ask about one frame."""
        return self._call("look", self.frames[frame_index], prompt, (frame_index,))

    def storyboard(
        self,
        frame_indices: Sequence[int],
        prompt: str,
        *,
        labels: Sequence[str] | None = None,
        cols: int | None = None,
    ) -> Observation:
        """Show several frames at once as one labelled contact sheet (the endpoint takes one image)."""
        indices = list(frame_indices)
        if labels is None:
            labels = [self.frame_label(index) for index in indices]
        width = self.frames[indices[0]].size[0]
        if width <= 448:
            sheet = contact_sheet([self.frames[i] for i in indices], labels, cols=cols)
        else:
            # Larger video frames need larger label bars to stay legible after model downscaling.
            bar = round(width * 0.055)
            sheet = contact_sheet(
                [self.frames[i] for i in indices],
                labels,
                cols=cols,
                label_height=bar,
                label_font_size=round(width * 0.04),
            )
        return self._call("storyboard", sheet, prompt, indices)

    def scan(self, frame_indices: Sequence[int], predicate: str) -> list[Observation]:
        """Ask the same yes/no predicate about each listed frame separately."""
        prompt = predicate
        if "yes or no" not in prompt.lower():
            prompt = f"{predicate} Answer with only yes or no."
        return [self.look(index, prompt) for index in frame_indices]
