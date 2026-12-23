"""Domain model and constants for one investigation request."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

STRATEGY_NAMES = ("agent", "one_shot")
ALLOWED_VIDEO_EXTENSIONS = frozenset(
    {
        ".mp4",
        ".m4v",
        ".mov",
        ".webm",
        ".mkv",
        ".avi",
        ".mpeg",
        ".mpg",
        ".ts",
        ".flv",
        ".wmv",
        ".3gp",
    }
)
BROWSER_PLAYABLE_EXTENSIONS = frozenset({".mp4", ".m4v", ".mov", ".webm"})


@dataclass(frozen=True)
class RunOptions:
    """Validated request options stored in ``meta.json``."""

    question: str
    strategy: str
    frames: int
    start_s: float | None = None
    end_s: float | None = None
    max_steps: int = 6
    thinking_level: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "strategy": self.strategy,
            "frames": self.frames,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "max_steps": self.max_steps,
            "thinking_level": self.thinking_level,
        }


__all__ = [
    "ALLOWED_VIDEO_EXTENSIONS",
    "BROWSER_PLAYABLE_EXTENSIONS",
    "STRATEGY_NAMES",
    "RunOptions",
]
