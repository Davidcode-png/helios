"""Shared type aliases used across request and response schemas."""

from __future__ import annotations

from typing import Literal

StrategyName = Literal["agent", "one_shot"]
ThinkingLevel = Literal["minimal", "low", "medium", "high"]
RunStatus = Literal["queued", "running", "done", "failed"]

__all__ = ["RunStatus", "StrategyName", "ThinkingLevel"]
