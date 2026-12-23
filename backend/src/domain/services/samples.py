"""Bundled sample clips: manifest parsing, URL building and safe file lookup."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from src.core.config import API_PREFIX, settings
from src.domain.schemas.sample import SampleEntry, SampleInfo
from src.domain.services.errors import NotFoundError

logger = logging.getLogger(__name__)

SAMPLE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def _manifest() -> list[SampleEntry]:
    """Read valid manifest entries, skipping invalid rows instead of failing the listing."""
    manifest_path = settings.samples_dir / "index.json"
    if not manifest_path.is_file():
        return []
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("sample manifest %s is unreadable: %s", manifest_path, exc)
        return []
    if not isinstance(raw, list):
        logger.warning("sample manifest %s must be a JSON list", manifest_path)
        return []
    entries: list[SampleEntry] = []
    for item in raw:
        try:
            entries.append(SampleEntry.model_validate(item))
        except ValueError as exc:
            logger.warning("skipping invalid sample entry in %s: %s", manifest_path, exc)
    return entries


def list_samples() -> list[SampleInfo]:
    """Return manifest entries annotated with API URLs for poster and video."""
    return [
        SampleInfo(
            **entry.model_dump(),
            poster_url=f"{API_PREFIX}/samples/{entry.id}/poster",
            video_url=f"{API_PREFIX}/samples/{entry.id}/video",
        )
        for entry in _manifest()
    ]


def get_sample_entry(sample_id: str) -> SampleEntry:
    """Look up one manifest entry by id, rejecting ids that are not path-safe."""
    if not SAMPLE_ID_PATTERN.fullmatch(sample_id):
        raise NotFoundError(f"sample {sample_id!r} not found")
    for entry in _manifest():
        if entry.id == sample_id:
            return entry
    raise NotFoundError(f"sample {sample_id!r} not found")


def sample_file(sample_id: str, kind: str) -> Path:
    """Return the poster JPEG or video file of a bundled sample, confined to samples_dir."""
    entry = get_sample_entry(sample_id)
    if kind not in ("video", "poster"):
        raise NotFoundError(f"sample {sample_id!r} has no {kind}")
    name = entry.filename if kind == "video" else entry.poster
    root = settings.samples_dir.resolve()
    path = (settings.samples_dir / name).resolve()
    if root not in path.parents or not path.is_file():
        raise NotFoundError(f"sample {kind} for {sample_id!r} is missing on the server")
    return path
