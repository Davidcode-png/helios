"""Filesystem layout and media helpers for web investigations.

Each run owns ``<data_dir>/runs/<run_id>/``:
``meta.json`` (request + video facts), ``status.json`` (live stage), ``result.json`` (evidence,
trace, cost), ``source.<ext>`` (the uploaded or sample video) and ``frames/frame_NN.jpg``.
Writes are atomic so a polling client never reads a half-written JSON document.
"""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from helios.bench import write_json_atomic
from helios.cost import utc_now_iso

RUN_ID_PATTERN = re.compile(r"^web-(?:agent|one_shot)-\d{8}T\d{6}Z-[0-9a-f]{6}$")
RUNS_DIRNAME = "runs"

VIDEO_MEDIA_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".ts": "video/mp2t",
    ".flv": "video/x-flv",
    ".wmv": "video/x-ms-wmv",
    ".3gp": "video/3gpp",
}


def video_media_type(path: Path) -> str:
    """Return the response content type for a stored video, or a safe binary fallback."""
    return VIDEO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")


@dataclass(frozen=True)
class RunPaths:
    run_id: str
    root: Path

    @property
    def meta(self) -> Path:
        return self.root / "meta.json"

    @property
    def status(self) -> Path:
        return self.root / "status.json"

    @property
    def result(self) -> Path:
        return self.root / "result.json"

    @property
    def frames_dir(self) -> Path:
        return self.root / "frames"

    def frame_image(self, index: int) -> Path:
        return self.frames_dir / f"frame_{index:02d}.jpg"

    def source_video(self) -> Path | None:
        """The single stored ``source.<ext>`` file, if the run has one."""
        matches = sorted(self.root.glob("source.*"))
        return matches[0] if matches else None


class InvestigationStore:
    """Read and write run directories under ``data_dir/runs``."""

    def __init__(self, data_dir: Path | str):
        self.data_dir = Path(data_dir)
        self.runs_dir = self.data_dir / RUNS_DIRNAME

    def new_run_id(self, strategy: str) -> str:
        """Allocate a sortable, unguessable-enough run id that is also a safe directory name."""
        if strategy not in ("agent", "one_shot"):
            raise ValueError(f"unknown strategy {strategy!r}")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        for _ in range(16):
            run_id = f"web-{strategy}-{stamp}-{uuid.uuid4().hex[:6]}"
            if not (self.runs_dir / run_id).exists():
                return run_id
        raise RuntimeError("could not allocate a unique run id")

    def paths(self, run_id: str) -> RunPaths | None:
        """Return run paths only for an existing run whose id matches the strict pattern."""
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return None
        paths = RunPaths(run_id=run_id, root=self.runs_dir / run_id)
        return paths if paths.root.is_dir() else None

    def create_run(self, meta: dict[str, Any]) -> RunPaths:
        run_id = str(meta.get("run_id", ""))
        if not RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError(f"invalid run id {run_id!r}")
        paths = RunPaths(run_id=run_id, root=self.runs_dir / run_id)
        paths.frames_dir.mkdir(parents=True, exist_ok=False)
        self.write_meta(paths, meta)
        self.update_status(paths, status="queued", stage="queued")
        return paths

    def delete_run(self, paths: RunPaths) -> None:
        shutil.rmtree(paths.root, ignore_errors=True)

    def read_meta(self, paths: RunPaths) -> dict[str, Any]:
        return self._read_json(paths.meta) or {}

    def write_meta(self, paths: RunPaths, meta: dict[str, Any]) -> None:
        write_json_atomic(paths.meta, meta)

    def read_status(self, paths: RunPaths) -> dict[str, Any]:
        return self._read_json(paths.status) or {"status": "failed", "stage": "failed"}

    def update_status(self, paths: RunPaths, *, status: str, stage: str, **extra: Any) -> None:
        payload = {"status": status, "stage": stage, "updated_utc": utc_now_iso(), **extra}
        write_json_atomic(paths.status, payload)

    def read_result(self, paths: RunPaths) -> dict[str, Any] | None:
        return self._read_json(paths.result)

    def save_result(self, paths: RunPaths, result: dict[str, Any]) -> Path:
        return write_json_atomic(paths.result, result)

    def save_frame_images(self, paths: RunPaths, frames: Sequence[Image.Image]) -> None:
        """Store UI previews of the sampled frames as JPEGs."""
        paths.frames_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(frames):
            frame.save(paths.frame_image(index), format="JPEG", quality=85, optimize=True)

    def list_run_ids(self) -> list[str]:
        """Newest first by ``meta.created_utc`` (ties broken by run id descending)."""
        if not self.runs_dir.is_dir():
            return []
        runs: list[tuple[str, str]] = []
        for entry in self.runs_dir.iterdir():
            if not (entry.is_dir() and RUN_ID_PATTERN.fullmatch(entry.name)):
                continue
            meta = self._read_json(entry / "meta.json") or {}
            runs.append((str(meta.get("created_utc") or ""), entry.name))
        return [run_id for _, run_id in sorted(runs, reverse=True)]

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any] | None:
        # Atomic replaces can briefly race a concurrent reader on Windows (sharing violation or
        # an in-flight rename); retry a couple of times before treating the file as absent.
        for attempt in range(3):
            try:
                if not path.is_file():
                    data: Any = None
                else:
                    data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = None
            else:
                if isinstance(data, dict):
                    return data
                if path.is_file():
                    return None
            if attempt < 2:
                time.sleep(0.005 * (attempt + 1))
        return None
