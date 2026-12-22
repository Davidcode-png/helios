"""Real-video frame extraction for the ``helios-bench --video`` mode.

Samples frames from an mp4 (or any container ffmpeg can read) and loads them as PIL images for the
existing ``FrameTools`` pipeline. Sampling is bounded by default: 12 frames spread evenly across the
whole timeline (``n_frames``), or a per-second rate (``fps``) for short clips. Roboflow's hosted LMM
endpoint accepts exactly one still image per request, so video is always represented as a sequence
of stills here; the ``storyboard``/``look``/``scan`` tools then reason over them as usual.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image


class VideoError(RuntimeError):
    """Raised when a video cannot be read or yields no frames."""


def _find_ffmpeg() -> str | None:
    """The `ffmpeg` binary on PATH, or imageio-ffmpeg's bundled one when installed."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]  # optional: bundled ffmpeg binary

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None


def _find_ffprobe() -> str | None:
    exe = shutil.which("ffprobe")
    if exe:
        return exe
    ffmpeg = _find_ffmpeg()
    if ffmpeg:
        candidate = Path(ffmpeg).with_name("ffprobe")
        if candidate.is_file():
            return str(candidate)
    return None


def probe_video(video: Path) -> dict[str, Any]:
    """Best-effort ffprobe metadata (resolution, native fps, duration); {} on any failure."""
    exe = _find_ffprobe()
    if exe is None:
        return {}
    try:
        result = subprocess.run(
            [
                exe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate:format=duration",
                "-of",
                "json",
                str(video),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        data = json.loads(result.stdout)
    except Exception:
        return {}
    meta: dict[str, Any] = {}
    streams = data.get("streams") or []
    if streams:
        stream = streams[0]
        meta["width"] = stream.get("width")
        meta["height"] = stream.get("height")
        frame_rate = stream.get("r_frame_rate")
        if frame_rate:
            try:
                numerator, _, denominator = str(frame_rate).partition("/")
                denominator = denominator or 1
                if int(denominator):
                    meta["source_fps"] = round(int(numerator) / int(denominator), 4)
            except ValueError:
                pass
    duration = (data.get("format") or {}).get("duration")
    if duration:
        try:
            meta["duration_s"] = round(float(duration), 4)
        except (TypeError, ValueError):
            pass
    return meta


DEFAULT_SAMPLE_FRAMES = 12


def _duration_s(video: Path) -> float | None:
    """Duration in seconds from ffprobe, or None if unavailable."""
    duration = probe_video(video).get("duration_s")
    return duration if isinstance(duration, (int, float)) and duration > 0 else None


def _even_subset(items: list[Path], count: int) -> list[Path]:
    """Pick ``count`` items evenly spread across ``items``, keeping the first and the last."""
    if count >= len(items):
        return items
    if count == 1:
        return items[:1]
    picks = {round(index * (len(items) - 1) / (count - 1)) for index in range(count)}
    return [items[index] for index in sorted(picks)]


def extract_frames(
    video: str | Path,
    *,
    fps: float | None = None,
    n_frames: int | None = None,
    max_frames: int | None = None,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Sample ``video`` into a manageable set of frames for the tools.

    Two sampling modes (pass one; neither defaults to ``n_frames=DEFAULT_SAMPLE_FRAMES``):

    - ``n_frames``: ``n_frames`` frames spread evenly across the whole timeline (default 12).
      The ffprobe duration is turned into a uniform rate; when duration is unavailable it falls
      back to one frame per second and evens the pick out afterwards.
    - ``fps``: at most one frame every ``1/fps`` seconds — the per-second rate, for temporal
      density on short clips.

    ``max_frames`` hard-caps the result in either mode. Frames are written as numbered PNGs to a
    scratch directory, loaded back in timestamp order, and the scratch directory is removed; only
    the in-memory PIL images and the metadata dict survive.
    """
    if fps is not None and n_frames is not None:
        raise ValueError("pass fps or n_frames, not both")
    if fps is not None and fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if n_frames is not None and n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")
    if max_frames is not None and max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    path = Path(video)
    if not path.is_file():
        raise VideoError(f"video file not found: {path}")
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise VideoError(
            "ffmpeg is not installed. Install it (https://ffmpeg.org) or run "
            "`uv pip install imageio-ffmpeg` for a bundled binary."
        )

    uniform_target: int | None = None
    if fps is not None:
        rate_filter = f"fps={fps}"
    else:
        uniform_target = n_frames if n_frames is not None else DEFAULT_SAMPLE_FRAMES
        duration = _duration_s(path)
        if duration:
            # Integer rational so av_parse_video_rate is happy: target frames over the whole
            # clip length in milliseconds.
            milliseconds = max(1, round(duration * 1000))
            rate_filter = f"fps={uniform_target * 1000}/{milliseconds}"
        else:
            rate_filter = "fps=1"  # fallback: one/second, then evened out below

    work = Path(tempfile.mkdtemp(prefix="helios-video-"))
    pattern = work / "frame_%04d.png"
    try:
        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(path),
                "-vf",
                rate_filter,
                str(pattern),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoError(f"ffmpeg failed: {exc}") from None
    try:
        if result.returncode != 0:
            raise VideoError(
                f"ffmpeg failed (exit {result.returncode}): {(result.stderr or '').strip()[-300:]}"
            )
        files = sorted(work.glob("frame_*.png"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        if not files:
            raise VideoError(f"ffmpeg extracted no frames from {path}")
        if max_frames is not None:
            files = files[:max_frames]
        if uniform_target is not None:
            files = _even_subset(files, uniform_target)
        frames = [Image.open(file).convert("RGB") for file in files]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    meta: dict[str, Any] = {
        "kind": "video",
        "video_path": str(path),
        "video_name": path.name,
        "sampling": "uniform" if uniform_target is not None else "per_second",
        "n_frames": len(frames),
    }
    if uniform_target is not None:
        meta["n_frames_target"] = uniform_target
    else:
        meta["sample_fps"] = fps
    meta["width"], meta["height"] = frames[0].size
    meta.update(probe_video(path))
    return frames, meta
