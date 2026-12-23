"""Real-video frame extraction with PyAV (bundled FFmpeg libraries, no system ffmpeg needed).

Samples a bounded number of frames from any container PyAV can read and returns them as PIL
images for the existing ``FrameTools`` / ``eval_suite --video`` / web pipeline. Each frame keeps
the real presentation time it was decoded from, so agents can reason in seconds, not just indices.
Roboflow's hosted LMM endpoint accepts one still image per request; video is always represented
as a sequence of stills here, and ``storyboard`` / ``look`` / ``scan`` reason over them as usual.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import av
from PIL import Image

DEFAULT_SAMPLE_FRAMES = 12
UNIFORM = "uniform"
PER_SECOND = "per_second"


class VideoError(RuntimeError):
    """Raised when a video cannot be read or yields no frames."""


def _stream_duration_s(
    container: av.container.InputContainer, stream: av.VideoStream
) -> float | None:
    """Stream duration is the tightest bound for seeking; fall back to the container."""
    if stream.duration and stream.time_base:
        duration = float(stream.duration * stream.time_base)
        if duration > 0:
            return duration
    if container.duration:
        duration = container.duration / 1_000_000
        if duration > 0:
            return duration
    return None


def _stream_fps(stream: av.VideoStream) -> float | None:
    for rate in (stream.average_rate, stream.guessed_rate):
        if rate is not None and float(rate) > 0:
            return float(rate)
    return None


def _first_video_stream(container: av.container.InputContainer) -> av.VideoStream | None:
    """First real video stream, skipping attached cover art on audio files."""
    for stream in container.streams.video:
        disposition = stream.disposition
        attached_pic = getattr(type(disposition), "attached_pic", 0)
        if disposition is None or not (disposition & attached_pic):
            return stream
    return None


def _probe_container(
    container: av.container.InputContainer, stream: av.VideoStream, video: Path
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "width": int(stream.width or 0),
        "height": int(stream.height or 0),
        "video_name": video.name,
    }
    fps = _stream_fps(stream)
    if fps is not None:
        meta["source_fps"] = round(fps, 4)
    duration = _stream_duration_s(container, stream)
    if duration is not None:
        meta["duration_s"] = round(duration, 4)
    if stream.codec_context and stream.codec_context.name:
        meta["codec"] = stream.codec_context.name
    if stream.frames and stream.frames > 0:
        meta["frame_count"] = int(stream.frames)
    return meta


def probe_video(video: str | Path) -> dict[str, Any]:
    """Best-effort metadata (resolution, native fps, duration, codec); ``{}`` on any failure."""
    path = Path(video)
    if not path.is_file():
        return {}
    try:
        with av.open(str(path), mode="r") as container:
            stream = _first_video_stream(container)
            if stream is None:
                return {}
            return _probe_container(container, stream, path)
    except (av.FFmpegError, OSError, ValueError):
        return {}


def _relative_time(frame: av.VideoFrame, stream_start: float) -> float | None:
    if frame.time is None:
        return None
    return float(frame.time) - stream_start


def _decode_nearest(
    container: av.container.InputContainer,
    stream: av.VideoStream,
    stream_start: float,
    target_s: float,
) -> tuple[Image.Image, float]:
    """Decode the frame whose presentation time is closest to ``target_s`` (seconds)."""
    if stream.time_base is None:
        raise VideoError("video stream has no time base")
    offset = int((stream_start + target_s) / stream.time_base)
    container.seek(offset, stream=stream, backward=True, any_frame=False)
    before: tuple[av.VideoFrame, float] | None = None
    after: tuple[av.VideoFrame, float] | None = None
    for frame in container.decode(stream):
        frame_time = _relative_time(frame, stream_start)
        if frame_time is None:
            continue
        if frame_time <= target_s + 1e-6:
            before = (frame, frame_time)
            continue
        after = (frame, frame_time)
        break
    if before is None and after is None:
        raise VideoError(f"no decodable frame near {target_s:.3f} s")
    if before is None:
        chosen = after
    elif after is None:
        chosen = before
    else:
        chosen = after if abs(after[1] - target_s) < abs(target_s - before[1]) else before
    assert chosen is not None
    frame, frame_time = chosen
    return frame.to_image().convert("RGB"), frame_time


def _fit_side(image: Image.Image, max_side: int | None) -> Image.Image:
    if max_side is None or max(image.size) <= max_side:
        return image
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


def _sample_targets(
    *,
    window_start: float,
    window_end: float,
    fps: float | None,
    n_frames: int | None,
) -> tuple[list[float], str, int]:
    """Uniform midpoint targets across the window: ``n_frames`` frames, or ``round(window*fps)``."""
    window = window_end - window_start
    if fps is not None:
        count = max(1, round(window * fps))
        sampling = PER_SECOND
    else:
        count = n_frames if n_frames is not None else DEFAULT_SAMPLE_FRAMES
        sampling = UNIFORM
    step = window / count
    targets = [window_start + (index + 0.5) * step for index in range(count)]
    return targets, sampling, count


def extract_frames(
    video: str | Path,
    *,
    fps: float | None = None,
    n_frames: int | None = None,
    max_frames: int | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    max_side: int | None = None,
    dedupe: bool = True,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Sample ``video`` into a bounded list of frames plus a JSON-friendly metadata dict.

    Two sampling modes (pass at most one; the default is ``n_frames=12``):

    - ``n_frames``: up to ``n_frames`` frames spread evenly across the window.
    - ``fps``: up to ``round(window_s * fps)`` frames, one every ``1/fps`` seconds.

    ``max_frames`` caps the count in either mode. ``start_s``/``end_s`` restrict sampling to a
    window inside the video (default: the whole video). Frames are decoded with PyAV at the
    nearest presentation time to each uniform midpoint target, optionally downscaled so the
    longest side is at most ``max_side``. With ``dedupe`` (default), consecutive picks that decode
    to the same source timestamp (short clips asked for too many frames) are collapsed.

    Returns:
        ``(frames, meta)`` where ``meta`` includes source metadata from ``probe_video`` plus
        ``kind="video"``, ``sampling`` (``"uniform"`` or ``"per_second"``), ``n_frames``,
        ``timestamps_s`` (real decoded times in seconds), ``start_s``/``end_s``/``window_s``,
        ``targets_s``, ``frame_width``/``frame_height`` and, as appropriate, ``n_frames_target``
        or ``sample_fps``.

    Raises:
        ValueError: for bad parameter combinations or values.
        VideoError: if the file is missing, has no video stream, or fails to decode.
    """
    if fps is not None and n_frames is not None:
        raise ValueError("pass fps or n_frames, not both")
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError(f"fps must be > 0, got {fps}")
    if n_frames is not None and n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")
    if max_frames is not None and max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    if max_side is not None and max_side < 16:
        raise ValueError(f"max_side must be >= 16 or None, got {max_side}")
    path = Path(video)
    if not path.is_file():
        raise VideoError(f"video file not found: {path}")

    try:
        with av.open(str(path), mode="r") as container:
            stream = _first_video_stream(container)
            if stream is None:
                raise VideoError(f"{path.name} has no video stream")
            stream.thread_type = "AUTO"
            meta = _probe_container(container, stream, path)
            duration = meta.get("duration_s")
            if not duration:
                raise VideoError(f"{path.name} has no usable duration metadata")
            window_start = 0.0 if start_s is None else float(start_s)
            window_end = float(duration) if end_s is None else min(float(end_s), float(duration))
            if not math.isfinite(window_start) or window_start < 0:
                raise ValueError(f"start_s must be >= 0, got {start_s}")
            if window_start >= duration:
                raise VideoError(
                    f"start_s {window_start:g} is at or past the end of the video ({duration} s)"
                )
            if window_end - window_start <= 0:
                raise ValueError(
                    f"sampling window is empty: start_s={window_start:g}, end_s={end_s:g}"
                )
            targets, sampling, _ = _sample_targets(
                window_start=window_start,
                window_end=window_end,
                fps=fps,
                n_frames=n_frames,
            )
            if max_frames is not None:
                targets = targets[:max_frames]
            stream_start = (
                float(stream.start_time * stream.time_base)
                if stream.start_time is not None and stream.time_base is not None
                else 0.0
            )
            frames: list[Image.Image] = []
            timestamps: list[float] = []
            for target in targets:
                image, frame_time = _decode_nearest(container, stream, stream_start, target)
                if dedupe and timestamps and abs(frame_time - timestamps[-1]) < 1e-3:
                    continue
                frames.append(_fit_side(image, max_side))
                timestamps.append(frame_time)
    except av.FFmpegError as exc:
        raise VideoError(f"could not decode {path.name}: {exc}") from None
    if not frames:
        raise VideoError(f"video produced no frames: {path}")

    meta.update(
        {
            "kind": "video",
            "video_path": str(path),
            "sampling": sampling,
            "n_frames": len(frames),
            "start_s": round(window_start, 4),
            "end_s": round(window_end, 4),
            "window_s": round(window_end - window_start, 4),
            "targets_s": [round(t, 4) for t in targets],
            "timestamps_s": [round(t, 4) for t in timestamps],
            "max_side": max_side,
            "frame_width": frames[0].size[0],
            "frame_height": frames[0].size[1],
        }
    )
    if sampling == UNIFORM:
        meta["n_frames_target"] = n_frames if n_frames is not None else DEFAULT_SAMPLE_FRAMES
    else:
        meta["sample_fps"] = fps
    if max_frames is not None:
        meta["max_frames"] = max_frames
    return frames, meta
