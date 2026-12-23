"""Investigation service behind the FastAPI routes: uploads, jobs, samples, history, health.

Jobs run on daemon worker threads so an upload request returns immediately with HTTP 202 and the
client polls ``GET /api/investigations/{id}``. Concurrency and per-client hourly run limits are
in-memory (single-process) guards against burning free-tier quota on a public deployment.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from helios import config, investigate
from helios.agent import AgentController
from helios.cost import CostLedger, utc_now_iso
from helios.eval_suite import OneShotBaseline
from helios.gemini import THINKING_LEVELS, GeminiClient, GeminiError
from helios.roboflow import RoboflowClient, RoboflowError
from helios.video import VideoError, extract_frames, probe_video
from helios.web.models import (
    BudgetStatus,
    FrameRef,
    HealthResponse,
    InvestigationCreated,
    InvestigationDetail,
    InvestigationSummary,
    KeysStatus,
    LimitsInfo,
    SampleEntry,
    SampleInfo,
    VideoDetail,
)
from helios.web.store import InvestigationStore, RunPaths

logger = logging.getLogger(__name__)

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
UPLOAD_CHUNK_BYTES = 1024 * 1024
SAMPLE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
RATE_WINDOW_S = 3600.0


class ServiceError(RuntimeError):
    """Base error mapped to an HTTP response by the app's exception handler."""

    status_code = 500

    def __init__(self, message: str, *, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.headers = headers or {}


class ValidationError(ServiceError):
    status_code = 422


class NotFoundError(ServiceError):
    status_code = 404


class UnsupportedMediaError(ServiceError):
    status_code = 415


class PayloadTooLargeError(ServiceError):
    status_code = 413


class RateLimitError(ServiceError):
    status_code = 429

    def __init__(self, message: str):
        super().__init__(message, headers={"Retry-After": "60"})


class BusyError(ServiceError):
    status_code = 503

    def __init__(self, message: str):
        super().__init__(message, headers={"Retry-After": "5"})


class ServiceUnavailableError(ServiceError):
    status_code = 503


@dataclass(frozen=True)
class WebSettings:
    """Deployment knobs; every field has a safe default and can come from the environment."""

    data_dir: Path = field(default_factory=lambda: config.DATA_DIR / "web")
    samples_dir: Path = field(default_factory=lambda: config.SAMPLES_DIR)
    ledger_path: Path = field(default_factory=lambda: config.COST_LEDGER)
    max_upload_mb: float = 40.0
    max_video_seconds: float = 90.0
    max_frames: int = 16
    max_question_chars: int = 500
    max_steps: int = 10
    runs_per_hour: int = 20
    max_concurrent: int = 2
    max_side: int = 768
    stale_after_s: float = 900.0
    cors_origins: tuple[str, ...] = ("*",)
    vlm_model: str | None = None
    controller_model: str | None = None
    max_new_tokens: int = config.VLM_MAX_NEW_TOKENS
    controller_max_output_tokens: int = config.CONTROLLER_MAX_OUTPUT_TOKENS

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @classmethod
    def from_env(cls) -> WebSettings:
        """Build settings from ``HELIOS_WEB_*``/``HELIOS_CORS_ORIGINS`` variables."""
        origins_raw = os.environ.get("HELIOS_CORS_ORIGINS", "*")
        origins = tuple(origin.strip() for origin in origins_raw.split(",") if origin.strip())
        return cls(
            data_dir=_env_path("HELIOS_WEB_DATA_DIR", config.DATA_DIR / "web"),
            samples_dir=_env_path("HELIOS_SAMPLES_DIR", config.SAMPLES_DIR),
            max_upload_mb=_env_positive("HELIOS_WEB_MAX_UPLOAD_MB", 40.0, float),
            max_video_seconds=_env_positive("HELIOS_WEB_MAX_VIDEO_SECONDS", 90.0, float),
            max_frames=_env_positive("HELIOS_WEB_MAX_FRAMES", 16, int),
            max_question_chars=_env_positive("HELIOS_WEB_MAX_QUESTION_CHARS", 500, int),
            max_steps=_env_positive("HELIOS_WEB_MAX_STEPS", 10, int),
            runs_per_hour=_env_positive("HELIOS_WEB_RUNS_PER_HOUR", 20, int),
            max_concurrent=_env_positive("HELIOS_WEB_MAX_CONCURRENT", 2, int),
            stale_after_s=_env_positive("HELIOS_WEB_STALE_AFTER_S", 900.0, float),
            cors_origins=origins or ("*",),
            vlm_model=os.environ.get("HELIOS_ROBOFLOW_MODEL") or None,
            controller_model=os.environ.get("HELIOS_GEMINI_MODEL") or None,
        )


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else default


def _env_positive(name: str, default: Any, cast: type) -> Any:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError:
        logger.warning("%s=%r is not a valid number; using %r", name, raw, default)
        return default
    if not math.isfinite(float(value)) or value <= 0:
        logger.warning("%s=%r must be positive; using %r", name, raw, default)
        return default
    return value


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


class _Slot:
    """One reserved concurrency slot, released exactly once."""

    def __init__(self, release: Any):
        self._release = release
        self._lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._release()


def format_timecode(seconds: float) -> str:
    """``MM:SS.s`` under an hour, ``HH:MM:SS`` above it."""
    value = max(0.0, float(seconds))
    if value >= 3600:
        hours = int(value // 3600)
        minutes = int(value % 3600 // 60)
        return f"{hours:02d}:{minutes:02d}:{int(value % 60):02d}"
    minutes = int(value // 60)
    return f"{minutes:02d}:{value - minutes * 60:04.1f}"


def _age_seconds(timestamp: str | None) -> float:
    if not timestamp:
        return 0.0
    try:
        moment = datetime.fromisoformat(timestamp)
    except ValueError:
        return 0.0
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return max(0.0, (datetime.now(UTC) - moment).total_seconds())


def _env_flag(name: str) -> bool:
    return bool(os.environ.get(name, "").strip())


class InvestigationService:
    """Synchronous core of the API; routes stay thin wrappers around this class."""

    def __init__(self, settings: WebSettings, store: InvestigationStore | None = None):
        self.settings = settings
        self.store = store or InvestigationStore(settings.data_dir)
        self._slots = threading.Semaphore(settings.max_concurrent)
        self._lock = threading.Lock()
        self._requests: dict[str, deque[float]] = {}

    # ---------------------------------------------------------------- system

    def health(self) -> HealthResponse:
        config.load_env()
        keys = KeysStatus(
            roboflow=_env_flag("ROBOFLOW_API_KEY"), gemini=_env_flag("GEMINI_API_KEY")
        )
        ledger = CostLedger(self.settings.ledger_path)
        try:
            spent = ledger.total_usd()
            credits = ledger.roboflow_credits()
            ledger_ok = True
        except ValueError:
            logger.warning("cost ledger %s is unreadable; reporting zero spend", ledger.path)
            spent, credits, ledger_ok = 0.0, 0.0, False
        budget = BudgetStatus(
            spent_usd=round(spent, 6),
            budget_usd=ledger.budget_usd,
            remaining_usd=round(ledger.budget_usd - spent, 6),
            roboflow_credits_used=round(credits, 8),
            roboflow_free_credits_per_month=config.ROBOFLOW_FREE_CREDITS_PER_MONTH,
            ledger_ok=ledger_ok,
        )
        limits = LimitsInfo(
            max_upload_mb=self.settings.max_upload_mb,
            max_video_seconds=self.settings.max_video_seconds,
            max_frames=self.settings.max_frames,
            max_question_chars=self.settings.max_question_chars,
            max_steps=self.settings.max_steps,
            runs_per_hour=self.settings.runs_per_hour,
            max_concurrent=self.settings.max_concurrent,
        )
        return HealthResponse(
            live_ready=keys.roboflow and keys.gemini, keys=keys, budget=budget, limits=limits
        )

    # --------------------------------------------------------------- samples

    def _manifest(self) -> list[SampleEntry]:
        manifest_path = self.settings.samples_dir / "index.json"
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

    def samples(self) -> list[SampleInfo]:
        return [
            SampleInfo(
                **entry.model_dump(),
                poster_url=f"/api/samples/{entry.id}/poster",
                video_url=f"/api/samples/{entry.id}/video",
            )
            for entry in self._manifest()
        ]

    def sample_entry(self, sample_id: str) -> SampleEntry:
        if not SAMPLE_ID_PATTERN.fullmatch(sample_id):
            raise NotFoundError(f"sample {sample_id!r} not found")
        for entry in self._manifest():
            if entry.id == sample_id:
                return entry
        raise NotFoundError(f"sample {sample_id!r} not found")

    def sample_file(self, sample_id: str, kind: str) -> Path:
        """Return the poster JPEG or video file of a bundled sample."""
        entry = self.sample_entry(sample_id)
        if kind not in ("video", "poster"):
            raise NotFoundError(f"sample {sample_id!r} has no {kind}")
        name = entry.filename if kind == "video" else entry.poster
        root = self.settings.samples_dir.resolve()
        path = (self.settings.samples_dir / name).resolve()
        if root not in path.parents or not path.is_file():
            raise NotFoundError(f"sample {kind} for {sample_id!r} is missing on the server")
        return path

    # ------------------------------------------------------------ validation

    def validate_options(
        self,
        *,
        question: str | None,
        strategy: str,
        frames: int,
        start_s: float | None,
        end_s: float | None,
        max_steps: int,
        thinking_level: str | None,
    ) -> RunOptions:
        text = (question or "").strip()
        if not text:
            raise ValidationError("question must not be empty")
        if len(text) > self.settings.max_question_chars:
            raise ValidationError(
                f"question must be at most {self.settings.max_question_chars} characters"
            )
        if strategy not in STRATEGY_NAMES:
            raise ValidationError(f"strategy must be one of {list(STRATEGY_NAMES)}")
        if not 1 <= frames <= self.settings.max_frames:
            raise ValidationError(f"frames must be between 1 and {self.settings.max_frames}")
        if not 1 <= max_steps <= self.settings.max_steps:
            raise ValidationError(f"max_steps must be between 1 and {self.settings.max_steps}")
        level = thinking_level or None
        if level is not None and level not in THINKING_LEVELS:
            raise ValidationError(
                f"thinking_level must be one of {sorted(THINKING_LEVELS)} or omitted"
            )
        for name, value in (("start_s", start_s), ("end_s", end_s)):
            if value is not None and not math.isfinite(value):
                raise ValidationError(f"{name} must be a finite number")
        if start_s is not None and start_s < 0:
            raise ValidationError("start_s must be >= 0")
        if end_s is not None and end_s <= 0:
            raise ValidationError("end_s must be > 0")
        if start_s is not None and end_s is not None and end_s <= start_s:
            raise ValidationError("end_s must be greater than start_s")
        return RunOptions(
            question=text,
            strategy=strategy,
            frames=frames,
            start_s=start_s,
            end_s=end_s,
            max_steps=max_steps,
            thinking_level=level,
        )

    # ---------------------------------------------------- limits and readiness

    def _missing_keys(self, strategy: str) -> list[str]:
        config.load_env()
        missing = [] if _env_flag("ROBOFLOW_API_KEY") else ["ROBOFLOW_API_KEY"]
        if strategy == "agent" and not _env_flag("GEMINI_API_KEY"):
            missing.append("GEMINI_API_KEY")
        return missing

    def _require_keys(self, strategy: str) -> None:
        missing = self._missing_keys(strategy)
        if missing:
            raise ServiceUnavailableError(
                "live investigations are not configured on this server: "
                f"missing {', '.join(missing)}"
            )

    def _reserve(self, client_key: str) -> _Slot:
        """Check the per-client hourly limit, claim a worker slot, and count the request."""
        now = time.monotonic()
        with self._lock:
            history = self._requests.setdefault(client_key, deque())
            while history and now - history[0] > RATE_WINDOW_S:
                history.popleft()
            if len(history) >= self.settings.runs_per_hour:
                raise RateLimitError(
                    f"rate limit reached: at most {self.settings.runs_per_hour} investigations "
                    "per hour; try again later"
                )
            if not self._slots.acquire(blocking=False):
                raise BusyError("the investigation worker is busy; retry in a few seconds")
            history.append(now)
        return _Slot(self._slots.release)

    # ------------------------------------------------------------- creation

    def _base_meta(
        self,
        run_id: str,
        options: RunOptions,
        *,
        source: str,
        filename: str,
        sample_id: str | None,
        suffix: str,
    ) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "source": source,
            # Millisecond precision keeps the history list strictly newest-first.
            "created_utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "options": options.to_dict(),
            "video": {
                "filename": filename,
                "sample_id": sample_id,
                "extension": suffix,
                "size_bytes": 0,
                "browser_playable": suffix in BROWSER_PLAYABLE_EXTENSIONS,
                "probe": {},
            },
        }

    def create_upload(
        self,
        *,
        client_key: str,
        upload: BinaryIO,
        filename: str,
        options: RunOptions,
    ) -> InvestigationCreated:
        """Store an uploaded video, validate it, and queue the investigation job."""
        display_name = Path((filename or "").replace("\\", "/")).name.strip()
        suffix = Path(display_name).suffix.lower()
        if suffix not in ALLOWED_VIDEO_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            raise UnsupportedMediaError(
                f"unsupported video file type {suffix or '(none)'}; allowed: {allowed}"
            )
        if not display_name:
            display_name = f"upload{suffix}"
        self._require_keys(options.strategy)
        slot = self._reserve(client_key)
        paths: RunPaths | None = None
        try:
            run_id = self.store.new_run_id(options.strategy)
            paths = self.store.create_run(
                self._base_meta(
                    run_id,
                    options,
                    source="upload",
                    filename=display_name,
                    sample_id=None,
                    suffix=suffix,
                )
            )
            source_path = paths.root / f"source{suffix}"
            size, too_large = self._copy_upload(upload, source_path)
            if too_large:
                raise PayloadTooLargeError(
                    f"video exceeds the {self.settings.max_upload_mb:g} MB upload limit"
                )
            if size == 0:
                raise ValidationError("uploaded video is empty")
            probed = probe_video(source_path)
            if not probed or not probed.get("duration_s"):
                raise ValidationError(
                    "could not read a video stream from the uploaded file; is it a valid video?"
                )
            duration = float(probed["duration_s"])
            if duration > self.settings.max_video_seconds:
                raise ValidationError(
                    f"video is {duration:.1f} s long; the limit is "
                    f"{self.settings.max_video_seconds:g} s"
                )
            meta = self.store.read_meta(paths)
            meta["video"].update({"size_bytes": size, "probe": probed})
            self.store.write_meta(paths, meta)
        except BaseException:
            slot.release()
            if paths is not None:
                self.store.delete_run(paths)
            raise
        self._start_job(slot, paths, source_path)
        return InvestigationCreated(
            id=run_id, run_id=run_id, status="queued", status_url=f"/api/investigations/{run_id}"
        )

    def _copy_upload(self, upload: BinaryIO, target: Path) -> tuple[int, bool]:
        limit = self.settings.max_upload_bytes
        size = 0
        try:
            upload.seek(0)
        except (AttributeError, OSError):
            pass
        with target.open("wb") as handle:
            while True:
                chunk = upload.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    return size, True
                handle.write(chunk)
        return size, False

    def create_sample(
        self, *, client_key: str, sample_id: str, options: RunOptions
    ) -> InvestigationCreated:
        """Copy a bundled sample clip into a run directory and queue the investigation job."""
        entry = self.sample_entry(sample_id)
        sample_path = self.sample_file(sample_id, "video")
        self._require_keys(options.strategy)
        slot = self._reserve(client_key)
        paths: RunPaths | None = None
        try:
            run_id = self.store.new_run_id(options.strategy)
            suffix = sample_path.suffix.lower() or ".mp4"
            paths = self.store.create_run(
                self._base_meta(
                    run_id,
                    options,
                    source="sample",
                    filename=entry.filename,
                    sample_id=entry.id,
                    suffix=suffix,
                )
            )
            source_path = paths.root / f"source{suffix}"
            shutil.copyfile(sample_path, source_path)
            probed = probe_video(source_path)
            if not probed or not probed.get("duration_s"):
                raise ServiceUnavailableError(
                    f"sample video {entry.filename!r} is unreadable on the server"
                )
            meta = self.store.read_meta(paths)
            meta["video"].update({"size_bytes": source_path.stat().st_size, "probe": probed})
            self.store.write_meta(paths, meta)
        except BaseException:
            slot.release()
            if paths is not None:
                self.store.delete_run(paths)
            raise
        self._start_job(slot, paths, source_path)
        return InvestigationCreated(
            id=run_id, run_id=run_id, status="queued", status_url=f"/api/investigations/{run_id}"
        )

    # ---------------------------------------------------------------- jobs

    def _start_job(self, slot: _Slot, paths: RunPaths, source_path: Path) -> None:
        thread = threading.Thread(
            target=self._run_job,
            args=(slot, paths, source_path),
            name=f"helios-{paths.run_id}",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as exc:
            slot.release()
            message = "could not start an investigation worker thread"
            self._mark_failed(
                paths,
                {"type": "RuntimeError", "status_code": None, "message": message},
                meta=self.store.read_meta(paths),
                sampling=None,
            )
            raise ServiceUnavailableError(message) from exc

    def _run_job(self, slot: _Slot, paths: RunPaths, source_path: Path) -> None:
        try:
            self._execute(paths, source_path)
        except Exception as exc:
            logger.exception("investigation %s failed unexpectedly", paths.run_id)
            error = {
                "type": type(exc).__name__,
                "status_code": None,
                "message": str(exc)[:300] or type(exc).__name__,
            }
            try:
                sampling = self.store.read_status(paths).get("sampling")
                self._mark_failed(paths, error, meta=self.store.read_meta(paths), sampling=sampling)
            except Exception:
                logger.exception("could not record failure for %s", paths.run_id)
        finally:
            slot.release()

    def _execute(self, paths: RunPaths, source_path: Path) -> None:
        meta = self.store.read_meta(paths)
        options = meta["options"]
        run_id = paths.run_id
        self.store.update_status(paths, status="running", stage="sampling")
        try:
            frames, sampling = extract_frames(
                source_path,
                n_frames=options["frames"],
                start_s=options.get("start_s"),
                end_s=options.get("end_s"),
                max_side=self.settings.max_side,
            )
        except VideoError as exc:
            self._mark_failed(
                paths,
                {"type": "VideoError", "status_code": None, "message": str(exc)[:300]},
                meta=meta,
                sampling=None,
            )
            return
        self.store.save_frame_images(paths, frames)
        # Publish the sampling facts early so polling clients can show the timeline while the
        # strategy is still running (and so a crash keeps the sampled frames).
        self.store.update_status(
            paths,
            status="running",
            stage="investigating",
            sampling=self._clean_sampling(sampling),
        )
        ledger = CostLedger(self.settings.ledger_path)
        case_id = f"video_{Path(meta['video']['filename']).stem}"[:64] or "video"
        shared = {
            "question": options["question"],
            "timestamps_s": sampling["timestamps_s"],
            "ledger": ledger,
            "run_id": run_id,
            "model_id": self.settings.vlm_model,
            "max_new_tokens": self.settings.max_new_tokens,
            "case_id": case_id,
        }
        try:
            with RoboflowClient(model_id=self.settings.vlm_model) as client:
                if options["strategy"] == "agent":
                    with GeminiClient(model=self.settings.controller_model) as gemini:
                        agent = AgentController(
                            gemini,
                            model=self.settings.controller_model,
                            max_steps=options["max_steps"],
                            max_output_tokens=self.settings.controller_max_output_tokens,
                            thinking_level=options.get("thinking_level"),
                        )
                        result = investigate.run_investigation(
                            frames, strategy=agent, client=client, **shared
                        )
                else:
                    result = investigate.run_investigation(
                        frames,
                        strategy=OneShotBaseline(),
                        client=client,
                        **shared,
                    )
        except (RoboflowError, GeminiError) as exc:
            self._mark_failed(
                paths,
                {
                    "type": type(exc).__name__,
                    "status_code": exc.status_code,
                    "message": exc.message,
                },
                meta=meta,
                sampling=sampling,
            )
            return
        doc = {
            **result,
            "video": self._video_dict(meta, sampling),
            "sampling": self._clean_sampling(sampling),
            "finished_utc": utc_now_iso(),
        }
        status = "failed" if result.get("error") else "done"
        self.store.save_result(paths, doc)
        self.store.update_status(paths, status=status, stage=status, error=result.get("error"))

    def _mark_failed(
        self,
        paths: RunPaths,
        error: dict[str, Any],
        *,
        meta: dict[str, Any],
        sampling: dict[str, Any] | None,
    ) -> None:
        options = meta.get("options") or {}
        now = utc_now_iso()
        doc = {
            "schema_version": investigate.INVESTIGATION_SCHEMA_VERSION,
            "kind": "video_investigation",
            "run_id": paths.run_id,
            "strategy": options.get("strategy", "agent"),
            "question": options.get("question", ""),
            "answer": "",
            "raw_answer": "",
            "error": error,
            "wall_s": 0.0,
            "n_calls": 0,
            "credits": 0.0,
            "usd": 0.0,
            "usd_roboflow": 0.0,
            "usd_controller": 0.0,
            "cost": None,
            "strategy_config": {},
            "controller": None,
            "observations": [],
            "started_utc": now,
            "finished_utc": now,
            "video": self._video_dict(meta, sampling),
            "sampling": self._clean_sampling(sampling) if sampling else None,
        }
        self.store.save_result(paths, doc)
        self.store.update_status(paths, status="failed", stage="failed", error=error)

    # ------------------------------------------------------------ read models

    @staticmethod
    def _clean_sampling(sampling: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "sampling",
            "n_frames",
            "n_frames_target",
            "sample_fps",
            "start_s",
            "end_s",
            "window_s",
            "timestamps_s",
            "targets_s",
            "max_side",
            "frame_width",
            "frame_height",
        )
        return {key: sampling[key] for key in keys if key in sampling}

    @staticmethod
    def _video_dict(meta: dict[str, Any], sampling: dict[str, Any] | None) -> dict[str, Any]:
        video_meta = meta.get("video") or {}
        probe = video_meta.get("probe") or {}
        sampled = sampling or {}
        return {
            "filename": video_meta.get("filename") or "video",
            "source": meta.get("source") or "upload",
            "sample_id": video_meta.get("sample_id"),
            "duration_s": round(float(probe.get("duration_s") or 0.0), 3),
            "width": int(probe.get("width") or sampled.get("frame_width") or 0),
            "height": int(probe.get("height") or sampled.get("frame_height") or 0),
            "fps": probe.get("source_fps"),
            "codec": probe.get("codec"),
            "n_frames_sampled": int(sampled.get("n_frames") or 0),
            "frame_width": sampled.get("frame_width"),
            "frame_height": sampled.get("frame_height"),
            "size_bytes": int(video_meta.get("size_bytes") or 0),
            "browser_playable": bool(video_meta.get("browser_playable")),
        }

    def get_detail(self, run_id: str) -> InvestigationDetail:
        """Merge request metadata, live status and the finished result into one response model."""
        paths = self.store.paths(run_id)
        if paths is None:
            raise NotFoundError(f"investigation {run_id!r} not found")
        meta = self.store.read_meta(paths)
        status_doc = self.store.read_status(paths)
        result = self.store.read_result(paths)
        doc = result or {}
        status_value = str(status_doc.get("status") or "queued")
        if status_value not in ("queued", "running", "done", "failed"):
            status_value = "failed"
        stage = str(status_doc.get("stage") or status_value)
        error = doc.get("error") or status_doc.get("error")
        if result is None and status_value == "done":
            status_value, stage = "failed", "failed"
            error = error or {
                "type": "MissingResult",
                "status_code": None,
                "message": "the result file is missing on the server",
            }
        if status_value in ("queued", "running") and (
            _age_seconds(status_doc.get("updated_utc")) > self.settings.stale_after_s
        ):
            status_value, stage = "failed", "failed"
            error = error or {
                "type": "Interrupted",
                "status_code": None,
                "message": "the investigation was interrupted before it finished",
            }
        options = meta.get("options") or {}
        sampling = doc.get("sampling") or status_doc.get("sampling")
        timestamps = list(sampling.get("timestamps_s") or []) if sampling else []
        frames = [
            FrameRef(
                index=index,
                timestamp_s=float(timestamp),
                label=f"Frame {index} · {format_timecode(float(timestamp))}",
                image_url=f"/api/investigations/{run_id}/frames/{index}",
            )
            for index, timestamp in enumerate(timestamps)
        ]
        video_data = doc.get("video") or self._video_dict(meta, sampling)
        strategy = options.get("strategy") if options.get("strategy") in STRATEGY_NAMES else "agent"
        strategy_config = dict(doc.get("strategy_config") or {})
        config_dict = {
            "frames": options.get("frames"),
            "start_s": options.get("start_s"),
            "end_s": options.get("end_s"),
            "max_steps": options.get("max_steps"),
            "thinking_level": options.get("thinking_level"),
            "max_new_tokens": self.settings.max_new_tokens,
            "max_side": self.settings.max_side,
            "vlm_model": doc.get("model_id")
            or self.settings.vlm_model
            or config.ROBOFLOW_VLM_MODEL,
            "controller_model": strategy_config.get("controller_model"),
        }
        source_path = paths.source_video()
        return InvestigationDetail(
            id=run_id,
            run_id=run_id,
            status=status_value,
            stage=stage,
            created_utc=str(meta.get("created_utc") or status_doc.get("updated_utc") or ""),
            updated_utc=str(status_doc.get("updated_utc") or ""),
            started_utc=doc.get("started_utc"),
            finished_utc=doc.get("finished_utc"),
            question=str(options.get("question") or ""),
            strategy=strategy,
            config=config_dict,
            video=VideoDetail.model_validate(video_data),
            sampling=sampling,
            frames=frames,
            answer=str(doc.get("answer") or "").strip() or None,
            raw_answer=str(doc.get("raw_answer") or ""),
            error=error,
            controller=doc.get("controller"),
            observations=list(doc.get("observations") or []),
            strategy_config=strategy_config,
            cost=doc.get("cost"),
            n_calls=int(doc.get("n_calls") or 0),
            usd=float(doc.get("usd") or 0.0),
            credits=float(doc.get("credits") or 0.0),
            wall_s=float(doc["wall_s"]) if doc.get("wall_s") is not None else None,
            video_url=f"/api/investigations/{run_id}/video" if source_path is not None else None,
        )

    def list_summaries(self, limit: int = 20) -> list[InvestigationSummary]:
        summaries: list[InvestigationSummary] = []
        for run_id in self.store.list_run_ids():
            if len(summaries) >= limit:
                break
            try:
                detail = self.get_detail(run_id)
            except NotFoundError:
                continue
            summaries.append(
                InvestigationSummary(
                    id=detail.id,
                    status=detail.status,
                    stage=detail.stage,
                    created_utc=detail.created_utc,
                    question=detail.question,
                    strategy=detail.strategy,
                    video_filename=detail.video.filename if detail.video else None,
                    duration_s=detail.video.duration_s if detail.video else None,
                    n_frames=len(detail.frames),
                    answer=detail.answer,
                    error_message=detail.error.get("message") if detail.error else None,
                    usd=detail.usd,
                    wall_s=detail.wall_s,
                )
            )
        return summaries

    def frame_file(self, run_id: str, index: int) -> Path:
        paths = self.store.paths(run_id)
        if paths is None:
            raise NotFoundError(f"investigation {run_id!r} not found")
        if index < 0:
            raise NotFoundError(f"frame {index} not found for {run_id!r}")
        path = paths.frame_image(index)
        if not path.is_file():
            raise NotFoundError(f"frame {index} not found for {run_id!r}")
        return path

    def video_file(self, run_id: str) -> Path:
        paths = self.store.paths(run_id)
        if paths is None:
            raise NotFoundError(f"investigation {run_id!r} not found")
        source = paths.source_video()
        if source is None:
            raise NotFoundError(f"video for investigation {run_id!r} not found")
        return source
