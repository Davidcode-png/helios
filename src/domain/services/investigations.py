"""Investigation service behind the FastAPI routes: uploads, jobs, history and read models.

Jobs run on daemon worker threads so an upload request returns immediately with HTTP 202 and the
client polls ``GET /api/v1/investigations/{id}``. Concurrency and per-client hourly run limits are
in-memory (single-process) guards against burning free-tier quota on a public deployment.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import threading
import time
from collections import deque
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
from src.core.config import API_PREFIX, settings
from src.core.storage import InvestigationStore, RunPaths
from src.domain.models.auth import Principal
from src.domain.models.investigation import (
    ALLOWED_VIDEO_EXTENSIONS,
    BROWSER_PLAYABLE_EXTENSIONS,
    STRATEGY_NAMES,
    RunOptions,
)
from src.domain.schemas.investigation import (
    FrameRef,
    InvestigationCreated,
    InvestigationDetail,
    InvestigationSummary,
    VideoDetail,
)
from src.domain.services import samples as samples_service
from src.domain.services.auth import AuthService
from src.domain.services.errors import (
    BusyError,
    NotFoundError,
    PayloadTooLargeError,
    RateLimitError,
    ServiceUnavailableError,
    UnsupportedMediaError,
    ValidationError,
)

logger = logging.getLogger(__name__)

UPLOAD_CHUNK_BYTES = 1024 * 1024
RATE_WINDOW_S = 3600.0
ROBOFLOW_KEY_PATTERN = re.compile(r"^[\x21-\x7e]{8,200}$")


def _scrub_secret(text: str, secret: str | None) -> str:
    """Remove a provider key from any text that could be persisted or returned."""
    if secret:
        return text.replace(secret, "***")
    return text


def _scrub_value(value: Any, secret: str | None) -> Any:
    """Recursively redact ``secret`` from strings inside a JSON-like document."""
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "***")
    if isinstance(value, dict):
        return {key: _scrub_value(item, secret) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_value(item, secret) for item in value]
    return value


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


class InvestigationService:
    """Synchronous core of the API; routes stay thin wrappers around this class."""

    def __init__(self, store: InvestigationStore | None = None, auth: AuthService | None = None):
        # Storage root and worker slots are fixed for the lifetime of the app; limits and keys
        # are read from the shared settings object at call time.
        self.store = store or InvestigationStore(settings.data_dir)
        self.auth = auth or AuthService()
        self._slots = threading.Semaphore(settings.max_concurrent)
        self._lock = threading.Lock()
        self._requests: dict[str, deque[float]] = {}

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
        """Validate request fields and return immutable options for ``meta.json``."""
        text = (question or "").strip()
        if not text:
            raise ValidationError("question must not be empty")
        if len(text) > settings.max_question_chars:
            raise ValidationError(
                f"question must be at most {settings.max_question_chars} characters"
            )
        if strategy not in STRATEGY_NAMES:
            raise ValidationError(f"strategy must be one of {list(STRATEGY_NAMES)}")
        if not 1 <= frames <= settings.max_frames:
            raise ValidationError(f"frames must be between 1 and {settings.max_frames}")
        if not 1 <= max_steps <= settings.max_steps:
            raise ValidationError(
                f"max_steps must be between 1 and {settings.max_steps}"
            )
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

    def _resolve_roboflow_key(self, principal: Principal, roboflow_key: str | None) -> str:
        """Pick the Roboflow key for this run: the user's own key, else the server trial key.

        Anonymous trial runs use the server's key. Signed-in runs must carry the caller's own key
        in ``X-Roboflow-Key``; that key is returned only in memory for the worker thread.
        """
        if principal.is_authenticated:
            cleaned = (roboflow_key or "").strip()
            if not cleaned:
                raise ValidationError(
                    "your Roboflow API key is required to run investigations while signed in"
                )
            if not ROBOFLOW_KEY_PATTERN.fullmatch(cleaned):
                raise ValidationError("your Roboflow API key does not look valid")
            return cleaned
        server_key = settings.ROBOFLOW_API_KEY.strip()
        if not server_key:
            raise ServiceUnavailableError(
                "live investigations are not configured on this server: missing ROBOFLOW_API_KEY"
            )
        return server_key

    @staticmethod
    def _require_gemini(strategy: str) -> None:
        if strategy == "agent" and not settings.GEMINI_API_KEY.strip():
            raise ServiceUnavailableError(
                "live investigations are not configured on this server: missing GEMINI_API_KEY"
            )

    def _reserve(self, client_key: str) -> _Slot:
        """Check the per-client hourly limit, claim a worker slot, and count the request."""
        now = time.monotonic()
        with self._lock:
            history = self._requests.setdefault(client_key, deque())
            while history and now - history[0] > RATE_WINDOW_S:
                history.popleft()
            if len(history) >= settings.runs_per_hour:
                raise RateLimitError(
                    f"rate limit reached: at most {settings.runs_per_hour} investigations "
                    "per hour; try again later"
                )
            if not self._slots.acquire(blocking=False):
                raise BusyError(
                    "the investigation worker is busy; retry in a few seconds"
                )
            history.append(now)
        return _Slot(self._slots.release)

    # ------------------------------------------------------------- creation

    def _base_meta(
        self,
        run_id: str,
        options: RunOptions,
        *,
        owner_key: str,
        source: str,
        filename: str,
        sample_id: str | None,
        suffix: str,
    ) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "owner": owner_key,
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
        principal: Principal,
        roboflow_key: str | None,
        upload: BinaryIO,
        filename: str,
        options: RunOptions,
    ) -> InvestigationCreated:
        """Store an uploaded video, validate it, and queue the investigation job.

        Anonymous visitors spend one free prompt; signed-in users must supply their own Roboflow
        key, which is handed to the worker thread in memory and never written under the run.
        """
        display_name = Path((filename or "").replace("\\", "/")).name.strip()
        suffix = Path(display_name).suffix.lower()
        if suffix not in ALLOWED_VIDEO_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            raise UnsupportedMediaError(
                f"unsupported video file type {suffix or '(none)'}; allowed: {allowed}"
            )
        if not display_name:
            display_name = f"upload{suffix}"
        effective_key = self._resolve_roboflow_key(principal, roboflow_key)
        self._require_gemini(options.strategy)
        if not principal.is_authenticated:
            self.auth.require_trial(principal.trial_key)
        slot = self._reserve(client_key)
        paths: RunPaths | None = None
        try:
            run_id = self.store.new_run_id(options.strategy)
            paths = self.store.create_run(
                self._base_meta(
                    run_id,
                    options,
                    owner_key=principal.owner_key,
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
                    f"video exceeds the {settings.max_upload_mb:g} MB upload limit"
                )
            if size == 0:
                raise ValidationError("uploaded video is empty")
            probed = probe_video(source_path)
            if not probed or not probed.get("duration_s"):
                raise ValidationError(
                    "could not read a video stream from the uploaded file; is it a valid video?"
                )
            duration = float(probed["duration_s"])
            if duration > settings.max_video_seconds:
                raise ValidationError(
                    f"video is {duration:.1f} s long; the limit is {settings.max_video_seconds:g} s"
                )
            meta = self.store.read_meta(paths)
            meta["video"].update({"size_bytes": size, "probe": probed})
            self.store.write_meta(paths, meta)
            if not principal.is_authenticated:
                self.auth.consume_trial(principal.trial_key)
        except BaseException:
            slot.release()
            if paths is not None:
                self.store.delete_run(paths)
            raise
        self._start_job(slot, paths, source_path, effective_key)
        return InvestigationCreated(
            id=run_id,
            run_id=run_id,
            status="queued",
            status_url=f"{API_PREFIX}/investigations/{run_id}",
        )

    def _copy_upload(self, upload: BinaryIO, target: Path) -> tuple[int, bool]:
        limit = settings.max_upload_bytes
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
        self,
        *,
        client_key: str,
        principal: Principal,
        roboflow_key: str | None,
        sample_id: str,
        options: RunOptions,
    ) -> InvestigationCreated:
        """Copy a bundled sample clip into a run directory and queue the investigation job."""
        entry = samples_service.get_sample_entry(sample_id)
        sample_path = samples_service.sample_file(sample_id, "video")
        effective_key = self._resolve_roboflow_key(principal, roboflow_key)
        self._require_gemini(options.strategy)
        if not principal.is_authenticated:
            self.auth.require_trial(principal.trial_key)
        slot = self._reserve(client_key)
        paths: RunPaths | None = None
        try:
            run_id = self.store.new_run_id(options.strategy)
            suffix = sample_path.suffix.lower() or ".mp4"
            paths = self.store.create_run(
                self._base_meta(
                    run_id,
                    options,
                    owner_key=principal.owner_key,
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
            if not principal.is_authenticated:
                self.auth.consume_trial(principal.trial_key)
        except BaseException:
            slot.release()
            if paths is not None:
                self.store.delete_run(paths)
            raise
        self._start_job(slot, paths, source_path, effective_key)
        return InvestigationCreated(
            id=run_id,
            run_id=run_id,
            status="queued",
            status_url=f"{API_PREFIX}/investigations/{run_id}",
        )

    # ---------------------------------------------------------------- jobs

    def _start_job(
        self, slot: _Slot, paths: RunPaths, source_path: Path, roboflow_key: str
    ) -> None:
        thread = threading.Thread(
            target=self._run_job,
            args=(slot, paths, source_path, roboflow_key),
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

    def _run_job(
        self, slot: _Slot, paths: RunPaths, source_path: Path, roboflow_key: str
    ) -> None:
        try:
            self._execute(paths, source_path, roboflow_key)
        except Exception as exc:
            logger.error(
                "investigation %s failed unexpectedly: %s",
                paths.run_id,
                _scrub_secret(f"{type(exc).__name__}: {exc}", roboflow_key),
            )
            error = {
                "type": type(exc).__name__,
                "status_code": None,
                "message": _scrub_secret(str(exc), roboflow_key)[:300] or type(exc).__name__,
            }
            try:
                sampling = self.store.read_status(paths).get("sampling")
                self._mark_failed(
                    paths,
                    error,
                    meta=self.store.read_meta(paths),
                    sampling=sampling,
                    secret=roboflow_key,
                )
            except Exception:
                logger.exception("could not record failure for %s", paths.run_id)
        finally:
            slot.release()

    def _execute(self, paths: RunPaths, source_path: Path, roboflow_key: str) -> None:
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
                max_side=settings.max_side,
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
        ledger = CostLedger(settings.ledger_path)
        case_id = f"video_{Path(meta['video']['filename']).stem}"[:64] or "video"
        shared = {
            "question": options["question"],
            "timestamps_s": sampling["timestamps_s"],
            "ledger": ledger,
            "run_id": run_id,
            "model_id": settings.vlm_model,
            "max_new_tokens": settings.max_new_tokens,
            "case_id": case_id,
        }
        try:
            with RoboflowClient(api_key=roboflow_key, model_id=settings.vlm_model) as client:
                if options["strategy"] == "agent":
                    with GeminiClient(model=settings.controller_model) as gemini:
                        agent = AgentController(
                            gemini,
                            model=settings.controller_model,
                            max_steps=options["max_steps"],
                            max_output_tokens=settings.controller_max_output_tokens,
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
                secret=roboflow_key,
            )
            return
        doc = _scrub_value(
            {
                **result,
                "video": self._video_dict(meta, sampling),
                "sampling": self._clean_sampling(sampling),
                "finished_utc": utc_now_iso(),
            },
            roboflow_key,
        )
        status = "failed" if result.get("error") else "done"
        self.store.save_result(paths, doc)
        self.store.update_status(
            paths,
            status=status,
            stage=status,
            error=_scrub_value(result.get("error"), roboflow_key),
        )

    def _mark_failed(
        self,
        paths: RunPaths,
        error: dict[str, Any],
        *,
        meta: dict[str, Any],
        sampling: dict[str, Any] | None,
        secret: str | None = None,
    ) -> None:
        options = meta.get("options") or {}
        now = utc_now_iso()
        error = _scrub_value(error, secret)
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
    def _video_dict(
        meta: dict[str, Any], sampling: dict[str, Any] | None
    ) -> dict[str, Any]:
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

    def _owned_run(self, run_id: str, owner_key: str) -> tuple[RunPaths, dict[str, Any]]:
        """Return run paths + metadata only when the caller owns the run.

        Runs owned by someone else are reported as missing (404) so their existence is not leaked.
        Legacy runs without an ``owner`` field belong to nobody and stay hidden.
        """
        paths = self.store.paths(run_id)
        if paths is None:
            raise NotFoundError(f"investigation {run_id!r} not found")
        meta = self.store.read_meta(paths)
        if meta.get("owner") != owner_key:
            raise NotFoundError(f"investigation {run_id!r} not found")
        return paths, meta

    def get_detail(self, run_id: str, *, owner_key: str) -> InvestigationDetail:
        """Merge request metadata, live status and the finished result into one response model."""
        paths, meta = self._owned_run(run_id, owner_key)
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
            _age_seconds(status_doc.get("updated_utc")) > settings.stale_after_s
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
                image_url=f"{API_PREFIX}/investigations/{run_id}/frames/{index}",
            )
            for index, timestamp in enumerate(timestamps)
        ]
        video_data = doc.get("video") or self._video_dict(meta, sampling)
        strategy = (
            options.get("strategy")
            if options.get("strategy") in STRATEGY_NAMES
            else "agent"
        )
        strategy_config = dict(doc.get("strategy_config") or {})
        config_dict = {
            "frames": options.get("frames"),
            "start_s": options.get("start_s"),
            "end_s": options.get("end_s"),
            "max_steps": options.get("max_steps"),
            "thinking_level": options.get("thinking_level"),
            "max_new_tokens": settings.max_new_tokens,
            "max_side": settings.max_side,
            "vlm_model": doc.get("model_id")
            or settings.vlm_model
            or config.ROBOFLOW_VLM_MODEL,
            "controller_model": strategy_config.get("controller_model"),
        }
        source_path = paths.source_video()
        return InvestigationDetail(
            id=run_id,
            run_id=run_id,
            status=status_value,
            stage=stage,
            created_utc=str(
                meta.get("created_utc") or status_doc.get("updated_utc") or ""
            ),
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
            video_url=(
                f"{API_PREFIX}/investigations/{run_id}/video"
                if source_path is not None
                else None
            ),
        )

    def list_summaries(
        self, *, owner_key: str, limit: int = 20
    ) -> list[InvestigationSummary]:
        """Return the newest runs owned by this caller as compact history rows."""
        summaries: list[InvestigationSummary] = []
        for run_id in self.store.list_run_ids():
            if len(summaries) >= limit:
                break
            try:
                detail = self.get_detail(run_id, owner_key=owner_key)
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

    def frame_file(self, run_id: str, index: int, *, owner_key: str) -> Path:
        """Return the stored JPEG of one sampled frame for its owner."""
        paths, _meta = self._owned_run(run_id, owner_key)
        if index < 0:
            raise NotFoundError(f"frame {index} not found for {run_id!r}")
        path = paths.frame_image(index)
        if not path.is_file():
            raise NotFoundError(f"frame {index} not found for {run_id!r}")
        return path

    def video_file(self, run_id: str, *, owner_key: str) -> Path:
        """Return the stored source video of a run for its owner."""
        paths, _meta = self._owned_run(run_id, owner_key)
        source = paths.source_video()
        if source is None:
            raise NotFoundError(f"video for investigation {run_id!r} not found")
        return source
