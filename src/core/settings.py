"""Typed application settings loaded from environment variables and the repo-root ``.env``."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from helios import config as helios_config

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration for the Helios API.

    Uppercase fields double as environment variable names (``HELIOS_WEB_RUNS_PER_HOUR`` etc.) so
    the deployed service can be tuned from the Render dashboard without a code change. Lowercase
    properties expose parsed paths, limits and model overrides to the services. Provider keys are
    held here only in memory and are exposed publicly as booleans through the health endpoint.
    """

    app_name: str = "Helios API"
    app_version: str = "0.1.0"
    debug: bool = False

    ROBOFLOW_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    HELIOS_ROBOFLOW_MODEL: str = ""
    HELIOS_GEMINI_MODEL: str = ""

    BACKEND_CORS_ORIGINS: str = "*"

    HELIOS_WEB_DATA_DIR: str = ""
    HELIOS_SAMPLES_DIR: str = ""
    HELIOS_LEDGER: str = ""

    HELIOS_WEB_MAX_UPLOAD_MB: float = 40.0
    HELIOS_WEB_MAX_VIDEO_SECONDS: float = 90.0
    HELIOS_WEB_MAX_FRAMES: int = 16
    HELIOS_WEB_MAX_QUESTION_CHARS: int = 500
    HELIOS_WEB_MAX_STEPS: int = 10
    HELIOS_WEB_RUNS_PER_HOUR: int = 20
    HELIOS_WEB_MAX_CONCURRENT: int = 2
    HELIOS_WEB_MAX_SIDE: int = 768
    HELIOS_WEB_STALE_AFTER_S: float = 900.0
    HELIOS_WEB_MAX_NEW_TOKENS: int = helios_config.VLM_MAX_NEW_TOKENS
    HELIOS_WEB_CONTROLLER_MAX_OUTPUT_TOKENS: int = helios_config.CONTROLLER_MAX_OUTPUT_TOKENS

    model_config = SettingsConfigDict(
        env_ignore_empty=True,
        extra="ignore",
        env_file_encoding="utf-8",
        env_file=str(REPO_ROOT / ".env"),
        populate_by_name=True,
    )

    @property
    def cors_origins(self) -> list[str]:
        """Split the comma-separated CORS setting into a list; empty means allow all."""
        origins = [
            origin.strip() for origin in self.BACKEND_CORS_ORIGINS.split(",") if origin.strip()
        ]
        return origins or ["*"]

    @property
    def data_dir(self) -> Path:
        """Run storage root; defaults to ``data/web`` under the repo."""
        if self.HELIOS_WEB_DATA_DIR.strip():
            return Path(self.HELIOS_WEB_DATA_DIR.strip())
        return helios_config.DATA_DIR / "web"

    @property
    def samples_dir(self) -> Path:
        """Directory holding ``index.json`` and bundled sample media."""
        if self.HELIOS_SAMPLES_DIR.strip():
            return Path(self.HELIOS_SAMPLES_DIR.strip())
        return helios_config.SAMPLES_DIR

    @property
    def ledger_path(self) -> Path:
        """Shared JSONL cost ledger read by the health endpoint and worker jobs."""
        if self.HELIOS_LEDGER.strip():
            return Path(self.HELIOS_LEDGER.strip())
        return helios_config.COST_LEDGER

    @property
    def vlm_model(self) -> str | None:
        """Optional Roboflow VLM override; ``None`` means the library default."""
        return self.HELIOS_ROBOFLOW_MODEL.strip() or None

    @property
    def controller_model(self) -> str | None:
        """Optional Gemini controller override; ``None`` means the library default."""
        return self.HELIOS_GEMINI_MODEL.strip() or None

    @property
    def max_upload_bytes(self) -> int:
        """Upload cap in bytes derived from the megabyte setting."""
        return int(self.HELIOS_WEB_MAX_UPLOAD_MB * 1024 * 1024)

    @property
    def max_upload_mb(self) -> float:
        return self.HELIOS_WEB_MAX_UPLOAD_MB

    @property
    def max_video_seconds(self) -> float:
        return self.HELIOS_WEB_MAX_VIDEO_SECONDS

    @property
    def max_frames(self) -> int:
        return self.HELIOS_WEB_MAX_FRAMES

    @property
    def max_question_chars(self) -> int:
        return self.HELIOS_WEB_MAX_QUESTION_CHARS

    @property
    def max_steps(self) -> int:
        return self.HELIOS_WEB_MAX_STEPS

    @property
    def runs_per_hour(self) -> int:
        return self.HELIOS_WEB_RUNS_PER_HOUR

    @property
    def max_concurrent(self) -> int:
        return self.HELIOS_WEB_MAX_CONCURRENT

    @property
    def max_side(self) -> int:
        return self.HELIOS_WEB_MAX_SIDE

    @property
    def stale_after_s(self) -> float:
        return self.HELIOS_WEB_STALE_AFTER_S

    @property
    def max_new_tokens(self) -> int:
        return self.HELIOS_WEB_MAX_NEW_TOKENS

    @property
    def controller_max_output_tokens(self) -> int:
        return self.HELIOS_WEB_CONTROLLER_MAX_OUTPUT_TOKENS
