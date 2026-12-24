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

    BREVO_API_KEY: str = ""
    BREVO_SENDER_EMAIL: str = ""
    BREVO_SENDER_NAME: str = "Helios"

    DATABASE_URL: str = ""

    BACKEND_CORS_ORIGINS: str = "*"
    HELIOS_FRONTEND_URL: str = "http://localhost:5173"
    HELIOS_AUTH_TRIAL_RUNS: int = 3
    HELIOS_AUTH_MAGIC_LINK_TTL_MINUTES: int = 15
    HELIOS_AUTH_SESSION_TTL_DAYS: int = 30
    HELIOS_AUTH_MAGIC_LINKS_PER_15MIN: int = 5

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

    @property
    def auth_dir(self) -> Path:
        """Directory holding the SQLite auth database (users, sessions, magic links, trials)."""
        return self.data_dir / "auth"

    @property
    def database_url(self) -> str:
        """Postgres/Neon connection string for durable auth data; empty selects SQLite."""
        return self.DATABASE_URL.strip()

    @property
    def use_postgres(self) -> bool:
        """Whether auth storage is backed by Postgres/Neon."""
        return bool(self.database_url)

    @property
    def auth_backend(self) -> str:
        """Short backend name suitable for logs and health output (never credentials)."""
        return "postgres" if self.use_postgres else "sqlite"

    @property
    def frontend_url(self) -> str:
        """Public frontend origin used to build magic-link callback URLs."""
        return (self.HELIOS_FRONTEND_URL.strip() or "http://localhost:5173").rstrip("/")

    @property
    def magic_link_callback_url(self) -> str:
        return f"{self.frontend_url}/auth/callback"

    @property
    def trial_runs(self) -> int:
        """Free anonymous investigation prompts allowed per visitor before sign-in."""
        return max(0, self.HELIOS_AUTH_TRIAL_RUNS)

    @property
    def magic_link_ttl_minutes(self) -> int:
        return max(1, self.HELIOS_AUTH_MAGIC_LINK_TTL_MINUTES)

    @property
    def session_ttl_days(self) -> int:
        return max(1, self.HELIOS_AUTH_SESSION_TTL_DAYS)

    @property
    def magic_links_per_window(self) -> int:
        return max(1, self.HELIOS_AUTH_MAGIC_LINKS_PER_15MIN)

    @property
    def magic_link_ready(self) -> bool:
        """Whether Brevo credentials are configured for sending sign-in emails."""
        return bool(self.BREVO_API_KEY.strip() and self.BREVO_SENDER_EMAIL.strip())

    @property
    def roboflow_server_ready(self) -> bool:
        return bool(self.ROBOFLOW_API_KEY.strip())

    @property
    def gemini_server_ready(self) -> bool:
        return bool(self.GEMINI_API_KEY.strip())
