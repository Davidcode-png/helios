"""Shared configuration singleton and API prefix."""

from __future__ import annotations

from functools import lru_cache

from src.core.settings import Settings

API_PREFIX = "/api/v1"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings instance built from the environment and ``.env``."""
    return Settings()


settings = get_settings()
