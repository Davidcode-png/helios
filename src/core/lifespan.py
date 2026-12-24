"""Application startup and shutdown hooks for the Helios API."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.core.config import API_PREFIX, settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Create the run storage directory and log lifecycle facts.

    Investigation workers and the in-memory rate limiter live inside this process, so shutdown
    only needs to log; daemon worker threads exit with the process.
    """
    runs_dir = settings.data_dir / "runs"
    try:
        runs_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Storage failures surface per request as failed runs; health should still answer.
        logger.exception("could not create run storage directory %s", runs_dir)
    logger.info(
        "Helios API ready: data_dir=%s samples_dir=%s auth_store=%s live=%s api_prefix=%s",
        settings.data_dir,
        settings.samples_dir,
        settings.auth_backend,
        bool(settings.ROBOFLOW_API_KEY.strip() and settings.GEMINI_API_KEY.strip()),
        API_PREFIX,
    )
    yield
    logger.info("Helios API shutting down")
