"""Service-layer exceptions mapped to HTTP responses by the API error handler."""

from __future__ import annotations


class ServiceError(RuntimeError):
    """Base error mapped to an HTTP response by the app's exception handler."""

    status_code = 500

    def __init__(self, message: str, *, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.headers = headers or {}


class ValidationError(ServiceError):
    """Request values failed business validation."""

    status_code = 422


class NotFoundError(ServiceError):
    """The requested sample, run, frame or video does not exist."""

    status_code = 404


class UnsupportedMediaError(ServiceError):
    """The uploaded file extension is not an allowed video format."""

    status_code = 415


class PayloadTooLargeError(ServiceError):
    """The upload exceeds the configured size cap."""

    status_code = 413


class RateLimitError(ServiceError):
    """The client used its hourly investigation allowance."""

    status_code = 429

    def __init__(self, message: str):
        super().__init__(message, headers={"Retry-After": "60"})


class BusyError(ServiceError):
    """Every investigation worker slot is currently occupied."""

    status_code = 503

    def __init__(self, message: str):
        super().__init__(message, headers={"Retry-After": "5"})


class ServiceUnavailableError(ServiceError):
    """Provider keys or bundled media needed for live runs are missing."""

    status_code = 503


class UnauthorizedError(ServiceError):
    """The session token is missing, malformed or expired, or a magic link is invalid."""

    status_code = 401

    def __init__(self, message: str):
        super().__init__(message, headers={"WWW-Authenticate": "Bearer"})


class TrialExhaustedError(ServiceError):
    """An anonymous visitor used all free prompts and must sign in to continue."""

    status_code = 403


__all__ = [
    "BusyError",
    "NotFoundError",
    "PayloadTooLargeError",
    "RateLimitError",
    "ServiceError",
    "ServiceUnavailableError",
    "TrialExhaustedError",
    "UnauthorizedError",
    "UnsupportedMediaError",
    "ValidationError",
]
