"""Shared retry, timeout, and JSON Schema argument-validation helpers."""

import asyncio
import random
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypeVar

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from openai import APIConnectionError, APITimeoutError

T = TypeVar("T")
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class ArgumentValidationError(ValueError):
    """Raised when tool arguments do not satisfy their JSON Schema."""


def validate_arguments(arguments: Any, schema: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an argument object against a JSON Schema and return a plain dict."""
    Draft202012Validator.check_schema(schema)
    if not isinstance(arguments, Mapping):
        raise ArgumentValidationError("Arguments must be a JSON object")
    try:
        Draft202012Validator(schema).validate(arguments)
    except ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path)
        field = f" at {location}" if location else ""
        raise ArgumentValidationError(f"Invalid arguments{field}: {exc.message}") from exc
    return dict(arguments)


def is_retryable_error(error: Exception) -> bool:
    """Return whether an exception represents a transient network/API failure."""
    if isinstance(
        error,
        (
            asyncio.TimeoutError,
            TimeoutError,
            ConnectionError,
            OSError,
            APIConnectionError,
            APITimeoutError,
            httpx.TimeoutException,
            httpx.NetworkError,
        ),
    ):
        return True
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(error, "response", None), "status_code", None)
    return status_code in _RETRYABLE_STATUS_CODES


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    timeout_seconds: float,
    base_delay_seconds: float = 0.25,
    max_delay_seconds: float = 8,
    jitter_seconds: float = 0.1,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    random_value: Callable[[], float] = random.random,
) -> T:
    """Run an async operation with a per-attempt timeout and bounded transient retries."""
    for attempt in range(max_retries + 1):
        try:
            return await asyncio.wait_for(operation(), timeout=timeout_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if attempt >= max_retries or not is_retryable_error(exc):
                raise
            delay = min(max_delay_seconds, base_delay_seconds * (2**attempt))
            delay += random_value() * jitter_seconds
            await sleep(min(max_delay_seconds, delay))
    raise RuntimeError("Retry loop ended unexpectedly")