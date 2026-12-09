import asyncio

import httpx
import pytest

from wikibot.resilience import ArgumentValidationError, retry_async, validate_arguments


class StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


@pytest.mark.asyncio
async def test_retries_transient_connection_error_then_succeeds() -> None:
    calls = 0
    delays: list[float] = []

    async def operation() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ConnectionError("temporary network issue")
        return "ok"

    async def sleep(delay: float) -> None:
        delays.append(delay)

    result = await retry_async(
        operation,
        max_retries=2,
        timeout_seconds=1,
        base_delay_seconds=0.1,
        max_delay_seconds=1,
        jitter_seconds=0.05,
        sleep=sleep,
        random_value=lambda: 0.5,
    )

    assert result == "ok"
    assert calls == 3
    assert delays == [0.125, 0.225]


@pytest.mark.asyncio
async def test_retries_transient_http_status_but_not_permanent_status() -> None:
    calls = 0

    async def transient() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise StatusError(503)
        return "recovered"

    async def no_wait(_: float) -> None:
        return None

    assert await retry_async(
        transient,
        max_retries=2,
        timeout_seconds=1,
        sleep=no_wait,
        jitter_seconds=0,
    ) == "recovered"

    permanent_calls = 0

    async def permanent() -> None:
        nonlocal permanent_calls
        permanent_calls += 1
        raise StatusError(401)

    with pytest.raises(StatusError):
        await retry_async(
            permanent,
            max_retries=3,
            timeout_seconds=1,
            sleep=no_wait,
        )
    assert permanent_calls == 1


@pytest.mark.asyncio
async def test_timeout_and_cancellation_are_not_swallowed() -> None:
    async def slow() -> None:
        await asyncio.sleep(1)

    with pytest.raises(TimeoutError):
        await retry_async(slow, max_retries=0, timeout_seconds=0.01)

    async def cancelled() -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await retry_async(cancelled, max_retries=2, timeout_seconds=1)


def test_json_schema_validation_returns_validated_arguments() -> None:
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "count": {"type": "integer"}},
        "required": ["query"],
        "additionalProperties": False,
    }

    assert validate_arguments({"query": "Ada", "count": 2}, schema) == {"query": "Ada", "count": 2}
    with pytest.raises(ArgumentValidationError, match="query"):
        validate_arguments({"query": 3}, schema)
    with pytest.raises(ArgumentValidationError, match="JSON object"):
        validate_arguments(["Ada"], schema)


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("connection failed"),
        httpx.ReadTimeout("request timed out"),
    ],
)
def test_httpx_network_and_timeout_errors_are_retryable(error: Exception) -> None:
    from wikibot.resilience import is_retryable_error

    assert is_retryable_error(error)