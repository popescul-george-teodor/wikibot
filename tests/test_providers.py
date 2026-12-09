import json

import httpx
import pytest

from wikibot.config import Settings
from wikibot.providers import OpenAICompatibleProvider


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "api_base_url": "https://chat.example/v1",
        "api_key": "chat-secret",
        "chat_model": "chat-model",
        "embedding_model": "embedding-model",
        "max_retries": 1,
        "retry_base_delay_seconds": 0,
        "retry_jitter_seconds": 0,
    }
    values.update(overrides)
    return Settings.model_validate(values)


def _embedding_response(inputs: list[str]) -> dict[str, object]:
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": index, "embedding": [float(len(text)), float(index)]}
            for index, text in enumerate(inputs)
        ],
        "model": "embedding-model",
        "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)},
    }


@pytest.mark.asyncio
async def test_chat_and_batched_embeddings_use_shared_endpoint_and_key() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "id": "chat-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "chat-model",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
                    ],
                },
            )
        payload = json.loads(request.content)
        return httpx.Response(200, json=_embedding_response(payload["input"]))

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(_settings(), http_client=http_client)
    try:
        completion = await provider.chat([{"role": "user", "content": "hi"}])
        vectors = await provider.embed(["one", "two"])
    finally:
        await provider.aclose()

    assert completion.choices[0].message.content == "hello"
    assert vectors == [[3.0, 0.0], [3.0, 1.0]]
    assert len(requests) == 2
    assert {request.url.host for request in requests} == {"chat.example"}
    assert all(request.headers["authorization"] == "Bearer chat-secret" for request in requests)


@pytest.mark.asyncio
async def test_single_item_embedding_mode_makes_one_request_per_text() -> None:
    batches: list[list[str]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        batches.append(payload["input"])
        return httpx.Response(200, json=_embedding_response(payload["input"]))

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        _settings(embedding_batch_size=1),
        http_client=http_client,
    )
    try:
        vectors = await provider.embed(["first", "second", "third"])
    finally:
        await provider.aclose()

    assert vectors == [[5.0, 0.0], [6.0, 0.0], [5.0, 0.0]]
    assert batches == [["first"], ["second"], ["third"]]


@pytest.mark.asyncio
async def test_embedding_provider_overrides_endpoint_and_key() -> None:
    seen: list[tuple[str, str]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.headers["authorization"]))
        payload = json.loads(request.content)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "id": "chat-2",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "chat-model",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                    ],
                },
            )
        return httpx.Response(200, json=_embedding_response(payload["input"]))

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        _settings(embedding_base_url="https://embed.example/v1", embedding_api_key="embed-secret"),
        http_client=http_client,
    )
    try:
        await provider.chat([{"role": "user", "content": "hi"}])
        await provider.embed("text")
    finally:
        await provider.aclose()

    assert seen == [
        ("chat.example", "Bearer chat-secret"),
        ("embed.example", "Bearer embed-secret"),
    ]


@pytest.mark.asyncio
async def test_provider_retries_transient_http_failure_once() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": {"message": "try again"}})
        payload = json.loads(request.content)
        return httpx.Response(200, json=_embedding_response(payload["input"]))

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(_settings(), http_client=http_client)
    try:
        assert await provider.embed("text") == [[4.0, 0.0]]
    finally:
        await provider.aclose()

    assert calls == 2