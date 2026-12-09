from collections.abc import Sequence
from types import SimpleNamespace

import httpx
import pytest
from fastmcp import Client

from wikibot import mcp_server as mcp_server_module
from wikibot.config import Settings
from wikibot.mcp_server import create_mcp_server
from wikibot.store import EmbeddingStore


class FakeProvider:
    def __init__(self) -> None:
        self.settings = SimpleNamespace(embedding_model="test-embedding-model")
        self.calls: list[list[str]] = []

    async def embed(self, inputs: str | Sequence[str]) -> list[list[float]]:
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        self.calls.append(texts)
        return [[1.0, 0.0] for _ in texts]


def _settings(**overrides: object) -> Settings:
    return Settings(
        embedding_model="test-embedding-model",
        max_retries=1,
        retry_base_delay_seconds=0,
        retry_max_delay_seconds=0,
        retry_jitter_seconds=0,
        **overrides,
    )


@pytest.mark.asyncio
async def test_embedding_tools_search_empty_upsert_update_and_search(tmp_path) -> None:
    provider = FakeProvider()
    store = EmbeddingStore(tmp_path / "store.json", provider)
    client_transport = httpx.MockTransport(lambda request: httpx.Response(500))
    async with httpx.AsyncClient(transport=client_transport) as wikipedia_client:
        server = create_mcp_server(_settings(), store=store, wikipedia_http_client=wikipedia_client)
        async with Client(server) as client:
            empty = await client.call_tool("search_embeddings", {"query": "Moon"})
            assert empty.structured_content == {"results": []}
            assert provider.calls == []

            added = await client.call_tool(
                "upsert_embeddings",
                {"title": "Moon", "url": "https://en.wikipedia.org/wiki/Moon", "content": "Natural satellite."},
            )
            assert added.structured_content == {"chunks_added": 1, "total_chunks": 1}
            found = await client.call_tool("search_embeddings", {"query": "Moon"})
            assert found.structured_content["results"][0]["title"] == "Moon"
            assert found.structured_content["results"][0]["text"] == "Natural satellite."

            unchanged = await client.call_tool(
                "upsert_embeddings",
                {"title": "Moon", "url": "https://en.wikipedia.org/wiki/Moon", "content": "Natural satellite."},
            )
            assert unchanged.structured_content["chunks_added"] == 0
            updated = await client.call_tool(
                "upsert_embeddings",
                {"title": "Moon", "url": "https://en.wikipedia.org/wiki/Moon", "content": "Earth's satellite."},
            )
            assert updated.structured_content["chunks_added"] == 1
            assert updated.structured_content["total_chunks"] == 1


@pytest.mark.asyncio
async def test_fetch_wikipedia_searches_then_returns_plain_text_article() -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.params.get("list") == "search":
            return httpx.Response(200, json={"query": {"search": [{"pageid": 123, "title": "Moon"}]}})
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [
                        {
                            "pageid": 123,
                            "title": "Moon",
                            "fullurl": "https://en.wikipedia.org/wiki/Moon",
                            "extract": "Earth's natural satellite.",
                        }
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wikipedia_client:
        server = create_mcp_server(_settings(wikipedia_user_agent="Wikibot test contact@example.test"),
                                   store=EmbeddingStore("unused.json", FakeProvider()),
                                   wikipedia_http_client=wikipedia_client)
        async with Client(server) as client:
            result = await client.call_tool("fetch_wikipedia", {"query": "Moon", "sentences": 3})

    assert result.structured_content == {
        "title": "Moon",
        "summary": "Earth's natural satellite.",
        "url": "https://en.wikipedia.org/wiki/Moon",
    }
    assert len(requests) == 2
    assert all(request.headers["user-agent"] == "Wikibot test contact@example.test" for request in requests)
    assert requests[0].url.params["srsearch"] == "Moon"
    assert requests[1].url.params["exsentences"] == "3"
    assert requests[1].url.params["explaintext"] == "1"


@pytest.mark.asyncio
async def test_fetch_wikipedia_retries_transient_status_and_reports_no_results() -> None:
    attempts = 0

    def transient_then_empty(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"query": {"search": []}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transient_then_empty)) as wikipedia_client:
        server = create_mcp_server(
            _settings(),
            store=EmbeddingStore("unused.json", FakeProvider()),
            wikipedia_http_client=wikipedia_client,
        )
        async with Client(server) as client:
            result = await client.call_tool("fetch_wikipedia", {"query": "Unknown topic"}, raise_on_error=False)

    assert result.is_error
    assert "No Wikipedia results" in result.content[0].text
    assert attempts == 2


@pytest.mark.asyncio
async def test_fetch_wikipedia_does_not_retry_permanent_http_error() -> None:
    attempts = 0

    def bad_request(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400)

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_request)) as wikipedia_client:
        server = create_mcp_server(
            _settings(),
            store=EmbeddingStore("unused.json", FakeProvider()),
            wikipedia_http_client=wikipedia_client,
        )
        async with Client(server) as client:
            result = await client.call_tool("fetch_wikipedia", {"query": "Moon"}, raise_on_error=False)

    assert result.is_error
    assert "HTTP 400" in result.content[0].text
    assert attempts == 1


@pytest.mark.asyncio
async def test_store_errors_are_reported_without_exposing_provider_details(tmp_path) -> None:
    class BrokenProvider(FakeProvider):
        async def embed(self, inputs: str | Sequence[str]) -> list[list[float]]:
            raise RuntimeError("credential=secret-value")

    store = EmbeddingStore(tmp_path / "store.json", BrokenProvider())
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(500))) as wikipedia_client:
        server = create_mcp_server(_settings(), store=store, wikipedia_http_client=wikipedia_client)
        async with Client(server) as client:
            result = await client.call_tool(
                "upsert_embeddings",
                {"title": "Moon", "url": "https://en.wikipedia.org/wiki/Moon", "content": "Text"},
                raise_on_error=False,
            )

    assert result.is_error
    assert "secret-value" not in result.content[0].text


@pytest.mark.asyncio
async def test_mcp_input_validation_rejects_blank_query_and_invalid_sentence_count() -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"query": {"search": []}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wikipedia_client:
        server = create_mcp_server(
            _settings(),
            store=EmbeddingStore("unused.json", FakeProvider()),
            wikipedia_http_client=wikipedia_client,
        )
        async with Client(server) as client:
            blank_query = await client.call_tool(
                "fetch_wikipedia", {"query": "   "}, raise_on_error=False
            )
            too_many_sentences = await client.call_tool(
                "fetch_wikipedia", {"query": "Moon", "sentences": 21}, raise_on_error=False
            )

    assert blank_query.is_error
    assert "non-whitespace" in blank_query.content[0].text
    assert too_many_sentences.is_error
    assert requests == []


@pytest.mark.asyncio
async def test_stdio_server_closes_owned_resources(monkeypatch, tmp_path) -> None:
    class ManagedResource:
        def __init__(self) -> None:
            self.closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback) -> None:
            self.closed = True

    provider = ManagedResource()
    wikipedia_client = ManagedResource()
    observed: dict[str, object] = {}

    class Server:
        async def run_async(self, *, transport: str) -> None:
            observed["transport"] = transport

    server = Server()
    monkeypatch.setattr(mcp_server_module, "create_provider", lambda settings: provider)
    monkeypatch.setattr(
        mcp_server_module,
        "EmbeddingStore",
        lambda path, configured_provider: observed.update(store_path=path) or object(),
    )
    monkeypatch.setattr(mcp_server_module.httpx, "AsyncClient", lambda **kwargs: wikipedia_client)
    monkeypatch.setattr(mcp_server_module, "create_mcp_server", lambda *args, **kwargs: server)

    store_path = tmp_path / "persistent-store.json"
    await mcp_server_module.run_stdio_server(_settings(embedding_store_path=store_path))

    assert observed == {"store_path": store_path, "transport": "stdio"}
    assert provider.closed
    assert wikipedia_client.closed