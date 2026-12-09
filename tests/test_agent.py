import json
from collections.abc import Sequence
from types import SimpleNamespace

import httpx
import pytest
from fastmcp import Client

from wikibot.agent import Agent, AgentError
from wikibot.config import Settings
from wikibot.mcp_server import create_mcp_server
from wikibot.store import EmbeddingStore


class FakeProvider:
    def __init__(self) -> None:
        self.settings = SimpleNamespace(embedding_model="test-embedding-model")
        self.embedding_calls: list[list[str]] = []
        self.chat_calls: list[list[dict[str, str]]] = []
        self.search_queries = ["Moon"]
        self.assessments = [True]
        self.answer_number = 0
        self.fail_embeddings = False
        self.fail_chat = False
        self.malformed_assessment = False
        self.assessment_response: str | None = None
        self.assessment_fence: str | None = None

    async def embed(self, inputs: str | Sequence[str]) -> list[list[float]]:
        if self.fail_embeddings:
            raise RuntimeError("embedding backend unavailable")
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        self.embedding_calls.append(texts)
        return [[1.0, 0.0] for _ in texts]

    async def chat(self, messages: Sequence[dict[str, str]], **_: object) -> object:
        self.chat_calls.append(list(messages))
        if self.fail_chat:
            raise RuntimeError("chat backend unavailable")
        system = messages[0]["content"]
        if system.startswith("Create a concise"):
            query = self.search_queries.pop(0) if len(self.search_queries) > 1 else self.search_queries[0]
            content = query
        elif system.startswith("Assess whether"):
            if self.assessment_response is not None:
                content = self.assessment_response
            elif self.malformed_assessment:
                content = "not-json"
            else:
                sufficient = self.assessments.pop(0) if len(self.assessments) > 1 else self.assessments[0]
                content = json.dumps({"sufficient": sufficient})
                if self.assessment_fence is not None:
                    content = f"```{self.assessment_fence}\n{content}\n```"
        else:
            self.answer_number += 1
            content = f"Grounded answer {self.answer_number}."
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _settings(**overrides: object) -> Settings:
    return Settings(
        embedding_model="test-embedding-model",
        max_retries=0,
        retry_base_delay_seconds=0,
        retry_max_delay_seconds=0,
        retry_jitter_seconds=0,
        **overrides,
    )


def _wikipedia_transport(*, no_results: bool = False) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.params.get("list") == "search":
            search = [] if no_results else [{"pageid": 123, "title": "Moon"}]
            return httpx.Response(200, json={"query": {"search": search}})
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [
                        {
                            "pageid": 123,
                            "title": "Moon",
                            "fullurl": "https://en.wikipedia.org/wiki/Moon",
                            "extract": "The Moon is Earth's natural satellite.",
                        }
                    ]
                }
            },
        )

    return httpx.MockTransport(handle), requests


@pytest.mark.asyncio
async def test_cache_read_through_repeat_and_follow_up_use_local_evidence(tmp_path) -> None:
    provider = FakeProvider()
    provider.search_queries = ["Moon", "Moon", "Moon"]
    provider.assessments = [True, True]
    transport, requests = _wikipedia_transport()
    store = EmbeddingStore(tmp_path / "store.json", provider)

    async with httpx.AsyncClient(transport=transport) as wikipedia_client:
        server = create_mcp_server(_settings(), store=store, wikipedia_http_client=wikipedia_client)
        async with Client(server) as mcp_client:
            agent = Agent(provider, mcp_client, max_history_turns=2)
            first = await agent.ask("Tell me about the Moon")
            repeated = await agent.ask("Tell me about the Moon")
            follow_up = await agent.ask("What are its phases?")

    assert first.startswith("Grounded answer 1.")
    assert "[Moon](https://en.wikipedia.org/wiki/Moon)" in first
    assert repeated.startswith("Grounded answer 2.")
    assert follow_up.startswith("Grounded answer 3.")
    assert len(requests) == 2  # Search and extract only for the first question.
    assert len(provider.embedding_calls) == 3  # Upsert, repeated local search, follow-up local search.
    assert len(agent.conversation_history) == 4
    query_payload = json.loads(provider.chat_calls[5][1]["content"])
    assert query_payload["recent_conversation"][-1]["role"] == "assistant"
    agent.reset()
    assert agent.conversation_history == []


@pytest.mark.asyncio
async def test_insufficient_passage_coverage_falls_back_to_wikipedia(tmp_path) -> None:
    provider = FakeProvider()
    provider.assessments = [False]
    store = EmbeddingStore(tmp_path / "store.json", provider)
    await store.upsert(title="Moon", url="https://en.wikipedia.org/wiki/Moon", content="A natural satellite.")
    transport, requests = _wikipedia_transport()

    async with httpx.AsyncClient(transport=transport) as wikipedia_client:
        server = create_mcp_server(_settings(), store=store, wikipedia_http_client=wikipedia_client)
        async with Client(server) as mcp_client:
            agent = Agent(provider, mcp_client)
            answer = await agent.ask("Tell me about the Moon")

    assert answer.startswith("Grounded answer 1.")
    assert len(requests) == 2
    assert provider.assessments == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sufficient", "fence", "expected_wikipedia_requests"),
    [(True, "json", 0), (False, "", 2)],
)
async def test_fenced_assessments_preserve_cache_decisions(
    tmp_path, sufficient: bool, fence: str, expected_wikipedia_requests: int
) -> None:
    provider = FakeProvider()
    provider.assessments = [sufficient]
    provider.assessment_fence = fence
    store = EmbeddingStore(tmp_path / "store.json", provider)
    await store.upsert(title="Moon", url="https://en.wikipedia.org/wiki/Moon", content="A natural satellite.")
    transport, requests = _wikipedia_transport()

    async with httpx.AsyncClient(transport=transport) as wikipedia_client:
        server = create_mcp_server(_settings(), store=store, wikipedia_http_client=wikipedia_client)
        async with Client(server) as mcp_client:
            agent = Agent(provider, mcp_client)
            answer = await agent.ask("Tell me about the Moon")

    assert answer.startswith("Grounded answer 1.")
    assert len(requests) == expected_wikipedia_requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "assessment_response",
    [
        "```json\n{\"sufficient\": true}\n",
        "Assessment: ```json\n{\"sufficient\": true}\n```",
        "```json\n{\"sufficient\": true}\n```\n```json\n{\"sufficient\": false}\n```",
        "```json\n{\"sufficient\": \"true\"}\n```",
    ],
)
async def test_ambiguous_fenced_assessment_outputs_fail_safely(tmp_path, assessment_response: str) -> None:
    provider = FakeProvider()
    provider.assessment_response = assessment_response
    store = EmbeddingStore(tmp_path / "store.json", provider)
    await store.upsert(title="Moon", url="https://en.wikipedia.org/wiki/Moon", content="A natural satellite.")
    transport, requests = _wikipedia_transport()

    async with httpx.AsyncClient(transport=transport) as wikipedia_client:
        server = create_mcp_server(_settings(), store=store, wikipedia_http_client=wikipedia_client)
        async with Client(server) as mcp_client:
            agent = Agent(provider, mcp_client)
            with pytest.raises(AgentError, match="evidence"):
                await agent.ask("Tell me about the Moon")

    assert requests == []
    assert provider.answer_number == 0
    assert agent.conversation_history == []


@pytest.mark.asyncio
async def test_missing_wikipedia_result_does_not_invent_or_record_answer(tmp_path) -> None:
    provider = FakeProvider()
    transport, _ = _wikipedia_transport(no_results=True)
    store = EmbeddingStore(tmp_path / "store.json", provider)

    async with httpx.AsyncClient(transport=transport) as wikipedia_client:
        server = create_mcp_server(_settings(), store=store, wikipedia_http_client=wikipedia_client)
        async with Client(server) as mcp_client:
            agent = Agent(provider, mcp_client)
            with pytest.raises(AgentError, match="Wikipedia lookup failed"):
                await agent.ask("A topic without an article")

    assert provider.answer_number == 0
    assert agent.conversation_history == []


@pytest.mark.asyncio
async def test_search_failure_is_not_treated_as_an_empty_store(tmp_path) -> None:
    provider = FakeProvider()
    store = EmbeddingStore(tmp_path / "store.json", provider)
    await store.upsert(title="Moon", url="https://en.wikipedia.org/wiki/Moon", content="A natural satellite.")
    provider.fail_embeddings = True
    transport, requests = _wikipedia_transport()

    async with httpx.AsyncClient(transport=transport) as wikipedia_client:
        server = create_mcp_server(_settings(), store=store, wikipedia_http_client=wikipedia_client)
        async with Client(server) as mcp_client:
            agent = Agent(provider, mcp_client)
            with pytest.raises(AgentError, match="Local knowledge search failed"):
                await agent.ask("Tell me about the Moon")

    assert requests == []
    assert provider.answer_number == 0


@pytest.mark.asyncio
async def test_cache_write_failure_keeps_answer_grounded_in_live_article(tmp_path) -> None:
    provider = FakeProvider()
    provider.fail_embeddings = True
    transport, requests = _wikipedia_transport()
    store = EmbeddingStore(tmp_path / "store.json", provider)

    async with httpx.AsyncClient(transport=transport) as wikipedia_client:
        server = create_mcp_server(_settings(), store=store, wikipedia_http_client=wikipedia_client)
        async with Client(server) as mcp_client:
            agent = Agent(provider, mcp_client)
            answer = await agent.ask("Tell me about the Moon")

    assert answer.startswith("Grounded answer 1.")
    assert "couldn't save this result" in answer
    assert "[Moon](https://en.wikipedia.org/wiki/Moon)" in answer
    assert len(requests) == 2


@pytest.mark.asyncio
async def test_invalid_assessment_and_provider_failures_stop_without_answer(tmp_path) -> None:
    provider = FakeProvider()
    store = EmbeddingStore(tmp_path / "store.json", provider)
    await store.upsert(title="Moon", url="https://en.wikipedia.org/wiki/Moon", content="A natural satellite.")
    transport, requests = _wikipedia_transport()

    async with httpx.AsyncClient(transport=transport) as wikipedia_client:
        server = create_mcp_server(_settings(), store=store, wikipedia_http_client=wikipedia_client)
        async with Client(server) as mcp_client:
            agent = Agent(provider, mcp_client)
            provider.malformed_assessment = True
            with pytest.raises(AgentError, match="evidence could not be assessed"):
                await agent.ask("Tell me about the Moon")
            provider.malformed_assessment = False
            provider.fail_chat = True
            with pytest.raises(AgentError, match="prepare a search"):
                await agent.ask("Tell me about the Moon")

    assert requests == []
    assert provider.answer_number == 0
    assert agent.conversation_history == []