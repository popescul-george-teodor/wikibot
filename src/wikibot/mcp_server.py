"""FastMCP tools for Wikipedia lookups and the local embeddings store."""

import asyncio
from collections.abc import Mapping
from typing import Annotated, Any

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

from wikibot.config import Settings, load_settings
from wikibot.providers import create_provider
from wikibot.resilience import retry_async
from wikibot.store import EmbeddingStore

_WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"


class Passage(BaseModel):
    """A stored passage with its source and cosine-similarity score."""

    title: str
    url: str
    text: str
    score: float


class SearchEmbeddingsOutput(BaseModel):
    results: list[Passage]


class WikipediaArticle(BaseModel):
    title: str
    summary: str
    url: str


class UpsertEmbeddingsOutput(BaseModel):
    chunks_added: int
    total_chunks: int


def _tool_error(action: str, error: Exception) -> ToolError:
    if isinstance(error, ValueError):
        detail = str(error)
    elif isinstance(error, httpx.HTTPStatusError):
        detail = f"Wikipedia returned HTTP {error.response.status_code}"
    elif isinstance(error, httpx.TimeoutException):
        detail = "request timed out"
    elif isinstance(error, httpx.RequestError):
        detail = "network request failed"
    elif hasattr(error, "status_code"):
        detail = f"provider returned HTTP {getattr(error, 'status_code')}"
    else:
        detail = f"{type(error).__name__}; check the provider and service configuration"
    return ToolError(f"{action} failed: {detail}")


def create_mcp_server(
    settings: Settings | None = None,
    *,
    store: EmbeddingStore,
    wikipedia_http_client: httpx.AsyncClient,
) -> FastMCP:
    """Create an MCP server with injectable store and Wikipedia HTTP dependencies."""
    runtime_settings = settings or load_settings()
    server = FastMCP("Wikibot")

    async def wikipedia_get(params: Mapping[str, str]) -> dict[str, Any]:
        async def request() -> dict[str, Any]:
            response = await wikipedia_http_client.get(
                _WIKIPEDIA_API_URL,
                params=params,
                headers={"User-Agent": runtime_settings.wikipedia_user_agent},
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Wikipedia returned an invalid response")
            api_error = payload.get("error")
            if isinstance(api_error, dict):
                message = api_error.get("info")
                raise ValueError(f"Wikipedia API error: {message if isinstance(message, str) else 'unknown error'}")
            return payload

        return await retry_async(
            request,
            max_retries=runtime_settings.max_retries,
            timeout_seconds=runtime_settings.request_timeout_seconds,
            base_delay_seconds=runtime_settings.retry_base_delay_seconds,
            max_delay_seconds=runtime_settings.retry_max_delay_seconds,
            jitter_seconds=runtime_settings.retry_jitter_seconds,
        )

    @server.tool
    async def search_embeddings(
        query: Annotated[str, Field(min_length=1, max_length=1000)],
        top_k: Annotated[int, Field(ge=1, le=20)] = 4,
        min_score: Annotated[float, Field(ge=-1, le=1)] = 0.2,
    ) -> SearchEmbeddingsOutput:
        """Search locally stored Wikipedia passages before a live lookup."""
        try:
            results = await store.search(query, top_k=top_k, min_score=min_score)
            return SearchEmbeddingsOutput(
                results=[
                    Passage(title=result.title, url=result.url, text=result.text, score=result.score)
                    for result in results
                ]
            )
        except Exception as exc:
            raise _tool_error("Embedding search", exc) from exc

    @server.tool
    async def fetch_wikipedia(
        query: Annotated[str, Field(min_length=1, max_length=512)],
        sentences: Annotated[int, Field(ge=1, le=20)] = 8,
    ) -> WikipediaArticle:
        """Search Wikipedia and return the selected article's plain-text extract."""
        try:
            if not query.strip():
                raise ToolError("Wikipedia query must contain non-whitespace text")
            search_payload = await wikipedia_get(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query.strip(),
                    "srlimit": "1",
                    "format": "json",
                    "formatversion": "2",
                }
            )
            search_data = search_payload.get("query")
            if not isinstance(search_data, dict):
                raise ValueError("Wikipedia returned an invalid search response")
            search_results = search_data.get("search")
            if not isinstance(search_results, list) or not search_results:
                raise ToolError("No Wikipedia results found for that query")
            first_result = search_results[0]
            if not isinstance(first_result, dict) or not isinstance(first_result.get("pageid"), int):
                raise ValueError("Wikipedia returned an invalid search result")

            article_payload = await wikipedia_get(
                {
                    "action": "query",
                    "prop": "extracts|info",
                    "pageids": str(first_result["pageid"]),
                    "explaintext": "1",
                    "exsentences": str(sentences),
                    "inprop": "url",
                    "redirects": "1",
                    "format": "json",
                    "formatversion": "2",
                }
            )
            article_data = article_payload.get("query")
            if not isinstance(article_data, dict):
                raise ValueError("Wikipedia returned an invalid article response")
            pages = article_data.get("pages")
            if isinstance(pages, dict):
                pages = list(pages.values())
            if not isinstance(pages, list) or not pages or not isinstance(pages[0], dict):
                raise ToolError("Wikipedia did not return an article for that result")
            page = pages[0]
            title, summary, url = page.get("title"), page.get("extract"), page.get("fullurl")
            if not isinstance(title, str) or not title.strip():
                raise ValueError("Wikipedia returned an article without a title")
            if not isinstance(summary, str) or not summary.strip():
                raise ToolError("Wikipedia returned an empty article extract")
            if not isinstance(url, str) or not url.startswith("https://en.wikipedia.org/"):
                raise ValueError("Wikipedia returned an invalid canonical article URL")
            return WikipediaArticle(title=title.strip(), summary=summary.strip(), url=url)
        except ToolError:
            raise
        except Exception as exc:
            raise _tool_error("Wikipedia lookup", exc) from exc

    @server.tool
    async def upsert_embeddings(
        title: Annotated[str, Field(min_length=1, max_length=500)],
        url: Annotated[str, Field(min_length=1, max_length=2048)],
        content: Annotated[str, Field(min_length=1)],
    ) -> UpsertEmbeddingsOutput:
        """Chunk and store fetched article text, replacing the source URL's prior chunks."""
        try:
            result = await store.upsert(title=title, url=url, content=content)
            return UpsertEmbeddingsOutput(chunks_added=result.chunks_added, total_chunks=result.total_chunks)
        except Exception as exc:
            raise _tool_error("Embedding update", exc) from exc

    return server


async def run_stdio_server(settings: Settings | None = None) -> None:
    """Start the stdio MCP server and close all owned network resources on exit."""
    runtime_settings = settings or load_settings()
    provider = create_provider(runtime_settings)
    async with provider:
        store = EmbeddingStore(runtime_settings.embedding_store_path, provider)
        async with httpx.AsyncClient(
            timeout=runtime_settings.request_timeout_seconds,
            headers={"User-Agent": runtime_settings.wikipedia_user_agent},
        ) as wikipedia_http_client:
            server = create_mcp_server(runtime_settings, store=store, wikipedia_http_client=wikipedia_http_client)
            await server.run_async(transport="stdio")


def main() -> None:
    """Run the stdio server as the `wikibot-mcp` command."""
    asyncio.run(run_stdio_server())