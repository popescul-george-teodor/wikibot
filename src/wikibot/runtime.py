"""Shared provider, store, and MCP lifecycle for Wikibot front ends."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from fastmcp import Client

from wikibot.config import Settings
from wikibot.mcp_server import create_mcp_server
from wikibot.providers import create_provider
from wikibot.store import EmbeddingStore


@dataclass(frozen=True)
class AgentRuntime:
    """Connected shared services required to construct agents."""

    provider: Any
    mcp_client: Client


@asynccontextmanager
async def agent_runtime(settings: Settings) -> AsyncIterator[AgentRuntime]:
    """Open one provider, store, Wikipedia client, and connected MCP client."""
    async with create_provider(settings) as provider:
        store = EmbeddingStore(settings.embedding_store_path, provider)
        async with httpx.AsyncClient(
            timeout=settings.request_timeout_seconds,
            headers={"User-Agent": settings.wikipedia_user_agent},
        ) as wikipedia_http_client:
            server = create_mcp_server(
                settings,
                store=store,
                wikipedia_http_client=wikipedia_http_client,
            )
            async with Client(server) as mcp_client:
                yield AgentRuntime(provider=provider, mcp_client=mcp_client)