"""Async clients for chat and embeddings on OpenAI-compatible APIs."""

from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from openai import AsyncOpenAI

from wikibot.config import Settings, load_settings
from wikibot.resilience import retry_async


class OpenAICompatibleProvider:
    """Chat and embedding operations sharing one provider configuration by default."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._http_client = http_client
        timeout = settings.request_timeout_seconds
        self.chat_client = AsyncOpenAI(
            api_key=settings.api_key,
            base_url=settings.api_base_url,
            timeout=timeout,
            max_retries=0,
            http_client=http_client,
        )

        embedding_base_url = settings.embedding_base_url or settings.api_base_url
        embedding_api_key = settings.embedding_api_key or settings.api_key
        if embedding_base_url == settings.api_base_url and embedding_api_key == settings.api_key:
            self.embedding_client = self.chat_client
        else:
            self.embedding_client = AsyncOpenAI(
                api_key=embedding_api_key,
                base_url=embedding_base_url,
                timeout=timeout,
                max_retries=0,
                http_client=http_client,
            )

    async def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        **request_options: Any,
    ) -> Any:
        """Create a chat completion using the configured chat model."""
        if not messages:
            raise ValueError("At least one chat message is required")
        model = request_options.pop("model", self.settings.chat_model)

        async def request() -> Any:
            return await self.chat_client.chat.completions.create(
                model=model,
                messages=list(messages),
                **request_options,
            )

        return await retry_async(
            request,
            max_retries=self.settings.max_retries,
            timeout_seconds=self.settings.request_timeout_seconds,
            base_delay_seconds=self.settings.retry_base_delay_seconds,
            max_delay_seconds=self.settings.retry_max_delay_seconds,
            jitter_seconds=self.settings.retry_jitter_seconds,
        )

    async def embed(self, inputs: str | Sequence[str]) -> list[list[float]]:
        """Embed text, splitting requests for providers with smaller batch limits."""
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        if not texts:
            raise ValueError("At least one embedding input is required")
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Embedding inputs must all be strings")

        vectors: list[list[float]] = []
        batch_size = self.settings.embedding_batch_size
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]

            async def request() -> Any:
                return await self.embedding_client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=batch,
                )

            response = await retry_async(
                request,
                max_retries=self.settings.max_retries,
                timeout_seconds=self.settings.request_timeout_seconds,
                base_delay_seconds=self.settings.retry_base_delay_seconds,
                max_delay_seconds=self.settings.retry_max_delay_seconds,
                jitter_seconds=self.settings.retry_jitter_seconds,
            )
            items = sorted(response.data, key=lambda item: item.index)
            if len(items) != len(batch):
                raise ValueError("Embedding provider returned an unexpected number of vectors")
            vectors.extend([list(item.embedding) for item in items])
        return vectors

    async def aclose(self) -> None:
        """Close provider HTTP resources."""
        if self._http_client is not None:
            await self._http_client.aclose()
            return
        await self.chat_client.close()
        if self.embedding_client is not self.chat_client:
            await self.embedding_client.close()

    async def __aenter__(self) -> "OpenAICompatibleProvider":
        return self

    async def __aexit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        await self.aclose()


def create_provider(
    settings: Settings | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> OpenAICompatibleProvider:
    """Build a configured provider, loading environment settings when omitted."""
    return OpenAICompatibleProvider(settings or load_settings(), http_client=http_client)