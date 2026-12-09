# Wikibot

Wikibot is a Wikipedia-grounded assistant with OpenAI-compatible providers, a persistent local embeddings store, a Wikipedia MCP server, an interactive CLI, and an optional Discord bot.

## Setup

Install `uv`, then install the package and development dependencies:

```bash
uv sync --extra dev
cp .env.example .env
```

Alternatively, with Python 3.11 or newer and `pip`, install the locked runtime dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` includes an editable install of the project and runtime dependencies only; `pyproject.toml` and `uv.lock` remain the authoritative dependency definitions. Regenerate the export after changing dependencies with:

```bash
uv export --format requirements.txt --no-hashes --no-dev --output-file requirements.txt
```

Set `PROVIDER_TYPE` to `external`, `local`, `openai`, `openrouter`, `gemini`, `ollama`, or `lmstudio`. Presets supply a default endpoint, key placeholder, and model names; `API_BASE_URL`, `API_KEY`, `CHAT_MODEL`, and `EMBEDDING_MODEL` override those values. `PROVIDER_TYPE=local` selects the Ollama preset, while `lmstudio` selects LM Studio.

By default, chat and embeddings use the same endpoint and API key. Set `EMBEDDING_BASE_URL` and/or `EMBEDDING_API_KEY` only when the embedding backend needs a separate route or credential. For providers that accept only one embedding input per request, set `EMBEDDING_BATCH_SIZE=1`; larger values split inputs into bounded requests.

`REQUEST_TIMEOUT_SECONDS`, `MAX_RETRIES`, `RETRY_BASE_DELAY_SECONDS`, `RETRY_MAX_DELAY_SECONDS`, and `RETRY_JITTER_SECONDS` control request resilience. Retries are limited to timeouts, network errors, `429`, and transient `5xx` responses. SDK-level retries are disabled so there is one bounded retry policy.

## Provider example

```python
import asyncio

from wikibot.providers import create_provider


async def main() -> None:
    async with create_provider() as provider:
        completion = await provider.chat([{"role": "user", "content": "Hello"}])
        vectors = await provider.embed(["first text", "second text"])
        print(completion.choices[0].message.content)
        print(vectors)


asyncio.run(main())
```

## Verification

Run the deterministic mocked suite with:

```bash
uv run pytest
```

Live provider checks are opt-in. Configure `WIKIBOT_EXTERNAL_API_BASE_URL`, `WIKIBOT_EXTERNAL_API_KEY`, `WIKIBOT_EXTERNAL_CHAT_MODEL`, `WIKIBOT_EXTERNAL_EMBEDDING_MODEL`, and the corresponding `WIKIBOT_LOCAL_API_BASE_URL`, `WIKIBOT_LOCAL_CHAT_MODEL`, and `WIKIBOT_LOCAL_EMBEDDING_MODEL` values. Then run:

```bash
WIKIBOT_LIVE_TESTS=1 uv run pytest tests/test_live_providers.py
```

These checks send real chat and embedding requests and may incur provider charges. They are skipped unless explicitly enabled and both endpoint profiles are configured. The backend presets are convenience defaults; compatibility of a specific model/endpoint combination depends on that provider's OpenAI-compatible implementation.

## Embeddings store

`EmbeddingStore` chunks article text into overlapping character windows, embeds new chunks with the configured provider, normalizes vectors, and persists the index as JSON. It replaces the full set of chunks for a source URL when that source is updated, while reusing vectors for unchanged chunks.

```python
from pathlib import Path

from wikibot.providers import create_provider
from wikibot.store import EmbeddingStore


async def index_and_search() -> None:
    async with create_provider() as provider:
        store = EmbeddingStore(Path("data/embeddings.json"), provider)
        await store.upsert(
            title="Example article",
            url="https://en.wikipedia.org/wiki/Example",
            content="Article text to index.",
        )
        results = await store.search("What is the article about?", top_k=4, min_score=0.2)
        for result in results:
            print(result.title, result.url, result.score, result.text)
```

The stored embedding model and vector dimension are checked when the store is opened and when provider results are accepted; use a separate store file when changing embedding models. Chunk size and overlap are configurable with `EmbeddingStore(..., chunk_size=1000, chunk_overlap=200)`, measured in characters. Empty stores return no search results without making an embedding request. Writes use a temporary file in the same directory followed by an atomic replacement, protecting against partial files, but concurrent writes from separate store instances or processes are not coordinated; serialize those updates externally.

## Project phases

The implementation provides configuration, provider clients, resilience, a local embeddings store, a Wikipedia MCP server, a shared cache-first agent, an interactive CLI, and a Discord bot.

## Wikipedia MCP server

Start the server over stdio with:

```bash
uv run wikibot-mcp
```

Configure `WIKIPEDIA_USER_AGENT` with a descriptive client name and contact details, and optionally set `EMBEDDING_STORE_PATH` (default: `data/embeddings.json`). The server uses the configured provider and store and closes their HTTP resources when it exits. MCP clients can call:

- `search_embeddings(query, top_k=4, min_score=0.2)` to search the local index.
- `fetch_wikipedia(query, sentences=8)` to search Wikipedia and return an article title, plain-text summary, and canonical URL.
- `upsert_embeddings(title, url, content)` to replace the indexed chunks for a source URL.

Wikipedia requests use the configured user agent, provider timeout, and bounded transient retries. Tool failures are returned as concise errors; provider error details are not exposed to MCP callers.

## Agent and interactive CLI

Run the interactive assistant with:

```bash
uv run wikibot
```

The agent searches the local embeddings store, assesses whether the returned passages answer the question, and only then falls back to Wikipedia when needed. Successful live results are added to the store before the grounded answer is generated; cache-update failures are reported while preserving an answer from the live article. Answers include links to the source articles. Use `/reset` to clear conversation context, `/help` to show commands, and `/exit` to quit. Conversation context is kept in memory per CLI session and bounded to the most recent eight turns.

## Discord bot

Set `DISCORD_TOKEN` in `.env`, enable the Message Content Intent for the application in the Discord developer portal, and invite the bot with permissions to view and send messages. Start Discord mode with:

```bash
uv run wikibot discord
```

Direct and group DMs are accepted by default. Guild messages are ignored unless their channel IDs are included in the comma-separated `DISCORD_ALLOWED_CHANNEL_IDS` allowlist. Each user gets isolated conversation history within each channel; response processing and delivery are serialized for that conversation. Replayed Discord message IDs are ignored while in flight and retained in a bounded in-memory deduplication cache after processing. Replies use Discord-enforced nonces derived from each inbound message ID and response chunk, so concurrent instances of this version return the same created message instead of posting duplicates; a conflicting duplicate chunk stops further delivery. Mentions from generated responses are neutralized, and long replies are split below Discord's 2,000-character limit. The Discord client shares one provider, local store, Wikipedia client, and MCP connection with all conversations in the process.

Discord startup takes nonblocking OS locks for both the bot token (stored under a user-specific temporary directory using only a SHA-256 token digest) and the configured embeddings store; lock files are intentionally left in place after shutdown. These guards prevent updated local instances from sharing a token or store, but do not coordinate across hosts or different user runtime directories. Discord-enforced nonce deduplication is time-limited, and older deployments do not use it, so stop older bot instances before retrying. A delivery failure is not followed by a fallback reply or automatic retry because Discord may already have accepted part of the response; send a new message to retry.