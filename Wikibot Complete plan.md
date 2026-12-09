# Wikibot — Complete Architecture & Implementation Plan

## 1. Overview & Design Principles

Wikibot is a modular Python agent that answers user questions through **CLI** and **Discord** by querying a **local embeddings store first**, falling back to **live Wikipedia lookups** via an **MCP server**, and **persisting newly fetched Wikipedia knowledge** into embeddings so repeated questions are answered from local data.

It is designed around clean service boundaries, resilient network and tool execution, safe local persistence, and easy provider switching via environment variables.

Core design rules:

- **No stale training data:** Ground answers in retrieved embeddings or live Wikipedia results returned by MCP tools rather than relying on pretraining memory.

- **Read-through caching:** Check embeddings first; on a miss, query Wikipedia via MCP, store the resulting chunks and embeddings locally, and then answer.

- **Clean MCP boundaries:** Hide Wikipedia API quirks, chunking, embedding calls, and index updates behind well-typed MCP tools that return concise results or clear errors.

- **Single-provider consistency:** Drive both chat completions and embeddings through the same OpenAI-compatible provider configuration via environment variables, supporting external APIs (such as Gemini, OpenRouter, and OpenAI) and local runtimes (such as Ollama and LM Studio).

## 2. Project Structure (`uv`-Managed)

Organize the repository into clear, single-responsibility modules under `uv` (`pyproject.toml` and `uv.lock`) with `FastMCP`, `openai`, `discord.py`, `pydantic`, and `python-dotenv`:

- `pyproject.toml` & `uv.lock` — Dependencies and Python version managed with `uv`

- `.env.example` — Environment variable template for provider selection, endpoints, keys, models, and Discord token

- `src/wikibot/config.py` — Typed `pydantic` settings loaded from `.env` and defaults

- `src/wikibot/providers.py` — Unified OpenAI-compatible client factory for chat and embeddings plus shared retry/timeout helpers

- `src/wikibot/resilience.py` — Retry with exponential backoff + jitter, `asyncio.wait_for` timeouts, and JSON-schema argument validation

- `src/wikibot/store.py` — Article/section chunking, vector normalization, cosine similarity, embedding-model metadata checks, and atomic JSON/index persistence

- `src/wikibot/mcp_server.py` — `FastMCP` server exposing Wikipedia query, embedding search, and embedding update tools with structured Pydantic outputs and clear errors

- `src/wikibot/agent.py` — Core async agent loop enforcing the embeddings-first -> Wikipedia -> store-embeddings workflow and grounded responses

- `src/wikibot/cli.py` — Interactive async CLI (`ask`, `/reset`, `/help`, `/exit`)

- `src/wikibot/discord_bot.py` — `discord.py` bot client forwarding messages to the shared agent core

- `src/wikibot/main.py` — Entry point selecting CLI or Discord mode and wiring lifecycle/cleanup

- `tests/` — Unit and integration tests covering provider switching, chunking/embedding store updates, MCP tools, and agent fallback behavior

## 3. Provider & Configuration Layer

Use one consistent OpenAI-compatible configuration layer (`config.py` + `providers.py`) so switching between cloud APIs and local servers requires only environment variable changes:

- **Shared provider settings:** `PROVIDER_TYPE` (`external` or `local`, or preset name), `API_BASE_URL`, `API_KEY` (defaulting to a placeholder string when a local server does not require authentication), `CHAT_MODEL`, and `EMBEDDING_MODEL`

- **Optional fine-grained overrides:** Allow dedicated overrides (such as `EMBEDDING_BASE_URL` or `EMBEDDING_API_KEY`) only when a chosen backend exposes a distinct route or key, while defaulting both chat and embeddings to the exact same provider and endpoint

- **Verified provider matrix:** Test and confirm both **External APIs** (Gemini, OpenRouter, OpenAI) and **Local AI** (Ollama, LM Studio) for both chat completions and `embeddings.create` calls, including handling batch vs. single-item embedding requests gracefully

- **Resilience defaults:** Configure request timeouts, bounded retries with exponential backoff and jitter for transient network/rate-limit errors (`429`, `500`, `502`, `503`, `504`, connection/timeout errors), and immediate failure on permanent errors (such as invalid arguments or `4xx` auth/bad-request errors)

## 4. MCP Server Design (`FastMCP`)

Implement the MCP server with `FastMCP` so the agent interacts through clean, strongly typed tool contracts (`Pydantic` input/output models) rather than raw HTTP/API details:

| **Tool Name**       | **Purpose**                                                            | **Inputs**                                                         | **Behavior & Return / Error Contract**                                                                                                                                                                                                                                                       |
| ------------------- | ---------------------------------------------------------------------- | ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `search_embeddings` | Look up relevant stored Wikipedia chunks before hitting live Wikipedia | `query: str`, `top_k: int = 4`, `min_score: float = 0.2`           | Embeds `query` using the active embedding provider, computes similarity against stored chunks (verifying embedding model compatibility), and returns matching passages with title, source URL/title, and score; returns an empty list or clear error if uninitialized/mismatched<br><br><br> |
| `fetch_wikipedia`   | Query live Wikipedia for a topic or search query                       | `query: str`, `sentences: int = 8` (or section/summary extraction) | Calls Wikipedia's API with a proper `User-Agent`, timeout, and retry; returns clean normalized article title, summary/extract, and URL, or a concise `ToolError` if not found or unreachable<br><br><br>                                                                                     |
| `upsert_embeddings` | Add or update chunks and embeddings from fetched Wikipedia content     | `title: str`, `url: str`, `content: str`                           | Chunks `content` with overlap, computes normalized embeddings via the shared provider, deduplicates/updates existing entries for that source/chunk, atomically saves the store, and returns a concise confirmation (`chunks_added`, `total_chunks`)<br><br><br>                              |

Keep tool responses concise and structured so the LLM context stays clean and errors remain actionable.

## 5. Agent Workflow & Interfaces

### Agent Execution Flow

1. **Receive query** from either CLI or Discord and append to the conversation history (with history trimming/summarization if conversations grow long).

2. **Check embeddings first:** Call `search_embeddings` for the user's question.

3. **Evaluate coverage:**

   - If relevant local chunks are returned, synthesize an answer grounded in those chunks and cite the Wikipedia article/source.

   - If nothing relevant is found (or coverage is insufficient), call `fetch_wikipedia` with a clean search query.

4. **Update local knowledge:** When `fetch_wikipedia` succeeds, call `upsert_embeddings` so future questions on the same or related topics hit local embeddings directly.

5. **Handle failures cleanly:** If Wikipedia or embeddings fail transiently, retry with backoff/timeout; if a lookup fails or returns no results, state clearly what could not be retrieved rather than inventing facts from stale model memory.

### CLI & Discord Interfaces

- **Shared Agent Core:** Keep `wikibot/agent.py` completely independent of Discord or terminal `input()` so both front-ends share identical tool execution, validation, and error handling.

- **CLI (`wikibot/cli.py`):** Async terminal loop supporting normal prompts, `/reset` to clear conversation state, and clean handling of connection/API/keyboard interrupts.

- **Discord (`wikibot/discord_bot.py`):** `discord.py` bot listening to configured channels or DMs (ignoring its own bot messages), showing typing indicators during tool/LLM calls, splitting responses that exceed Discord's message length limit, and catching per-message errors so one failed query never crashes the bot.

## 6. Phased Implementation & Verification Plan

1. **Bootstrap & Provider Layer:** Initialize the `uv` project, add dependencies (`fastmcp`, `openai`, `discord.py`, `pydantic`, `python-dotenv`), and implement `config.py`, `providers.py`, and `resilience.py`. Verify chat and embedding calls against one external provider and one local provider.

2. **Embeddings Store:** Implement chunking, vector normalization, cosine search, embedding-model metadata validation, and atomic file writes in `store.py`. Test add, search, duplicate/update handling, and model-mismatch detection.

3. **Wikipedia + Embeddings MCP Server:** Build `mcp_server.py` with `search_embeddings`, `fetch_wikipedia`, and `upsert_embeddings`. Test each tool directly (via `FastMCP` client or MCP Inspector) for normal hits, misses, and error cases.

4. **Agent & CLI:** Implement `agent.py` and `cli.py`. Verify end-to-end that a first question queries Wikipedia and populates embeddings, while a repeat or follow-up question retrieves from embeddings without needing another Wikipedia fetch.

5. **Discord Bot & End-to-End Testing:** Add `discord_bot.py` and `main.py`, test across both external and local OpenAI-compatible providers, and run automated tests for chunking, retries/timeouts, schema validation, and cache read-through behavior.
