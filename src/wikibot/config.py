"""Typed settings and presets for OpenAI-compatible providers."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field

_PLACEHOLDER_API_KEY = "not-needed"

_PRESETS: dict[str, dict[str, str]] = {
    "openai": {
        "api_base_url": "https://api.openai.com/v1",
        "api_key": _PLACEHOLDER_API_KEY,
        "chat_model": "gpt-4o-mini",
        "embedding_model": "text-embedding-3-small",
    },
    "openrouter": {
        "api_base_url": "https://openrouter.ai/api/v1",
        "api_key": _PLACEHOLDER_API_KEY,
        "chat_model": "openai/gpt-4o-mini",
        "embedding_model": "openai/text-embedding-3-small",
    },
    "gemini": {
        "api_base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key": _PLACEHOLDER_API_KEY,
        "chat_model": "gemini-2.0-flash",
        "embedding_model": "gemini-embedding-001",
    },
    "ollama": {
        "api_base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "chat_model": "llama3.2",
        "embedding_model": "nomic-embed-text",
    },
    "lmstudio": {
        "api_base_url": "http://localhost:1234/v1",
        "api_key": "lm-studio",
        "chat_model": "local-model",
        "embedding_model": "text-embedding-nomic-embed-text-v1.5",
    },
}

_PROVIDER_ALIASES = {
    "external": "openai",
    "local": "ollama",
    "lm-studio": "lmstudio",
    "lm_studio": "lmstudio",
}


class Settings(BaseModel):
    """Validated runtime settings, resolved from a provider preset and overrides."""

    model_config = ConfigDict(frozen=True)

    provider_type: str = "external"
    api_base_url: str = "https://api.openai.com/v1"
    api_key: str = _PLACEHOLDER_API_KEY
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_batch_size: int = Field(default=64, ge=1)
    embedding_store_path: Path = Path("data/embeddings.json")
    wikipedia_user_agent: str = "Wikibot/0.1 (configure WIKIPEDIA_USER_AGENT with contact details)"
    discord_token: str | None = None
    discord_allowed_channel_ids: frozenset[int] = frozenset()
    request_timeout_seconds: float = Field(default=30, gt=0)
    max_retries: int = Field(default=3, ge=0)
    retry_base_delay_seconds: float = Field(default=0.25, ge=0)
    retry_max_delay_seconds: float = Field(default=8, ge=0)
    retry_jitter_seconds: float = Field(default=0.1, ge=0)


def load_settings(
    env_file: str | Path | None = ".env",
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load settings from a dotenv file, then apply environment-variable overrides."""
    values: dict[str, Any] = {}
    if env_file is not None:
        values.update({key: value for key, value in dotenv_values(env_file).items() if value is not None})
    values.update(dict(os.environ if environ is None else environ))

    provider_type = values.get("PROVIDER_TYPE", "external").strip().lower()
    preset_name = _PROVIDER_ALIASES.get(provider_type, provider_type)
    if preset_name not in _PRESETS:
        supported = ", ".join(("external", "local", *_PRESETS.keys()))
        raise ValueError(f"Unsupported PROVIDER_TYPE {provider_type!r}; expected one of: {supported}")

    preset = _PRESETS[preset_name]
    settings_values: dict[str, Any] = {
        "provider_type": provider_type,
        "api_base_url": values.get("API_BASE_URL") or preset["api_base_url"],
        "api_key": values.get("API_KEY") or preset["api_key"],
        "chat_model": values.get("CHAT_MODEL") or preset["chat_model"],
        "embedding_model": values.get("EMBEDDING_MODEL") or preset["embedding_model"],
        "embedding_base_url": values.get("EMBEDDING_BASE_URL") or None,
        "embedding_api_key": values.get("EMBEDDING_API_KEY") or None,
        "discord_token": (values.get("DISCORD_TOKEN") or "").strip() or None,
        "discord_allowed_channel_ids": _parse_channel_allowlist(
            values.get("DISCORD_ALLOWED_CHANNEL_IDS", "")
        ),
    }
    env_fields = {
        "EMBEDDING_BATCH_SIZE": "embedding_batch_size",
        "EMBEDDING_STORE_PATH": "embedding_store_path",
        "WIKIPEDIA_USER_AGENT": "wikipedia_user_agent",
        "REQUEST_TIMEOUT_SECONDS": "request_timeout_seconds",
        "MAX_RETRIES": "max_retries",
        "RETRY_BASE_DELAY_SECONDS": "retry_base_delay_seconds",
        "RETRY_MAX_DELAY_SECONDS": "retry_max_delay_seconds",
        "RETRY_JITTER_SECONDS": "retry_jitter_seconds",
    }
    settings_values.update({field: values[name] for name, field in env_fields.items() if name in values})
    return Settings.model_validate(settings_values)


def _parse_channel_allowlist(value: str) -> frozenset[int]:
    """Parse a comma-separated list of positive Discord channel IDs."""
    if not value.strip():
        return frozenset()
    try:
        channel_ids = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise ValueError("DISCORD_ALLOWED_CHANNEL_IDS must be comma-separated positive integers") from exc
    if any(channel_id <= 0 for channel_id in channel_ids):
        raise ValueError("DISCORD_ALLOWED_CHANNEL_IDS must contain only positive integers")
    return frozenset(channel_ids)