from pathlib import Path

import pytest

from wikibot.config import load_settings


def test_default_settings_use_openai_compatible_external_preset() -> None:
    settings = load_settings(env_file=None, environ={})

    assert settings.provider_type == "external"
    assert settings.api_base_url == "https://api.openai.com/v1"
    assert settings.api_key == "not-needed"
    assert settings.chat_model == "gpt-4o-mini"
    assert settings.embedding_model == "text-embedding-3-small"


@pytest.mark.parametrize(
    ("provider_type", "base_url", "chat_model", "embedding_model"),
    [
        ("openai", "https://api.openai.com/v1", "gpt-4o-mini", "text-embedding-3-small"),
        ("openrouter", "https://openrouter.ai/api/v1", "openai/gpt-4o-mini", "openai/text-embedding-3-small"),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.0-flash", "gemini-embedding-001"),
        ("ollama", "http://localhost:11434/v1", "llama3.2", "nomic-embed-text"),
        ("lmstudio", "http://localhost:1234/v1", "local-model", "text-embedding-nomic-embed-text-v1.5"),
    ],
)
def test_provider_presets(
    provider_type: str,
    base_url: str,
    chat_model: str,
    embedding_model: str,
) -> None:
    settings = load_settings(env_file=None, environ={"PROVIDER_TYPE": provider_type})

    assert settings.api_base_url == base_url
    assert settings.chat_model == chat_model
    assert settings.embedding_model == embedding_model


def test_local_alias_and_placeholder_key() -> None:
    settings = load_settings(env_file=None, environ={"PROVIDER_TYPE": "local"})

    assert settings.api_base_url == "http://localhost:11434/v1"
    assert settings.api_key == "ollama"


def test_environment_and_dotenv_overrides(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "PROVIDER_TYPE=ollama\nAPI_KEY=dotenv-key\nCHAT_MODEL=dotenv-model\nMAX_RETRIES=4\n",
        encoding="utf-8",
    )
    settings = load_settings(
        env_file=env_file,
        environ={
            "API_KEY": "process-key",
            "API_BASE_URL": "http://localhost:9000/v1",
            "EMBEDDING_BASE_URL": "http://localhost:9001/v1",
            "EMBEDDING_API_KEY": "embed-key",
            "EMBEDDING_BATCH_SIZE": "1",
            "EMBEDDING_STORE_PATH": str(tmp_path / "custom-store.json"),
            "WIKIPEDIA_USER_AGENT": "Wikibot test contact@example.test",
        },
    )

    assert settings.api_key == "process-key"
    assert settings.api_base_url == "http://localhost:9000/v1"
    assert settings.chat_model == "dotenv-model"
    assert settings.max_retries == 4
    assert settings.embedding_base_url == "http://localhost:9001/v1"
    assert settings.embedding_api_key == "embed-key"
    assert settings.embedding_batch_size == 1
    assert settings.embedding_store_path == tmp_path / "custom-store.json"
    assert settings.wikipedia_user_agent == "Wikibot test contact@example.test"


def test_invalid_preset_fails_with_supported_values() -> None:
    with pytest.raises(ValueError, match="Unsupported PROVIDER_TYPE"):
        load_settings(env_file=None, environ={"PROVIDER_TYPE": "unknown"})


def test_discord_settings_parse_token_and_channel_allowlist() -> None:
    settings = load_settings(
        env_file=None,
        environ={
            "DISCORD_TOKEN": "  test-token  ",
            "DISCORD_ALLOWED_CHANNEL_IDS": "123, 456,123",
        },
    )

    assert settings.discord_token == "test-token"
    assert settings.discord_allowed_channel_ids == frozenset({123, 456})


def test_discord_settings_default_to_no_guild_channels_and_allow_dms() -> None:
    settings = load_settings(env_file=None, environ={})

    assert settings.discord_token is None
    assert settings.discord_allowed_channel_ids == frozenset()


@pytest.mark.parametrize("value", ["one", "1,,2", "0", "-1"])
def test_invalid_discord_channel_allowlist_fails(value: str) -> None:
    with pytest.raises(ValueError, match="DISCORD_ALLOWED_CHANNEL_IDS"):
        load_settings(env_file=None, environ={"DISCORD_ALLOWED_CHANNEL_IDS": value})