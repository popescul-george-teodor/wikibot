from contextlib import asynccontextmanager
import os
from types import SimpleNamespace

import pytest

from wikibot.config import Settings
from wikibot import main


def test_main_keeps_cli_as_default(monkeypatch) -> None:
    settings = Settings()
    calls: list[str] = []

    async def run_cli(received: Settings) -> None:
        assert received is settings
        calls.append("cli")

    monkeypatch.setattr(main, "load_settings", lambda: settings)
    monkeypatch.setattr(main, "run_cli", run_cli)

    main.main([])

    assert calls == ["cli"]


def test_discord_mode_requires_token_before_starting_services(monkeypatch) -> None:
    settings = Settings()
    monkeypatch.setattr(main, "load_settings", lambda: settings)

    with pytest.raises(SystemExit):
        main.main(["discord"])


@pytest.mark.asyncio
async def test_run_discord_closes_bot_and_releases_process_lock_on_failure(monkeypatch, tmp_path) -> None:
    events: list[str] = []
    store_path = tmp_path / "store.json"
    settings = Settings(discord_token="test-token", embedding_store_path=store_path)
    monkeypatch.setattr(main.tempfile, "gettempdir", lambda: str(tmp_path / "runtime"))

    @asynccontextmanager
    async def fake_runtime(_: Settings):
        events.append("runtime-open")
        try:
            yield SimpleNamespace(provider=object(), mcp_client=object())
        finally:
            events.append("runtime-close")

    class FakeBot:
        def __init__(self, received_settings: Settings, *, agent_factory) -> None:
            assert received_settings is settings
            assert agent_factory() is not None

        async def start(self, token: str) -> None:
            assert token == "test-token"
            events.append("bot-start")
            raise RuntimeError("gateway disconnected")

        async def close(self) -> None:
            events.append("bot-close")

    monkeypatch.setattr(main, "agent_runtime", fake_runtime)
    monkeypatch.setattr(main, "DiscordBot", FakeBot)

    with pytest.raises(RuntimeError, match="gateway disconnected"):
        await main.run_discord(settings)

    assert events == ["runtime-open", "bot-start", "bot-close", "runtime-close"]
    with main.discord_process_lock(store_path):
        pass
    with main.discord_token_lock("test-token"):
        pass


@pytest.mark.asyncio
async def test_run_discord_rejects_another_process_using_the_store(monkeypatch, tmp_path) -> None:
    events: list[str] = []
    store_path = tmp_path / "store.json"
    settings = Settings(discord_token="test-token", embedding_store_path=store_path)

    @asynccontextmanager
    async def fake_runtime(_: Settings):
        events.append("runtime-open")
        yield SimpleNamespace(provider=object(), mcp_client=object())

    monkeypatch.setattr(main, "agent_runtime", fake_runtime)

    with main.discord_process_lock(store_path):
        with pytest.raises(RuntimeError, match="already using the embeddings store"):
            await main.run_discord(settings)

    assert events == []


@pytest.mark.asyncio
async def test_run_discord_rejects_same_token_with_a_different_store(monkeypatch, tmp_path) -> None:
    events: list[str] = []
    store_path = tmp_path / "other-store.json"
    settings = Settings(discord_token="same-token", embedding_store_path=store_path)
    monkeypatch.setattr(main.tempfile, "gettempdir", lambda: str(tmp_path / "runtime"))

    @asynccontextmanager
    async def fake_runtime(_: Settings):
        events.append("runtime-open")
        yield SimpleNamespace(provider=object(), mcp_client=object())

    monkeypatch.setattr(main, "agent_runtime", fake_runtime)

    with main.discord_token_lock("same-token"):
        with pytest.raises(RuntimeError, match="already running with this bot token"):
            await main.run_discord(settings)

    assert events == []


def test_discord_process_lock_releases_and_leaves_lock_file(tmp_path) -> None:
    store_path = tmp_path / "store.json"
    lock_path = tmp_path / "store.json.discord.lock"

    with main.discord_process_lock(store_path):
        assert lock_path.exists()
        with pytest.raises(RuntimeError, match="already using the embeddings store"):
            with main.discord_process_lock(store_path):
                pass

    assert lock_path.exists()
    with main.discord_process_lock(store_path):
        pass


def test_discord_token_lock_is_hashed_reentrant_after_release_and_token_scoped(monkeypatch, tmp_path) -> None:
    token = "sensitive-discord-token"
    monkeypatch.setattr(main.tempfile, "gettempdir", lambda: str(tmp_path))

    with main.discord_token_lock(token):
        with pytest.raises(RuntimeError, match="already running with this bot token"):
            with main.discord_token_lock(token):
                pass
        with main.discord_token_lock("another-token"):
            pass

    lock_files = list((tmp_path / f"wikibot-discord-{os.getuid()}").iterdir())
    assert len(lock_files) == 2
    assert all(token not in path.name for path in lock_files)
    with main.discord_token_lock(token):
        pass