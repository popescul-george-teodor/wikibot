"""Unified command-line entry point for terminal and Discord clients."""

import argparse
import asyncio
from collections.abc import Sequence
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Iterator

from wikibot.agent import Agent
from wikibot.cli import run_cli
from wikibot.config import Settings, load_settings
from wikibot.discord_bot import DiscordBot
from wikibot.runtime import agent_runtime


@contextmanager
def discord_process_lock(store_path: Path) -> Iterator[None]:
    """Prevent another local Discord process from using the same embeddings store."""
    resolved_store_path = store_path.resolve()
    lock_path = resolved_store_path.with_name(f"{resolved_store_path.name}.discord.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another Discord bot process is already using the embeddings store {resolved_store_path}"
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def discord_token_lock(token: str) -> Iterator[None]:
    """Prevent another local process using the same Discord bot token."""
    token_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    lock_directory = Path(tempfile.gettempdir()) / f"wikibot-discord-{os.getuid()}"
    lock_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = lock_directory / f"{token_digest}.lock"
    with lock_path.open("a+") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another Discord bot process is already running with this bot token") from exc
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


async def run_discord(settings: Settings) -> None:
    """Start the Discord client after validating credentials and shared services."""
    if not settings.discord_token:
        raise ValueError("DISCORD_TOKEN is required for Discord mode")

    with discord_token_lock(settings.discord_token), discord_process_lock(settings.embedding_store_path):
        async with agent_runtime(settings) as services:
            bot = DiscordBot(
                settings,
                agent_factory=lambda: Agent(services.provider, services.mcp_client),
            )
            try:
                await bot.start(settings.discord_token)
            finally:
                await bot.close()


def main(argv: Sequence[str] | None = None) -> None:
    """Run the interactive CLI by default or select Discord with ``discord``."""
    parser = argparse.ArgumentParser(prog="wikibot")
    parser.add_argument("mode", choices=("cli", "discord"), nargs="?", default="cli")
    args = parser.parse_args(argv)
    settings = load_settings()
    if args.mode == "discord":
        if not settings.discord_token:
            parser.error("DISCORD_TOKEN is required for Discord mode")
        asyncio.run(run_discord(settings))
    else:
        asyncio.run(run_cli(settings))