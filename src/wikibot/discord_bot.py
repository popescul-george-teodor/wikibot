"""Discord front end for the shared, grounded Wikibot agent."""

import asyncio
import hashlib
from collections import OrderedDict
from collections.abc import Callable

import discord

from wikibot.agent import Agent, AgentError
from wikibot.config import Settings

_DISCORD_MESSAGE_LIMIT = 2000
_COMPLETED_MESSAGE_LIMIT = 4096
_SAFE_FAILURE = "The request failed unexpectedly. Please try again."


class DiscordBot(discord.Client):
    """Handle Discord messages with per-user, per-channel conversation history."""

    def __init__(
        self,
        settings: Settings,
        *,
        agent_factory: Callable[[], Agent],
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self.settings = settings
        self.agent_factory = agent_factory
        self._agents: dict[tuple[int, int], Agent] = {}
        self._conversation_locks: dict[tuple[int, int], asyncio.Lock] = {}
        self._inflight_message_ids: set[int] = set()
        self._completed_message_ids: OrderedDict[int, None] = OrderedDict()

    async def on_message(self, message: discord.Message) -> None:
        """Filter incoming messages and deliver safe, serialized responses."""
        if message.author.bot or not message.content.strip():
            return
        if message.guild is not None and message.channel.id not in self.settings.discord_allowed_channel_ids:
            return
        if message.id in self._inflight_message_ids or message.id in self._completed_message_ids:
            return

        self._inflight_message_ids.add(message.id)
        try:
            key = (message.channel.id, message.author.id)
            agent = self._agents.get(key)
            if agent is None:
                agent = self.agent_factory()
                self._agents[key] = agent
            lock = self._conversation_locks.setdefault(key, asyncio.Lock())
            async with lock:
                try:
                    async with message.channel.typing():
                        response = await agent.ask(message.content.strip())
                except AgentError as exc:
                    await self._send_text(message.channel, str(exc), message.id)
                except Exception:
                    await self._send_text(message.channel, _SAFE_FAILURE, message.id)
                else:
                    await self._send_text(message.channel, response, message.id)
        finally:
            self._inflight_message_ids.remove(message.id)
            self._completed_message_ids[message.id] = None
            self._completed_message_ids.move_to_end(message.id)
            while len(self._completed_message_ids) > _COMPLETED_MESSAGE_LIMIT:
                self._completed_message_ids.popitem(last=False)

    @staticmethod
    async def _send_text(channel: discord.abc.Messageable, text: str, message_id: int) -> None:
        safe_text = text.replace("@", "@\u200b")
        for part_index, part in enumerate(split_discord_message(safe_text)):
            response = await channel._state.http.request(
                discord.http.Route("POST", "/channels/{channel_id}/messages", channel_id=channel.id),
                json={
                    "content": part,
                    "nonce": _message_part_nonce(message_id, part_index),
                    "enforce_nonce": True,
                    "allowed_mentions": {"parse": []},
                },
            )
            if response.get("content") != part:
                break


def _message_part_nonce(message_id: int, part_index: int) -> str:
    """Return a stable Discord-sized nonce for a message response chunk."""
    return hashlib.sha256(f"{message_id}:{part_index}".encode()).hexdigest()[:25]


def split_discord_message(text: str, *, limit: int = _DISCORD_MESSAGE_LIMIT) -> list[str]:
    """Split text into non-empty chunks no longer than Discord's character limit."""
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    if not text:
        return []
    return [text[index:index + limit] for index in range(0, len(text), limit)]