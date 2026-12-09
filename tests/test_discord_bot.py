import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from itertools import count
from types import SimpleNamespace

import discord
import pytest

from wikibot.agent import AgentError
from wikibot.config import Settings
from wikibot import discord_bot
from wikibot.discord_bot import DiscordBot, split_discord_message

_MESSAGE_IDS = count(1)


class FakeAgent:
    def __init__(self, response: str = "Answer") -> None:
        self.response = response
        self.questions: list[str] = []
        self.error: Exception | None = None
        self.started: asyncio.Event | None = None
        self.release: asyncio.Event | None = None

    async def ask(self, question: str) -> str:
        self.questions.append(question)
        if self.started is not None:
            self.started.set()
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error
        return self.response


class FakeDiscordHTTP:
    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.fail_on_call = fail_on_call
        self.requests: list[tuple[object, dict[str, object]]] = []
        self.messages: dict[int, list[tuple[str, dict[str, object]]]] = {}
        self._responses: dict[tuple[int, str], dict[str, object]] = {}
        self._lock = asyncio.Lock()

    async def request(self, route, *, json: dict[str, object]) -> dict[str, object]:
        payload = dict(json)
        self.requests.append((route, payload))
        if self.fail_on_call == len(self.requests):
            raise RuntimeError("Discord send failed")
        channel_id = route.channel_id
        key = (channel_id, str(payload["nonce"]))
        async with self._lock:
            existing = self._responses.get(key)
            if existing is not None and payload["enforce_nonce"] is True:
                return dict(existing)
            response = {"id": str(len(self.requests)), "content": payload["content"]}
            if payload["enforce_nonce"] is True:
                self._responses[key] = response
            self.messages.setdefault(channel_id, []).append(
                (str(payload["content"]), {"allowed_mentions": discord.AllowedMentions.none()})
            )
            return dict(response)


class FakeChannel:
    def __init__(
        self,
        channel_id: int,
        *,
        guild: object | None = None,
        http: FakeDiscordHTTP | None = None,
    ) -> None:
        self.id = channel_id
        self.guild = guild
        self._state = SimpleNamespace(http=http or FakeDiscordHTTP())
        self.typing_count = 0

    @property
    def messages(self) -> list[tuple[str, dict[str, object]]]:
        return self._state.http.messages.setdefault(self.id, [])

    @asynccontextmanager
    async def typing(self):
        self.typing_count += 1
        yield

def _message(
    channel: FakeChannel,
    *,
    user_id: int = 1,
    content: str = "Question",
    bot: bool = False,
    message_id: int | None = None,
):
    return SimpleNamespace(
        id=next(_MESSAGE_IDS) if message_id is None else message_id,
        author=SimpleNamespace(id=user_id, bot=bot),
        channel=channel,
        content=content,
        guild=channel.guild,
    )


@pytest.mark.asyncio
async def test_filters_bot_blank_and_non_allowlisted_guild_messages() -> None:
    agents: list[FakeAgent] = []

    def new_agent() -> FakeAgent:
        agent = FakeAgent()
        agents.append(agent)
        return agent

    bot = DiscordBot(Settings(discord_allowed_channel_ids=frozenset({12})), agent_factory=new_agent)
    blocked = FakeChannel(11, guild=object())
    allowed = FakeChannel(12, guild=object())

    await bot.on_message(_message(blocked, content="Should be ignored"))
    await bot.on_message(_message(allowed, bot=True))
    await bot.on_message(_message(allowed, content="   "))
    assert agents == []

    await bot.on_message(_message(allowed))
    assert agents[0].questions == ["Question"]
    assert allowed.typing_count == 1
    assert allowed.messages[0][0] == "Answer"
    await bot.close()


@pytest.mark.asyncio
async def test_direct_messages_are_allowed_and_history_isolated_by_user_and_channel() -> None:
    agents: list[FakeAgent] = []

    def new_agent() -> FakeAgent:
        agent = FakeAgent()
        agents.append(agent)
        return agent

    bot = DiscordBot(Settings(), agent_factory=new_agent)
    first_dm = FakeChannel(20)
    second_dm = FakeChannel(21)
    await bot.on_message(_message(first_dm, user_id=1, content="First"))
    await bot.on_message(_message(first_dm, user_id=2, content="Other user"))
    await bot.on_message(_message(second_dm, user_id=1, content="Other channel"))
    await bot.on_message(_message(first_dm, user_id=1, content="Follow-up"))

    assert len(agents) == 3
    assert agents[0].questions == ["First", "Follow-up"]
    assert agents[1].questions == ["Other user"]
    assert agents[2].questions == ["Other channel"]
    await bot.close()


@pytest.mark.asyncio
async def test_mentions_are_neutralized_and_unicode_response_is_split_within_limit() -> None:
    response = "@everyone <@123> " + "🙂" * 4500
    agent = FakeAgent(response)
    bot = DiscordBot(Settings(), agent_factory=lambda: agent)
    channel = FakeChannel(30)

    await bot.on_message(_message(channel))

    chunks = [content for content, _ in channel.messages]
    assert len(chunks) >= 3
    assert all(len(chunk) <= 2000 for chunk in chunks)
    assert "".join(chunks) == response.replace("@", "@\u200b")
    assert "@everyone" not in "".join(chunks)
    for _, kwargs in channel.messages:
        allowed_mentions = kwargs["allowed_mentions"]
        assert isinstance(allowed_mentions, discord.AllowedMentions)
        assert allowed_mentions.everyone is False
        assert allowed_mentions.users is False
        assert allowed_mentions.roles is False
    assert all(payload["enforce_nonce"] is True for _, payload in channel._state.http.requests)
    assert all(len(str(payload["nonce"])) <= 25 for _, payload in channel._state.http.requests)
    assert all(payload["allowed_mentions"] == {"parse": []} for _, payload in channel._state.http.requests)
    await bot.close()


@pytest.mark.asyncio
async def test_agent_errors_are_safe_and_following_requests_still_work() -> None:
    agent = FakeAgent("Recovered")
    agent.error = AgentError("Wikipedia lookup failed safely.")
    bot = DiscordBot(Settings(), agent_factory=lambda: agent)
    channel = FakeChannel(40)

    await bot.on_message(_message(channel, content="First"))
    agent.error = None
    await bot.on_message(_message(channel, content="Second"))

    assert [content for content, _ in channel.messages] == ["Wikipedia lookup failed safely.", "Recovered"]
    assert agent.questions == ["First", "Second"]
    await bot.close()


@pytest.mark.asyncio
async def test_unexpected_failure_does_not_expose_exception_details() -> None:
    agent = FakeAgent()
    agent.error = RuntimeError("credential=secret")
    bot = DiscordBot(Settings(), agent_factory=lambda: agent)
    channel = FakeChannel(50)

    await bot.on_message(_message(channel))

    assert [content for content, _ in channel.messages] == [
        "The request failed unexpectedly. Please try again."
    ]
    assert "secret" not in channel.messages[0][0]
    await bot.close()


@pytest.mark.asyncio
async def test_same_conversation_serializes_response_delivery() -> None:
    agent = FakeAgent("Answer")
    agent.started = asyncio.Event()
    agent.release = asyncio.Event()
    bot = DiscordBot(Settings(), agent_factory=lambda: agent)
    channel = FakeChannel(60)

    first = asyncio.create_task(bot.on_message(_message(channel, content="First")))
    await agent.started.wait()
    second = asyncio.create_task(bot.on_message(_message(channel, content="Second")))
    await asyncio.sleep(0)
    assert agent.questions == ["First"]
    agent.release.set()
    await asyncio.gather(first, second)

    assert agent.questions == ["First", "Second"]
    assert [content for content, _ in channel.messages] == ["Answer", "Answer"]
    await bot.close()


@pytest.mark.asyncio
async def test_duplicate_message_event_is_processed_only_once_sequentially() -> None:
    agent = FakeAgent()
    bot = DiscordBot(Settings(), agent_factory=lambda: agent)
    channel = FakeChannel(70)
    message = _message(channel, message_id=700)

    await bot.on_message(message)
    await bot.on_message(message)

    assert agent.questions == ["Question"]
    assert [content for content, _ in channel.messages] == ["Answer"]
    await bot.close()


@pytest.mark.asyncio
async def test_duplicate_message_event_is_suppressed_while_in_flight() -> None:
    agent = FakeAgent()
    agent.started = asyncio.Event()
    agent.release = asyncio.Event()
    bot = DiscordBot(Settings(), agent_factory=lambda: agent)
    channel = FakeChannel(71)
    message = _message(channel, message_id=701)

    first = asyncio.create_task(bot.on_message(message))
    await agent.started.wait()
    await bot.on_message(message)
    agent.release.set()
    await first

    assert agent.questions == ["Question"]
    assert [content for content, _ in channel.messages] == ["Answer"]
    await bot.close()


@pytest.mark.asyncio
async def test_concurrent_bot_clients_use_discord_nonce_deduplication() -> None:
    http = FakeDiscordHTTP()
    first_channel = FakeChannel(74, http=http)
    second_channel = FakeChannel(74, http=http)
    first_response = "A" * 2501
    second_response = "B" * 2501
    first_bot = DiscordBot(Settings(), agent_factory=lambda: FakeAgent(first_response))
    second_bot = DiscordBot(Settings(), agent_factory=lambda: FakeAgent(second_response))
    first_message = _message(first_channel, message_id=707)
    second_message = _message(second_channel, message_id=707)

    await asyncio.gather(first_bot.on_message(first_message), second_bot.on_message(second_message))

    delivered = "".join(content for content, _ in first_channel.messages)
    assert delivered in {first_response, second_response}
    assert len(first_channel.messages) == 2
    assert len(http.requests) == 3
    nonces = [str(payload["nonce"]) for _, payload in http.requests]
    assert len(set(nonces)) == 2
    assert sorted(Counter(nonces).values()) == [1, 2]
    assert all(payload["enforce_nonce"] is True for _, payload in http.requests)
    await first_bot.close()
    await second_bot.close()


@pytest.mark.asyncio
async def test_send_failure_after_partial_delivery_does_not_send_fallback() -> None:
    http = FakeDiscordHTTP(fail_on_call=2)
    channel = FakeChannel(75, http=http)
    bot = DiscordBot(Settings(), agent_factory=lambda: FakeAgent("A" * 2001))

    with pytest.raises(RuntimeError, match="Discord send failed"):
        await bot.on_message(_message(channel, message_id=708))

    assert [content for content, _ in channel.messages] == ["A" * 2000]
    assert len(http.requests) == 2
    await bot.close()


@pytest.mark.asyncio
async def test_distinct_messages_with_identical_questions_are_both_processed() -> None:
    agent = FakeAgent()
    bot = DiscordBot(Settings(), agent_factory=lambda: agent)
    channel = FakeChannel(72)

    await bot.on_message(_message(channel, content="Same question", message_id=702))
    await bot.on_message(_message(channel, content="Same question", message_id=703))

    assert agent.questions == ["Same question", "Same question"]
    assert [content for content, _ in channel.messages] == ["Answer", "Answer"]
    await bot.close()


@pytest.mark.asyncio
async def test_completed_message_retention_is_bounded(monkeypatch) -> None:
    monkeypatch.setattr(discord_bot, "_COMPLETED_MESSAGE_LIMIT", 2)
    agent = FakeAgent()
    bot = DiscordBot(Settings(), agent_factory=lambda: agent)
    channel = FakeChannel(73)

    for message_id in (704, 705, 706):
        await bot.on_message(_message(channel, message_id=message_id))
    await bot.on_message(_message(channel, message_id=706))
    await bot.on_message(_message(channel, message_id=704))

    assert len(bot._completed_message_ids) == 2
    assert agent.questions == ["Question"] * 4
    await bot.close()


def test_split_discord_message_handles_empty_and_invalid_limit() -> None:
    assert split_discord_message("") == []
    assert split_discord_message("abcdef", limit=2) == ["ab", "cd", "ef"]
    with pytest.raises(ValueError, match="positive integer"):
        split_discord_message("text", limit=0)