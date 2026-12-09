from collections.abc import Iterator

import pytest

from wikibot.agent import AgentError
from wikibot.cli import interactive_loop, run_cli
from wikibot.config import Settings


class FakeAgent:
    def __init__(self) -> None:
        self.questions: list[str] = []
        self.history = ["existing"]
        self.fail = False
        self.interrupt = False

    async def ask(self, question: str) -> str:
        self.questions.append(question)
        if self.interrupt:
            raise KeyboardInterrupt
        if self.fail:
            raise AgentError("Lookup failed safely.")
        return f"Answer: {question}"

    def reset(self) -> None:
        self.history.clear()


def _input_lines(lines: Iterator[str]):
    def read(_: str) -> str:
        return next(lines)

    return read


@pytest.mark.asyncio
async def test_cli_commands_questions_errors_and_exit() -> None:
    agent = FakeAgent()
    agent.fail = True
    outputs: list[str] = []
    inputs = iter(["/help", "/unknown", "Question", "/reset", "/exit"])

    await interactive_loop(agent, input_func=_input_lines(inputs), output_func=outputs.append)

    assert agent.questions == ["Question"]
    assert agent.history == []
    assert any("/reset" in output for output in outputs)
    assert "Unknown command. Use /help to see available commands." in outputs
    assert "Lookup failed safely." in outputs
    assert outputs[-1] == "Goodbye."


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [EOFError, KeyboardInterrupt])
async def test_cli_handles_eof_and_keyboard_interrupt(interrupt: type[BaseException]) -> None:
    agent = FakeAgent()
    outputs: list[str] = []

    def read(_: str) -> str:
        raise interrupt

    await interactive_loop(agent, input_func=read, output_func=outputs.append)

    assert outputs[-1] == "Goodbye."


@pytest.mark.asyncio
async def test_cli_handles_keyboard_interrupt_during_agent_request() -> None:
    agent = FakeAgent()
    agent.interrupt = True
    outputs: list[str] = []

    await interactive_loop(agent, input_func=_input_lines(iter(["Question"])), output_func=outputs.append)

    assert agent.questions == ["Question"]
    assert outputs[-1] == "Goodbye."


@pytest.mark.asyncio
async def test_cli_starts_and_closes_service_resources_without_provider_calls(tmp_path) -> None:
    outputs: list[str] = []
    inputs = iter(["/exit"])
    settings = Settings(
        api_base_url="http://127.0.0.1:1/v1",
        api_key="test-key",
        chat_model="test-chat",
        embedding_model="test-embedding",
        embedding_store_path=tmp_path / "store.json",
    )

    await run_cli(settings, input_func=lambda _: next(inputs), output_func=outputs.append)

    assert outputs[-1] == "Goodbye."