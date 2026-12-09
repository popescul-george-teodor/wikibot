"""Interactive terminal front end for the shared Wikibot agent."""

import asyncio
from collections.abc import Callable
from typing import Any

from wikibot.agent import Agent, AgentError
from wikibot.config import Settings, load_settings
from wikibot.runtime import agent_runtime

InputFunction = Callable[[str], str]
OutputFunction = Callable[[str], Any]

_HELP = "Enter a question, /reset to clear conversation history, /help for commands, or /exit to quit."


async def interactive_loop(
    agent: Agent,
    *,
    input_func: InputFunction | None = None,
    output_func: OutputFunction | None = None,
) -> None:
    """Run the prompt loop with injectable console functions for testing."""
    read_input = input if input_func is None else input_func
    write_output = print if output_func is None else output_func
    write_output(_HELP)
    while True:
        try:
            line = read_input("You: ")
        except (EOFError, KeyboardInterrupt):
            write_output("Goodbye.")
            return

        command = line.strip()
        if not command:
            continue
        if command == "/exit":
            write_output("Goodbye.")
            return
        if command == "/help":
            write_output(_HELP)
            continue
        if command == "/reset":
            agent.reset()
            write_output("Conversation history cleared.")
            continue
        if command.startswith("/"):
            write_output("Unknown command. Use /help to see available commands.")
            continue

        try:
            write_output(await agent.ask(command))
        except KeyboardInterrupt:
            write_output("Goodbye.")
            return
        except AgentError as exc:
            write_output(str(exc))
        except Exception:
            write_output("The request failed unexpectedly. Please try again.")


async def run_cli(
    settings: Settings | None = None,
    *,
    input_func: InputFunction | None = None,
    output_func: OutputFunction | None = None,
) -> None:
    """Create all service resources and run the interactive terminal client."""
    runtime_settings = settings or load_settings()
    async with agent_runtime(runtime_settings) as services:
        agent = Agent(services.provider, services.mcp_client)
        await interactive_loop(agent, input_func=input_func, output_func=output_func)


def main() -> None:
    """Run the Wikibot interactive CLI."""
    asyncio.run(run_cli())