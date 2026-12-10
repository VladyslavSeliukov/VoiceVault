"""Ask the notes agent one question and print every step it takes.

Run from the host against the docker-compose services; .env holds their
in-network hostnames, so point them at localhost:

    export PYTHONPATH=src POSTGRES_HOST=localhost QDRANT_HOST=localhost
    export OLLAMA_API_BASE=http://localhost:11434/api
    uv run --env-file .env python scripts/ask_cli.py "What did I plan for the weekend?"

Set AGENT_PROVIDER=anthropic to ask Claude instead of the local model.
"""

import asyncio
import sys

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from core.config import settings
from modules.ai.agent.graph import build_agent_graph
from modules.ai.agent.state import AgentState
from modules.ai.providers import get_chat_model
from modules.ai.tools.langchain import get_note_tool, list_tags_tool, search_notes_tool

# create_note is left out: it needs the voice message's 'source' in the config.
TOOLS: list[BaseTool] = [search_notes_tool, get_note_tool, list_tags_tool]
RECURSION_LIMIT = 12
CONFIG: RunnableConfig = {
    "configurable": {"thread_id": "cli"},
    "recursion_limit": RECURSION_LIMIT,
}


def _print_message(node: str, message: BaseMessage) -> None:
    """Print one message a graph node added, in a short readable form.

    Args:
        node: Name of the node that produced the message.
        message: The message it added to the state.
    """
    if isinstance(message, AIMessage) and message.tool_calls:
        for call in message.tool_calls:
            print(f"[{node}] call {call['name']}({call['args']})")
    elif isinstance(message, ToolMessage):
        status = " (error)" if message.status == "error" else ""
        print(f"[{node}] {message.name}{status} -> {message.text[:300]!r}")
    else:
        print(f"[{node}] answer:\n{message.text}")


async def ask(question: str) -> None:
    """Run the agent graph on one question, printing each step as it happens.

    Args:
        question: The user's question about their notes.
    """
    print(f"provider: {settings.AGENT_PROVIDER}\n")
    graph = build_agent_graph(get_chat_model("agent"), TOOLS, InMemorySaver())
    start: AgentState = {"messages": [HumanMessage(question)], "rewrites": 0}

    try:
        async for update in graph.astream(start, CONFIG, stream_mode="updates"):
            for node, change in update.items():
                for message in change["messages"]:
                    _print_message(node, message)
    except GraphRecursionError:
        print(f"\nStopped: no answer within {RECURSION_LIMIT} steps.")


def main() -> None:
    """Read the question from the command line and ask it."""
    if len(sys.argv) != 2:
        sys.exit('Usage: PYTHONPATH=src python scripts/ask_cli.py "your question"')
    asyncio.run(ask(sys.argv[1]))


if __name__ == "__main__":
    main()
