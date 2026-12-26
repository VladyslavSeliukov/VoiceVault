from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from modules.agent import runtime
from modules.ai.agent.state import new_question
from tests.unit.test_agent_graph import ScriptedChatModel


@tool
def remote() -> str:
    """Stand for a tool of the MCP server.

    Returns:
        Any text.
    """
    return "remote"


@pytest.fixture
def saver(mocker: Any) -> InMemorySaver:
    """Replace the model, the tools and Postgres behind the graph.

    Returns:
        The checkpointer the graph will get instead of the Postgres one.
    """
    saver = InMemorySaver()
    mocker.patch.object(
        runtime,
        "get_chat_model",
        return_value=ScriptedChatModel(replies=[AIMessage("hi")]),
    )
    mocker.patch.object(runtime, "load_agent_tools", return_value=[remote])
    mocker.patch.object(runtime, "create_checkpointer", return_value=saver)
    return saver


async def test_graph_is_built_from_the_configured_parts(
    saver: InMemorySaver, mocker: Any
) -> None:
    """Verifies the agent model, the loaded tools and the pool end up in the graph."""
    pool = mocker.Mock()

    graph = await runtime.create_agent_graph(pool)

    runtime.get_chat_model.assert_called_once_with("agent")  # type: ignore[attr-defined]
    runtime.create_checkpointer.assert_awaited_once_with(pool)  # type: ignore[attr-defined]
    assert graph.nodes["tools"].bound.tools_by_name == {"remote": remote}  # type: ignore[attr-defined]
    assert graph.checkpointer is saver


@pytest.mark.usefixtures("saver")
async def test_graph_remembers_the_conversation(mocker: Any) -> None:
    """Verifies the graph answers and keeps the history of its thread."""
    graph = await runtime.create_agent_graph(mocker.Mock())
    config: Any = {"configurable": {"thread_id": "1"}}

    await graph.ainvoke(new_question(HumanMessage("q")), config)
    saved = await graph.aget_state(config)

    assert [m.content for m in saved.values["messages"]] == ["q", "hi"]
