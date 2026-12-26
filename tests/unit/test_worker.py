import inspect
from typing import Any, get_args

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from prometheus_client import generate_latest
from taskiq import TaskiqState
from taskiq.abc.broker import EventHandler
from taskiq_dependencies import DependencyGraph

import worker
from core.config import settings
from modules.agent.runtime import AGENT_TOOLS
from modules.agent.schemas import AgentErrorType
from modules.agent.tasks import agent_ask_task
from modules.ai.agent.graph import UNKNOWN_TOOL
from modules.ai.agent.state import new_question
from tests.unit.test_agent_graph import ScriptedChatModel


async def _run(handler: EventHandler, state: TaskiqState) -> None:
    """Call a Taskiq event handler, awaiting it when it is async.

    Taskiq types handlers as sync-or-async, so mypy needs the check.

    Args:
        handler: Function registered with broker.on_event.
        state: State passed to the handler.
    """
    result = handler(state)
    if inspect.isawaitable(result):
        await result


async def _start_worker(mocker: Any, checkpointer: InMemorySaver) -> TaskiqState:
    """Run worker startup with every external service replaced.

    Args:
        mocker: pytest-mock fixture.
        checkpointer: Saver that create_checkpointer will return.

    Returns:
        The state filled by startup_event.
    """
    mocker.patch.object(worker, "start_metrics_server")
    mocker.patch.object(worker, "init_qdrant", new_callable=mocker.AsyncMock)
    mocker.patch.object(worker, "open_checkpoint_pool", return_value=mocker.AsyncMock())
    mocker.patch.object(worker, "create_checkpointer", return_value=checkpointer)
    mocker.patch.object(
        worker,
        "get_chat_model",
        return_value=ScriptedChatModel(replies=[AIMessage("hi")]),
    )
    state = TaskiqState()
    await _run(worker.startup_event, state)
    return state


async def test_startup_wires_graph_to_checkpointer_from_pool(mocker: Any) -> None:
    """Verifies the graph in the state saves through the pool's checkpointer."""
    checkpointer = InMemorySaver()

    state = await _start_worker(mocker, checkpointer)

    worker.create_checkpointer.assert_awaited_once_with(state.checkpoint_pool)  # type: ignore[attr-defined]
    assert state.agent_graph.checkpointer is checkpointer


async def test_startup_prepares_main_collection(mocker: Any) -> None:
    """Verifies the worker creates the production collection at startup."""
    await _start_worker(mocker, InMemorySaver())

    worker.init_qdrant.assert_awaited_once_with(settings.QDRANT_COLLECTION_NAME)  # type: ignore[attr-defined]


async def test_startup_gives_the_graph_the_tools_from_settings(mocker: Any) -> None:
    """Verifies the tools are loaded once at startup and end up in the graph."""

    @tool
    def remote() -> str:
        """Stand for a tool of the MCP server.

        Returns:
            Any text.
        """
        return "remote"

    load = mocker.patch.object(worker, "load_agent_tools", return_value=[remote])

    state = await _start_worker(mocker, InMemorySaver())

    load.assert_awaited_once_with()
    assert state.agent_graph.nodes["tools"].bound.tools_by_name == {"remote": remote}


async def test_startup_exports_agent_counters_as_zeros(mocker: Any) -> None:
    """Verifies the series exist before the first event, so Grafana sees it."""
    await _start_worker(mocker, InMemorySaver())

    exported = generate_latest().decode()
    for error_type in get_args(AgentErrorType):
        assert f'agent_errors_total{{error_type="{error_type}"}}' in exported
    for name in [*(item.name for item in AGENT_TOOLS), UNKNOWN_TOOL]:
        assert f'agent_tool_calls_total{{tool="{name}"}} ' in exported


async def test_startup_graph_remembers_conversation(mocker: Any) -> None:
    """Verifies the stored graph is the agent loop and keeps history per thread."""
    state = await _start_worker(mocker, InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}

    await state.agent_graph.ainvoke(new_question(HumanMessage("q")), config)
    saved = await state.agent_graph.aget_state(config)

    assert [m.content for m in saved.values["messages"]] == ["q", "hi"]


async def test_shutdown_closes_checkpoint_pool(mocker: Any) -> None:
    """Verifies the pool's connections are released when the worker stops."""
    state = TaskiqState()
    state.checkpoint_pool = mocker.AsyncMock()

    await _run(worker.shutdown_event, state)

    state.checkpoint_pool.close.assert_awaited_once()


async def test_agent_task_gets_graph_from_worker_state() -> None:
    """Verifies Taskiq injects the startup graph into agent_ask_task.

    Resolves dependencies the way Taskiq's receiver does, since calling the
    task directly in tests skips this step.
    """
    graph = object()
    state = TaskiqState()
    state.agent_graph = graph

    async with DependencyGraph(agent_ask_task.original_func).async_ctx({
        TaskiqState: state
    }) as ctx:
        kwargs = await ctx.resolve_kwargs()

    assert kwargs == {"graph": graph}
