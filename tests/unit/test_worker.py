import inspect
from typing import Any, get_args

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


async def _start_worker(mocker: Any) -> TaskiqState:
    """Run worker startup with every external service replaced.

    Args:
        mocker: pytest-mock fixture.

    Returns:
        The state filled by startup_event.
    """
    mocker.patch.object(worker, "start_metrics_server")
    mocker.patch.object(worker, "init_qdrant", new_callable=mocker.AsyncMock)
    mocker.patch.object(worker, "open_checkpoint_pool", return_value=mocker.AsyncMock())
    mocker.patch.object(worker, "create_agent_graph", return_value=object())
    state = TaskiqState()
    await _run(worker.startup_event, state)
    return state


async def test_startup_keeps_the_graph_built_on_the_open_pool(mocker: Any) -> None:
    """Verifies tasks will get the shared graph, saving through the worker's pool."""
    state = await _start_worker(mocker)

    worker.create_agent_graph.assert_awaited_once_with(state.checkpoint_pool)  # type: ignore[attr-defined]
    assert state.agent_graph is worker.create_agent_graph.return_value  # type: ignore[attr-defined]


async def test_startup_prepares_main_collection(mocker: Any) -> None:
    """Verifies the worker creates the production collection at startup."""
    await _start_worker(mocker)

    worker.init_qdrant.assert_awaited_once_with(settings.QDRANT_COLLECTION_NAME)  # type: ignore[attr-defined]


async def test_startup_exports_agent_counters_as_zeros(mocker: Any) -> None:
    """Verifies the series exist before the first event, so Grafana sees it."""
    await _start_worker(mocker)

    exported = generate_latest().decode()
    for error_type in get_args(AgentErrorType):
        assert f'agent_errors_total{{error_type="{error_type}"}}' in exported
    for name in [*(item.name for item in AGENT_TOOLS), UNKNOWN_TOOL]:
        assert f'agent_tool_calls_total{{tool="{name}"}} ' in exported


async def test_shutdown_closes_checkpoint_pool(mocker: Any) -> None:
    """Verifies the pool's connections are released when the worker stops."""
    state = TaskiqState()
    state.checkpoint_pool = mocker.AsyncMock()

    await _run(worker.shutdown_event, state)

    state.checkpoint_pool.close.assert_awaited_once()


async def test_shutdown_stops_langfuse_and_azure(mocker: Any) -> None:
    """Verifies traces in memory do not die with the worker, nor a connection leaks."""
    stop = mocker.patch.object(worker, "stop_tracing")
    close = mocker.patch.object(worker, "close_azure")
    state = TaskiqState()
    state.checkpoint_pool = mocker.AsyncMock()

    await _run(worker.shutdown_event, state)

    stop.assert_awaited_once_with()
    close.assert_awaited_once_with()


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
