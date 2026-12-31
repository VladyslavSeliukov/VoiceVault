from taskiq import TaskiqEvents, TaskiqScheduler, TaskiqState
from taskiq.schedule_sources import LabelScheduleSource

from core.broker import broker
from core.config import settings
from core.logger import logger
from core.metrics.server import start_metrics_server
from core.tracing import stop_tracing
from modules.agent.runtime import (
    create_agent_graph,
    init_agent_metrics,
    open_checkpoint_pool,
)
from modules.ai.azure import close_azure
from modules.vector.qdrant import init_qdrant

scheduler = TaskiqScheduler(
    broker=broker,
    sources=[LabelScheduleSource(broker)],
)


@broker.on_event(TaskiqEvents.WORKER_STARTUP)
async def startup_event(state: TaskiqState) -> None:
    """Prepare shared resources before the worker takes tasks.

    The agent graph is compiled once here and kept in the state, so tasks reuse
    it and its checkpoint pool instead of reconnecting for every question.

    Args:
        state: Worker-wide storage that tasks read through TaskiqDepends.
    """
    start_metrics_server(settings.METRICS_PORT_WORKER, "worker")
    init_agent_metrics()

    logger.info("[worker] Running startup tasks: Initializing Qdrant...")
    await init_qdrant(settings.QDRANT_COLLECTION_NAME)

    logger.info("[worker] Preparing the agent...")
    state.checkpoint_pool = await open_checkpoint_pool()
    state.agent_graph = await create_agent_graph(state.checkpoint_pool)


@broker.on_event(TaskiqEvents.WORKER_SHUTDOWN)
async def shutdown_event(state: TaskiqState) -> None:
    """Close the checkpoint pool and send the last traces.

    Taskiq calls this after the running tasks have ended, so nothing is traced later.

    Args:
        state: Worker-wide storage filled by startup_event.
    """
    logger.info("[worker] Closing the agent checkpoint pool...")
    await state.checkpoint_pool.close()
    await close_azure()
    await stop_tracing()


import modules.agent.tasks as agent_tasks  # noqa
import modules.voice.tasks as voice_tasks  # noqa
import modules.voice.cron as voice_cron  # noqa
import modules.vector.cron as vector_cron  # noqa

__all__ = [
    "agent_tasks",
    "voice_tasks",
    "vector_cron",
    "voice_cron",
]
