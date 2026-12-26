from taskiq import TaskiqEvents, TaskiqScheduler, TaskiqState
from taskiq.schedule_sources import LabelScheduleSource

from core.broker import broker
from core.config import settings
from core.logger import logger
from core.metrics.server import start_metrics_server
from modules.agent.runtime import (
    create_checkpointer,
    init_agent_metrics,
    load_agent_tools,
    open_checkpoint_pool,
)
from modules.ai.agent.graph import build_agent_graph
from modules.ai.providers import get_chat_model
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

    logger.info("[worker] Preparing the agent checkpointer...")
    state.checkpoint_pool = await open_checkpoint_pool()
    checkpointer = await create_checkpointer(state.checkpoint_pool)
    state.agent_graph = build_agent_graph(
        get_chat_model("agent"), await load_agent_tools(), checkpointer
    )


@broker.on_event(TaskiqEvents.WORKER_SHUTDOWN)
async def shutdown_event(state: TaskiqState) -> None:
    """Close the checkpoint pool so its connections are not left hanging.

    Args:
        state: Worker-wide storage filled by startup_event.
    """
    logger.info("[worker] Closing the agent checkpoint pool...")
    await state.checkpoint_pool.close()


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
