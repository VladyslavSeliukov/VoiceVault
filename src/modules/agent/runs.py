from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from langchain_core.messages import RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import StateSnapshot
from redis.exceptions import LockError

from core.config import settings
from core.exceptions import (
    AgentBusyError,
    AgentLoopError,
    AgentModelUnavailableError,
    AgentTimeoutError,
    VoiceVaultError,
)
from core.logger import logger
from core.redis import RedisKeys, redis_client
from core.tracing import trace_config
from modules.agent.schemas import AgentErrorType, RunSource
from modules.ai.agent.graph import AgentGraph
from modules.ai.llm.prompts import PROMPT_VERSION


@asynccontextmanager
async def thread_lock(
    thread_id: str, *, wait_seconds: float
) -> AsyncGenerator[None, None]:
    """Let one question of a conversation run at a time.

    Two runs at once would mix their messages in one history. The lock is in
    Redis, because the worker and the API are different processes.

    Args:
        thread_id: Conversation to lock.
        wait_seconds: How long to wait for the previous question.

    Yields:
        Nothing; run the graph inside the block.

    Raises:
        AgentBusyError: If the previous question is still running.
    """
    lock = redis_client.lock(
        RedisKeys.agent_thread_lock(thread_id),
        timeout=settings.AGENT_LOCK_TTL_SECONDS,
        blocking_timeout=wait_seconds,
    )
    if not await lock.acquire():
        raise AgentBusyError(f"Thread {thread_id} is still busy.")
    try:
        yield
    finally:
        try:
            await lock.release()
        except LockError:
            logger.warning(f"[agent] Lock of thread {thread_id} expired before release")


def run_config(
    thread_id: str,
    *,
    source: RunSource,
    user_id: int | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> RunnableConfig:
    """Build the config every run of a conversation uses.

    Build a new one for every question: with tracing on it holds the handler that
    follows this run.

    Args:
        thread_id: Conversation the question belongs to.
        source: Where the question came from.
        user_id: Telegram user who asked; None where there are no users.
        prompt_version: Version of the prompts the graph was built with.

    Returns:
        Config with the conversation and the step limit, and with the tracing of
        the run if it is on.
    """
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": settings.AGENT_RECURSION_LIMIT,
        **trace_config(
            thread_id,
            user_id=None if user_id is None else str(user_id),
            tags=[source, f"prompt:{prompt_version}"],
        ),
    }


def is_unfinished(snapshot: StateSnapshot) -> bool:
    """Tell whether a run was cut off before its end.

    Not by snapshot.next: it is also empty for a moment after a node has finished
    and before LangGraph has saved the step, so a run cut off there looks complete.

    Args:
        snapshot: State of the conversation.

    Returns:
        True if the graph still had something to do.
    """
    return bool(snapshot.tasks)


async def skip_broken_run(
    graph: AgentGraph, config: RunnableConfig, snapshot: StateSnapshot
) -> RunnableConfig:
    """Choose where a new question starts in the conversation.

    A run cut off mid-way can leave a tool call without its result, which
    providers reject. The new question starts from the last checkpoint where
    the graph had finished, so the broken run drops out of the history.

    Args:
        graph: The agent graph.
        config: Config of the conversation.
        snapshot: The latest state of the conversation.

    Returns:
        Config to start the new question from; the given one if the last run
        finished.
    """
    if not is_unfinished(snapshot):
        return config

    logger.warning(f"[agent] Skipping a broken run: {config['configurable']}")
    async for earlier in graph.aget_state_history(config):
        if not is_unfinished(earlier):
            return {**config, "configurable": earlier.config["configurable"]}

    # The broken run was the first one, so there is no history worth keeping.
    # as_node="tools" records the clean-up without routing on empty messages. It gets
    # only the conversation: with the whole config it would be traced as a run.
    await graph.aupdate_state(
        {"configurable": config["configurable"]},
        {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]},
        as_node="tools",
    )
    return config


def error_type(error: Exception) -> AgentErrorType:
    """Name what stopped the agent, for the user's message and for the metric.

    Args:
        error: What stopped the agent.

    Returns:
        The error type both are keyed by.
    """
    match error:
        case AgentBusyError():
            return "busy"
        case AgentLoopError():
            return "loop"
        case AgentTimeoutError():
            return "timeout"
        case AgentModelUnavailableError():
            return "model_unavailable"
        case VoiceVaultError():
            return "internal"
        case _:
            return "critical"
