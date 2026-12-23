from typing import Annotated, Any

from langchain_core.messages import AnyMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from redis.exceptions import LockError
from taskiq import TaskiqDepends, TaskiqState

from core.broker import broker
from core.config import settings
from core.exceptions import VoiceVaultError
from core.logger import logger
from core.redis import RedisKeys, redis_client
from modules.agent.schemas import AgentAnswerEvent, AgentErrorEvent
from modules.agent.sources import collect_sources
from modules.ai.agent.graph import AgentGraph
from modules.ai.agent.state import new_question
from modules.voice.publisher import publish_ui_event


def get_agent_graph(state: Annotated[TaskiqState, TaskiqDepends()]) -> AgentGraph:
    """Give a task the agent graph compiled at worker startup.

    Args:
        state: Worker state filled by startup_event.

    Returns:
        The compiled agent graph with the Postgres checkpointer.
    """
    graph: AgentGraph = state.agent_graph
    return graph


def _question_id(status_message_id: int) -> str:
    """Build the message id that ties a question to the task that asked it.

    Args:
        status_message_id: Telegram message ID of the question's status.

    Returns:
        Id for the question's HumanMessage.
    """
    return f"ask-{status_message_id}"


def _last_question_id(messages: list[AnyMessage]) -> str | None:
    """Find the id of the most recent question in the conversation.

    Args:
        messages: Conversation history from the checkpoint.

    Returns:
        The id of the last HumanMessage, or None if there is none.
    """
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.id
    return None


async def _skip_broken_run(graph: AgentGraph, config: RunnableConfig) -> RunnableConfig:
    """Choose where a new question starts when another question's run broke.

    A run cut off mid-way can leave a tool call without its result, which
    providers reject. The new question starts from the last checkpoint where
    the graph had finished, so the broken run drops out of the history.

    Args:
        graph: The agent graph.
        config: Config of the conversation.

    Returns:
        Config to start the new question from.
    """
    async for snapshot in graph.aget_state_history(config):
        if not snapshot.next:
            return {**config, "configurable": snapshot.config["configurable"]}

    # The broken run was the first one, so there is no history worth keeping.
    # as_node="tools" records the clean-up without routing on empty messages.
    await graph.aupdate_state(
        config, {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]}, as_node="tools"
    )
    return config


async def _answer(
    graph: AgentGraph, thread_id: str, question: str, question_id: str
) -> dict[str, Any]:
    """Run the agent for one question, resuming it if an earlier try was cut off.

    Args:
        graph: The agent graph.
        thread_id: Conversation the question belongs to.
        question: The user's question.
        question_id: Id of the question's HumanMessage.

    Returns:
        The final graph state; its history ends with the agent's answer.
    """
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": settings.AGENT_RECURSION_LIMIT,
    }
    snapshot = await graph.aget_state(config)
    messages: list[AnyMessage] = snapshot.values.get("messages", [])
    is_ours = _last_question_id(messages) == question_id

    if is_ours and snapshot.next:
        logger.info(f"[agent] Resuming the cut-off run of {question_id}")
        return await graph.ainvoke(None, config)
    if is_ours:
        logger.info(f"[agent] {question_id} was answered, only publishing was lost")
        return snapshot.values

    start = config
    if snapshot.next:
        logger.warning(f"[agent] Skipping a broken run in thread {thread_id}")
        start = await _skip_broken_run(graph, config)

    return await graph.ainvoke(
        new_question(HumanMessage(question, id=question_id)), start
    )


@broker.task(task_name="agent_ask", max_retries=3, retry_on_error=True)
async def agent_ask_task(
    user_id: int,
    thread_id: str,
    question: str,
    status_message_id: int,
    graph: AgentGraph = TaskiqDepends(get_agent_graph),
) -> None:
    """Answer a user's question with the agent and publish the result.

    Questions of one conversation run one at a time under a Redis lock. A
    question that was already answered is skipped, so a repeated delivery from
    RabbitMQ does not produce a second answer.

    Args:
        user_id: Telegram user ID the answer is sent to.
        thread_id: Conversation the question belongs to, fixed when it was asked.
        question: The user's question.
        status_message_id: Telegram message ID of the "thinking" status.
        graph: Agent graph from the worker state, injected by Taskiq.

    Raises:
        VoiceVaultError: If a known domain error stops the agent.
    """
    lock = redis_client.lock(
        RedisKeys.agent_thread_lock(thread_id),
        timeout=settings.AGENT_LOCK_TTL_SECONDS,
        blocking_timeout=settings.AGENT_LOCK_WAIT_SECONDS,
    )
    if not await lock.acquire():
        logger.warning(f"[agent] Thread {thread_id} is still busy, giving up")
        await publish_ui_event(
            AgentErrorEvent(
                user_id=user_id,
                status_message_id=status_message_id,
                error_type="busy",
            )
        )
        return

    try:
        done_key = RedisKeys.agent_answer_done(status_message_id)
        if await redis_client.exists(done_key):
            logger.warning(f"[agent] Question {status_message_id} already answered")
            return

        question_id = _question_id(status_message_id)
        state = await _answer(graph, thread_id, question, question_id)
        messages = state["messages"]
        await publish_ui_event(
            AgentAnswerEvent(
                user_id=user_id,
                status_message_id=status_message_id,
                answer=str(messages[-1].text),
                sources=collect_sources(
                    messages,
                    question_id,
                    # Answers saved before grading existed have no verdict.
                    relevant=state.get("relevant", True),
                ),
            )
        )
        await redis_client.set(done_key, "1", ex=settings.IDEMPOTENCY_TTL_SECONDS)
    except VoiceVaultError:
        logger.exception("[agent] Domain error while answering")
        await publish_ui_event(
            AgentErrorEvent(
                user_id=user_id,
                status_message_id=status_message_id,
                error_type="internal",
            )
        )
        raise
    except Exception:
        logger.exception("[agent] Unexpected error while answering")
        await publish_ui_event(
            AgentErrorEvent(
                user_id=user_id,
                status_message_id=status_message_id,
                error_type="critical",
            )
        )
        raise
    finally:
        try:
            await lock.release()
        except LockError:
            logger.warning(f"[agent] Lock of thread {thread_id} expired before release")
