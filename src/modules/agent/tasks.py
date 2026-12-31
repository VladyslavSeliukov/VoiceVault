from typing import Annotated, Any

from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from taskiq import TaskiqDepends, TaskiqState

from core.broker import broker
from core.config import settings
from core.exceptions import AgentBusyError, AgentLoopError
from core.logger import logger
from core.metrics.definitions import AgentMetrics
from core.redis import RedisKeys, redis_client
from modules.agent.runs import (
    error_type,
    is_unfinished,
    run_config,
    skip_broken_run,
    thread_lock,
)
from modules.agent.schemas import AgentAnswerEvent, AgentErrorEvent, AgentErrorType
from modules.agent.sources import collect_sources
from modules.ai.agent.errors import agent_errors
from modules.ai.agent.graph import AgentGraph
from modules.ai.agent.state import AgentState, new_question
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


async def _run_graph(
    graph: AgentGraph, run_input: AgentState | None, config: RunnableConfig
) -> dict[str, Any]:
    """Run the graph once, measuring it and turning its failures into AgentError.

    Failed runs are measured too, otherwise the slowest ones, cut off by a
    timeout, would be missing from the histogram.

    Args:
        graph: The agent graph.
        run_input: Input of a new question, or None to resume a cut-off run.
        config: Config to run with.

    Returns:
        The final graph state.
    """
    with AgentMetrics.RUN_DURATION.time(), agent_errors():
        return await graph.ainvoke(run_input, config)


async def _answer(
    graph: AgentGraph, user_id: int, thread_id: str, question: str, question_id: str
) -> dict[str, Any]:
    """Run the agent for one question, resuming it if an earlier try was cut off.

    Args:
        graph: The agent graph.
        user_id: Telegram user who asked.
        thread_id: Conversation the question belongs to.
        question: The user's question.
        question_id: Id of the question's HumanMessage.

    Returns:
        The final graph state; its history ends with the agent's answer.
    """
    config = run_config(thread_id, source="telegram", user_id=user_id)
    snapshot = await graph.aget_state(config)
    messages: list[AnyMessage] = snapshot.values.get("messages", [])
    is_ours = _last_question_id(messages) == question_id

    if is_ours and is_unfinished(snapshot):
        logger.info(f"[agent] Resuming the cut-off run of {question_id}")
        return await _run_graph(graph, None, config)
    if is_ours:
        logger.info(f"[agent] {question_id} was answered, only publishing was lost")
        return snapshot.values

    return await _run_graph(
        graph,
        new_question(HumanMessage(question, id=question_id)),
        await skip_broken_run(graph, config, snapshot),
    )


async def _report_error(
    user_id: int, status_message_id: int, reason: AgentErrorType
) -> None:
    """Count a failed attempt and tell the user about it.

    Args:
        user_id: Telegram user ID to notify.
        status_message_id: Telegram message ID of the "thinking" status.
        reason: What went wrong.
    """
    AgentMetrics.ERRORS.labels(error_type=reason).inc()
    await publish_ui_event(
        AgentErrorEvent(
            user_id=user_id,
            status_message_id=status_message_id,
            error_type=reason,
        )
    )


async def _publish_answer(
    graph: AgentGraph,
    user_id: int,
    thread_id: str,
    question: str,
    status_message_id: int,
) -> None:
    """Answer a question that has not been answered yet and mark it as done.

    Args:
        graph: The agent graph.
        user_id: Telegram user ID the answer is sent to.
        thread_id: Conversation the question belongs to.
        question: The user's question.
        status_message_id: Telegram message ID of the "thinking" status.
    """
    done_key = RedisKeys.agent_answer_done(status_message_id)
    if await redis_client.exists(done_key):
        logger.warning(f"[agent] Question {status_message_id} already answered")
        return

    question_id = _question_id(status_message_id)
    state = await _answer(graph, user_id, thread_id, question, question_id)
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

    A failed run is raised, so Taskiq retries it from the last checkpoint. A run
    that looped until the step limit is only reported to the user.

    Args:
        user_id: Telegram user ID the answer is sent to.
        thread_id: Conversation the question belongs to, fixed when it was asked.
        question: The user's question.
        status_message_id: Telegram message ID of the "thinking" status.
        graph: Agent graph from the worker state, injected by Taskiq.
    """
    try:
        async with thread_lock(
            thread_id, wait_seconds=settings.AGENT_LOCK_WAIT_SECONDS
        ):
            await _publish_answer(
                graph, user_id, thread_id, question, status_message_id
            )
    except (AgentBusyError, AgentLoopError) as error:
        # Not raised on purpose. The task has already waited for the conversation,
        # and a retry of a loop resumes the same loop with a fresh step limit, so
        # three attempts would only make it three times longer.
        logger.warning(f"[agent] Not retrying: {error}")
        await _report_error(user_id, status_message_id, error_type(error))
    except Exception as error:
        logger.exception(f"[agent] {type(error).__name__} while answering")
        await _report_error(user_id, status_message_id, error_type(error))
        raise
