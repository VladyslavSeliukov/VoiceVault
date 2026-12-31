import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from core.logger import logger
from core.metrics.definitions import AgentMetrics
from modules.agent.runs import error_type, run_config, skip_broken_run
from modules.agent.schemas import (
    StreamDone,
    StreamError,
    StreamEvent,
    StreamToken,
    StreamTool,
)
from modules.agent.sources import collect_sources
from modules.ai.agent.errors import agent_errors
from modules.ai.agent.graph import AgentGraph
from modules.ai.agent.state import new_question

# The only node that talks to the user. The grader and the query rewriter use the
# same model, so their tokens are in the stream too.
ANSWER_NODE = "agent"

Emit = Callable[[StreamEvent], None]


def _to_events(mode: str, part: Any) -> Iterator[StreamEvent]:
    """Pick what the user should see from one part of the graph's stream.

    Args:
        mode: "messages" for a piece of a message with its metadata, "updates"
            for what a node returned when it finished.
        part: The part itself; its shape depends on the mode.

    Yields:
        A token of the answer, or the tools the model has just decided to call.
    """
    if mode == "messages":
        message, metadata = part
        if metadata["langgraph_node"] == ANSWER_NODE and message.text:
            yield StreamToken(text=message.text)
    elif ANSWER_NODE in part:
        reply: AIMessage = part[ANSWER_NODE]["messages"][-1]
        for call in reply.tool_calls:
            yield StreamTool(tool=call["name"], args=call["args"])


async def _run(graph: AgentGraph, thread_id: str, question: str, emit: Emit) -> None:
    """Run the graph for a new question and report on it until the answer.

    Args:
        graph: The agent graph.
        thread_id: Conversation the question belongs to.
        question: The user's question.
        emit: Takes the tokens and tool calls as they appear, then the answer.
    """
    config = run_config(thread_id, source="api")
    question_id = f"ask-{uuid4()}"
    start = await skip_broken_run(graph, config, await graph.aget_state(config))

    async for mode, part in graph.astream(
        new_question(HumanMessage(question, id=question_id)),
        start,
        stream_mode=["messages", "updates"],
    ):
        for event in _to_events(mode, part):
            emit(event)

    state = (await graph.aget_state(config)).values
    messages = state["messages"]
    emit(
        StreamDone(
            answer=messages[-1].text,
            sources=collect_sources(messages, question_id, relevant=state["relevant"]),
        )
    )


async def _answer(graph: AgentGraph, thread_id: str, question: str, emit: Emit) -> None:
    """Run the graph and turn its failure into the last event.

    By the time of a failure the client may have a part of the answer, so it can
    only learn about it from the stream. CancelledError is not an Exception and
    passes through: it means that nobody is listening any more.

    Args:
        graph: The agent graph.
        thread_id: Conversation the question belongs to.
        question: The user's question.
        emit: Takes the events; the last one is StreamDone or StreamError.
    """
    try:
        with AgentMetrics.RUN_DURATION.time(), agent_errors():
            await _run(graph, thread_id, question, emit)
    except Exception as error:
        reason = error_type(error)
        logger.exception(f"[agent] {type(error).__name__} while streaming")
        AgentMetrics.ERRORS.labels(error_type=reason).inc()
        emit(StreamError(error_type=reason))


async def _read(
    queue: asyncio.Queue[StreamEvent | None],
) -> AsyncGenerator[StreamEvent, None]:
    """Give out events from the queue until None.

    Args:
        queue: The queue a run writes to.

    Yields:
        The events, in order.
    """
    while (event := await queue.get()) is not None:
        yield event


@asynccontextmanager
async def stream_answer(
    graph: AgentGraph, thread_id: str, question: str
) -> AsyncGenerator[AsyncIterator[StreamEvent], None]:
    """Answer a question and tell what is happening on the way.

    The agent runs in a task of its own and is stopped when the block ends. When a
    client leaves, FastAPI cancels the reader in a way that makes every further
    await in it fail. If the graph ran inside the reader, its clean-up would be cut
    off half-way and the model would go on writing for nobody. A separate task is
    cancelled here, once, and has time to finish.

    The queue has no size limit, so a slow client does not slow the agent down. It
    never holds more than one answer. Hold thread_lock around the block.

    Args:
        graph: The agent graph.
        thread_id: Conversation the question belongs to.
        question: The user's question.

    Yields:
        The events of the run, to be read once. The last one is StreamDone or
        StreamError.
    """
    queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
    running = asyncio.create_task(_answer(graph, thread_id, question, queue.put_nowait))
    running.add_done_callback(lambda _: queue.put_nowait(None))
    try:
        yield _read(queue)
    finally:
        running.cancel()
        await asyncio.wait({running})
