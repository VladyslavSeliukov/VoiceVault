import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import aclosing, asynccontextmanager
from typing import Any, cast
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


async def _run(
    graph: AgentGraph, thread_id: str, question: str
) -> AsyncGenerator[StreamEvent, None]:
    """Run the graph for a new question and report on it until the answer.

    Args:
        graph: The agent graph.
        thread_id: Conversation the question belongs to.
        question: The user's question.

    Yields:
        Tokens and tool calls as they appear, then the finished answer.
    """
    config = run_config(thread_id)
    question_id = f"ask-{uuid4()}"
    start = await skip_broken_run(graph, config, await graph.aget_state(config))

    stream = graph.astream(
        new_question(HumanMessage(question, id=question_id)),
        start,
        stream_mode=["messages", "updates"],
    )

    # aclosing stops the graph's own tasks as soon as this generator is closed.
    # Otherwise the model would go on until the garbage collector notices. The cast
    # is needed because LangGraph declares its generator as a plain iterator.
    async with aclosing(cast(AsyncGenerator[tuple[str, Any], None], stream)) as parts:
        async for mode, part in parts:
            for event in _to_events(mode, part):
                yield event

    state = (await graph.aget_state(config)).values
    messages = state["messages"]
    yield StreamDone(
        answer=messages[-1].text,
        sources=collect_sources(messages, question_id, relevant=state["relevant"]),
    )


async def stream_answer(
    graph: AgentGraph, thread_id: str, question: str
) -> AsyncGenerator[StreamEvent, None]:
    """Answer a question and tell what is happening on the way.

    The last event is always StreamDone or StreamError. A failure becomes an event,
    because by then the client has a part of the answer.

    CancelledError and GeneratorExit are not caught: they mean that nobody is
    listening any more.

    Args:
        graph: The agent graph.
        thread_id: Conversation the question belongs to.
        question: The user's question.

    Yields:
        The events of the run, in order.
    """
    try:
        with AgentMetrics.RUN_DURATION.time(), agent_errors():
            async with aclosing(_run(graph, thread_id, question)) as events:
                async for event in events:
                    yield event
    except Exception as error:
        reason = error_type(error)
        logger.exception(f"[agent] {type(error).__name__} while streaming")
        AgentMetrics.ERRORS.labels(error_type=reason).inc()
        yield StreamError(error_type=reason)


@asynccontextmanager
async def answer_in_background(
    graph: AgentGraph, thread_id: str, question: str
) -> AsyncGenerator[AsyncIterator[StreamEvent], None]:
    """Run the agent in a task of its own and stop it when the block ends.

    When a client leaves, FastAPI cancels the reader in a way that makes every
    further await in it fail. If the graph ran inside the reader, its clean-up would
    be cut off half-way and the model would go on writing for nobody. A separate
    task is not touched by that: it is cancelled here, once, and has time to finish.

    The queue has no size limit, so a slow client does not slow the agent down. It
    never holds more than one answer. Hold thread_lock around the block.

    Args:
        graph: The agent graph.
        thread_id: Conversation the question belongs to.
        question: The user's question.

    Yields:
        The events of stream_answer, to be read once.
    """
    queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()

    async def run() -> None:
        """Move the events to the queue; None after the last one ends the reading."""
        try:
            async with aclosing(stream_answer(graph, thread_id, question)) as events:
                async for event in events:
                    queue.put_nowait(event)
        finally:
            queue.put_nowait(None)

    async def read() -> AsyncIterator[StreamEvent]:
        """Give out the events until the run ends.

        Yields:
            The events, in order.
        """
        while (event := await queue.get()) is not None:
            yield event

    running = asyncio.create_task(run())
    try:
        yield read()
    finally:
        running.cancel()
        await asyncio.wait({running})
