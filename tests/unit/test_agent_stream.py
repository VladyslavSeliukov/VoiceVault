import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import anyio
import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver

from core.config import settings
from core.exceptions import VectorStorageError
from modules.agent.schemas import (
    StreamDone,
    StreamError,
    StreamEvent,
    StreamToken,
    StreamTool,
)
from modules.agent.stream import stream_answer
from modules.ai.agent.graph import AgentGraph, build_agent_graph
from tests.helpers import Traces, metric_value, trace_attribute
from tests.unit.test_agent_graph import ScriptedChatModel, _grade, _search

THREAD = "api:test"


class StreamingChatModel(ScriptedChatModel):
    """Scripted model that sends its reply word by word, like the real ones.

    Attributes:
        hang_after: Number of words after which the model falls silent.
        stopped: Whether somebody cancelled a silent model.
    """

    hang_after: int | None = None
    stopped: bool = False

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Record the prompt and send the next prepared reply in pieces.

        Args:
            messages: Prompt sent by a node of the graph.
            stop: Ignored.
            run_manager: Ignored.
            **kwargs: Ignored.

        Yields:
            The words of the reply, then its tool calls.
        """
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        for i, word in enumerate(reply.text.split()):
            if i == self.hang_after:
                try:
                    await asyncio.Event().wait()
                finally:
                    self.stopped = True
            yield ChatGenerationChunk(message=AIMessageChunk(content=f"{word} "))
        for call in reply.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": call["name"],
                            "args": json.dumps(call["args"]),
                            "id": call["id"],
                            "index": 0,
                        }
                    ],
                )
            )


@tool("search_notes", response_format="content_and_artifact")
def search(query: str) -> tuple[str, list[str]]:
    """Pretend to find one note.

    Args:
        query: What the model searched for.

    Returns:
        Text for the model and the filename for the sources.
    """
    return f"found:{query}", ["Brakes.md"]


def _graph(
    *replies: AIMessage, tools: list[BaseTool] | None = None, **model: Any
) -> tuple[AgentGraph, StreamingChatModel]:
    """Build the agent graph with a model that streams the given replies.

    Args:
        *replies: Model replies, in order.
        tools: Tools of the agent; the fake search by default.
        **model: Other fields of the model.

    Returns:
        The graph and its model, so tests can see what the model got.
    """
    chat = StreamingChatModel(replies=list(replies), **model)
    return build_agent_graph(chat, tools or [search], InMemorySaver()), chat


async def _ask(graph: AgentGraph, question: str = "q") -> list[StreamEvent]:
    """Read the whole stream of one question.

    Args:
        graph: The agent graph.
        question: The question.

    Returns:
        All events, in order.
    """
    async with stream_answer(graph, THREAD, question) as events:
        return [event async for event in events]


async def test_tool_then_tokens_then_done() -> None:
    """Verifies the order and content of the events of an ordinary question.

    The list is compared whole, so the grader's JSON in it would fail the test.
    """
    graph, _ = _graph(_search("brakes"), _grade(relevant=True), AIMessage("It was Ron"))

    assert await _ask(graph) == [
        StreamTool(tool="search_notes", args={"query": "brakes"}),
        StreamToken(text="It "),
        StreamToken(text="was "),
        StreamToken(text="Ron "),
        StreamDone(answer="It was Ron ", sources=["Brakes.md"]),
    ]


async def test_rewritten_query_is_not_a_part_of_the_answer() -> None:
    """Verifies the text of the query rewriter stays inside the agent."""
    graph, _ = _graph(
        _search("a"),
        _grade(relevant=False),
        AIMessage("better query"),
        _search("b"),
        _grade(relevant=True),
        AIMessage("Found"),
    )

    events = await _ask(graph)

    assert [e.text for e in events if isinstance(e, StreamToken)] == ["Found "]
    assert [e.args for e in events if isinstance(e, StreamTool)] == [
        {"query": "a"},
        {"query": "b"},
    ]


async def test_remark_before_a_tool_is_not_in_the_final_answer() -> None:
    """Verifies the client can replace the tokens with the clean answer."""
    remark = _search("brakes")
    remark.content = "Let me look"
    graph, _ = _graph(remark, _grade(relevant=True), AIMessage("Ron"))

    events = await _ask(graph)

    assert events[:3] == [StreamToken(text=word) for word in ("Let ", "me ", "look ")]
    assert events[-1] == StreamDone(answer="Ron ", sources=["Brakes.md"])


async def test_second_question_sees_the_first_but_does_not_repeat_it() -> None:
    """Verifies the dialog continues and old messages are not streamed again."""
    graph, model = _graph(AIMessage("one"), AIMessage("two"))

    await _ask(graph, "q1")
    events = await _ask(graph, "q2")

    assert events == [StreamToken(text="two "), StreamDone(answer="two ", sources=[])]
    assert [m.text for m in model.seen[1][1:]] == ["q1", "one ", "q2"]


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.ConnectError("refused"), "model_unavailable"),
        (VectorStorageError("qdrant:6333"), "internal"),
        (RuntimeError("bug"), "critical"),
    ],
)
async def test_failure_becomes_the_last_event(error: Exception, reason: str) -> None:
    """Verifies the client keeps what it has, learns the reason, and it is counted.

    Args:
        error: What happens inside a tool.
        reason: Error type the client gets.
    """

    @tool("search_notes")
    def broken(query: str) -> str:
        """Fail.

        Args:
            query: Ignored.
        """
        raise error

    graph, _ = _graph(_search("x"), tools=[broken])
    before = metric_value("agent_errors_total", error_type=reason)

    events = await _ask(graph)

    assert [event.name for event in events] == ["tool", "error"]
    assert events[-1].model_dump() == {"error_type": reason}
    assert metric_value("agent_errors_total", error_type=reason) == before + 1


async def test_endless_loop_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies the step limit ends the stream with its own error type."""
    monkeypatch.setattr(settings, "AGENT_RECURSION_LIMIT", 4)
    graph, _ = _graph(*[
        reply for _ in range(5) for reply in (_search("x"), _grade(relevant=True))
    ])

    assert (await _ask(graph))[-1] == StreamError(error_type="loop")


async def test_leaving_the_block_stops_the_model() -> None:
    """Verifies nothing keeps running once nobody reads, not even for a moment."""
    graph, model = _graph(AIMessage("one two three"), hang_after=1)
    tasks_before = asyncio.all_tasks()

    async with stream_answer(graph, THREAD, "q") as events:
        assert await anext(events) == StreamToken(text="one ")

    assert model.stopped
    assert asyncio.all_tasks() == tasks_before


async def test_client_that_leaves_is_not_a_failure_of_the_agent() -> None:
    """Verifies the reader is cancelled at once and no error is counted.

    The reader is cancelled the way FastAPI does it, with an anyio scope.
    """
    graph, model = _graph(AIMessage("one two three"), hang_after=1)
    before = metric_value("agent_errors_total", error_type="critical")

    async with stream_answer(graph, THREAD, "q") as events:
        with anyio.move_on_after(0.2) as scope:
            async for _ in events:
                pass

    assert scope.cancelled_caught
    assert model.stopped
    assert metric_value("agent_errors_total", error_type="critical") == before


async def test_question_after_an_abandoned_one_starts_clean() -> None:
    """Verifies a tool call without a result never reaches the model."""

    @tool("search_notes")
    async def endless(query: str) -> str:
        """Search for so long that the client leaves.

        Args:
            query: Ignored.

        Returns:
            Never.
        """
        await asyncio.Event().wait()
        return query

    graph, model = _graph(
        AIMessage("a1"), _search("lost"), AIMessage("a3"), tools=[endless]
    )
    await _ask(graph, "q1")
    async with stream_answer(graph, THREAD, "q2") as events:
        assert (await anext(events)).name == "tool"

    events_after = await _ask(graph, "q3")

    assert events_after[-1] == StreamDone(answer="a3 ", sources=[])
    assert [m.text for m in model.seen[-1][1:]] == ["q1", "a1 ", "q3"]


async def test_abandoned_answer_is_still_traced(traces: Traces) -> None:
    """Verifies a trace is complete and marked when the client leaves half-way."""
    graph, _ = _graph(AIMessage("one two three"), hang_after=1)

    async with stream_answer(graph, THREAD, "q") as events:
        await anext(events)

    [run] = [step for step in traces() if step.parent is None]
    assert trace_attribute(run, "langfuse.observation.level") == "ERROR"
    assert trace_attribute(run, "session.id") == THREAD
    assert trace_attribute(run, "user.id") is None
    assert "api" in trace_attribute(run, "langfuse.trace.tags")
