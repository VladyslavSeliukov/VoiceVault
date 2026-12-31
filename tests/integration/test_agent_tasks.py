from collections.abc import Generator
from contextlib import aclosing
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from pytest_mock import MockerFixture
from redis.exceptions import LockError

from core.config import settings
from core.exceptions import AgentError, VectorStorageError
from core.redis import RedisKeys, redis_client
from modules.agent.schemas import AgentAnswerEvent, AgentErrorEvent
from modules.agent.tasks import agent_ask_task
from modules.ai.agent.graph import AgentGraph, build_agent_graph
from modules.ai.agent.state import new_question
from modules.ai.tools.langchain import get_note_tool, search_notes_tool
from modules.vector.schemas import NoteHit
from tests.helpers import Traces, metric_value, trace_attribute
from tests.unit.test_agent_graph import TOOLS, ScriptedChatModel, _call_echo

USER_ID = 7
THREAD_ID = f"{USER_ID}:0"
CONFIG: RunnableConfig = {"configurable": {"thread_id": THREAD_ID}}


@pytest.fixture
def publish() -> Generator[AsyncMock, None, None]:
    """Capture UI events instead of sending them to Redis pub/sub.

    Yields:
        Mock standing in for publish_ui_event.
    """
    with patch("modules.agent.tasks.publish_ui_event", new_callable=AsyncMock) as mock:
        yield mock


def _graph(saver: InMemorySaver, *replies: AIMessage) -> tuple[AgentGraph, Any]:
    """Build the agent graph with a scripted model on a shared saver.

    Args:
        saver: Checkpointer shared between "worker restarts" in a test.
        *replies: Model replies, in order.

    Returns:
        The graph and its model, so tests can inspect what the model saw.
    """
    model = ScriptedChatModel(replies=list(replies))
    return build_agent_graph(model, TOOLS, saver), model


@pytest.fixture
def gym_note(mocker: Any) -> AsyncMock:
    """Serve "Gym.md" to the real get_note tool instead of reading the vault.

    Returns:
        Mock standing in for the vault reader.
    """
    mock: AsyncMock = mocker.patch(
        "modules.ai.tools.core.read_note_content",
        new_callable=AsyncMock,
        return_value="Train three times a week.",
    )
    return mock


def _open_gym_note() -> AIMessage:
    """Build a model reply that asks to read "Gym.md".

    Returns:
        An AIMessage with a single get_note tool call.
    """
    return AIMessage(
        "",
        tool_calls=[
            {"name": get_note_tool.name, "args": {"filename": "Gym.md"}, "id": "c1"}
        ],
    )


def _notes_graph(saver: InMemorySaver, *replies: AIMessage) -> AgentGraph:
    """Build the agent graph with the real get_note tool and a scripted model.

    Args:
        saver: Checkpointer shared between "worker restarts" in a test.
        *replies: Model replies, in order.

    Returns:
        The graph.
    """
    return build_agent_graph(
        ScriptedChatModel(replies=list(replies)), [get_note_tool], saver
    )


async def _cut_off_after_agent(saver: InMemorySaver, question_id: str) -> None:
    """Leave the thread as if the worker died right after the model's tool call.

    Args:
        saver: Checkpointer to leave the broken run in.
        question_id: Id of the question whose run is cut off.
    """
    graph, _ = _graph(saver, _call_echo())
    await graph.ainvoke(
        new_question(HumanMessage("old", id=question_id)),
        CONFIG,
        interrupt_after=["agent"],
    )


def _contents(model: Any, call: int) -> list[str]:
    """Texts of the messages the model got on a given call, system prompt dropped.

    Args:
        model: ScriptedChatModel that recorded its prompts.
        call: Index of the model call.

    Returns:
        Message contents, with tool calls shown as "tool_call".
    """
    return [str(m.content) or "tool_call" for m in model.seen[call][1:]]


async def test_answers_and_marks_question_done(publish: AsyncMock) -> None:
    """Verifies the answer is published and the question is marked as answered."""
    graph, _ = _graph(InMemorySaver(), AIMessage("Found it."))

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    event = publish.call_args.args[0]
    assert isinstance(event, AgentAnswerEvent)
    assert (event.answer, event.status_message_id) == ("Found it.", 100)
    assert event.sources == []
    assert await redis_client.exists(RedisKeys.agent_answer_done(100))


async def test_repeated_delivery_does_not_answer_twice(publish: AsyncMock) -> None:
    """Verifies a second delivery of an answered question does nothing."""
    graph, model = _graph(InMemorySaver(), AIMessage("first"), AIMessage("second"))

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)
    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    assert len(model.seen) == 1
    assert publish.await_count == 1


async def test_resumes_own_cut_off_run_without_repeating_question(
    publish: AsyncMock,
) -> None:
    """Verifies a retry continues from the tool step instead of asking again."""
    saver = InMemorySaver()
    await _cut_off_after_agent(saver, "ask-100")
    graph, model = _graph(saver, AIMessage("done"))

    await agent_ask_task(USER_ID, THREAD_ID, "old", 100, graph=graph)

    assert publish.call_args.args[0].answer == "done"
    assert _contents(model, 0) == ["old", "tool_call", "echo:hi"]


async def test_republishes_finished_answer_without_calling_model(
    publish: AsyncMock,
) -> None:
    """Verifies a run that finished before the crash is not run again."""
    saver = InMemorySaver()
    finished, _ = _graph(saver, AIMessage("ready"))
    await finished.ainvoke(new_question(HumanMessage("q", id="ask-100")), CONFIG)
    graph, model = _graph(saver)

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    assert publish.call_args.args[0].answer == "ready"
    assert model.seen == []


async def test_new_question_skips_broken_run_of_another(publish: AsyncMock) -> None:
    """Verifies the model never sees a tool call left without its result."""
    saver = InMemorySaver()
    earlier, _ = _graph(saver, AIMessage("a1"))
    await earlier.ainvoke(new_question(HumanMessage("q1", id="ask-1")), CONFIG)
    await _cut_off_after_agent(saver, "ask-2")
    graph, model = _graph(saver, AIMessage("a3"))

    await agent_ask_task(USER_ID, THREAD_ID, "q3", 3, graph=graph)

    assert _contents(model, 0) == ["q1", "a1", "q3"]
    history = (await graph.aget_state(CONFIG)).values["messages"]
    assert [m.content for m in history] == ["q1", "a1", "q3", "a3"]


async def test_new_question_clears_broken_first_run(publish: AsyncMock) -> None:
    """Verifies a thread whose only run broke starts over clean."""
    saver = InMemorySaver()
    await _cut_off_after_agent(saver, "ask-2")
    graph, model = _graph(saver, AIMessage("a3"))

    await agent_ask_task(USER_ID, THREAD_ID, "q3", 3, graph=graph)

    assert _contents(model, 0) == ["q3"]
    assert publish.call_args.args[0].answer == "a3"


async def test_busy_thread_tells_user_to_wait(
    publish: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies a question gives up with "busy" while another one holds the lock."""
    monkeypatch.setattr(settings, "AGENT_LOCK_WAIT_SECONDS", 0.1)
    held = redis_client.lock(RedisKeys.agent_thread_lock(THREAD_ID), timeout=10)
    await held.acquire()
    graph, model = _graph(InMemorySaver(), AIMessage("never"))

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    event = publish.call_args.args[0]
    assert isinstance(event, AgentErrorEvent)
    assert event.error_type == "busy"
    assert model.seen == []
    await held.release()


@pytest.mark.parametrize(
    ("error", "error_type"),
    [
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.ConnectError("refused"), "model_unavailable"),
        (VectorStorageError("down"), "internal"),
        (RuntimeError("bug"), "critical"),
    ],
)
async def test_failure_reports_error_releases_lock_and_retries(
    publish: AsyncMock, mocker: Any, error: Exception, error_type: str
) -> None:
    """Verifies a failed run tells the user, frees the thread and raises for retry."""
    graph, _ = _graph(InMemorySaver())
    mocker.patch.object(graph, "ainvoke", side_effect=error)
    errors_before = metric_value("agent_errors_total", error_type=error_type)
    runs_before = metric_value("agent_run_duration_seconds_count")

    with pytest.raises((type(error), AgentError)):
        await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    event = publish.call_args.args[0]
    assert isinstance(event, AgentErrorEvent)
    assert event.error_type == error_type
    errors = metric_value("agent_errors_total", error_type=error_type)
    assert errors == errors_before + 1
    assert metric_value("agent_run_duration_seconds_count") == runs_before + 1
    assert not await redis_client.exists(RedisKeys.agent_thread_lock(THREAD_ID))
    assert not await redis_client.exists(RedisKeys.agent_answer_done(100))


async def test_looping_run_is_reported_and_not_retried(
    publish: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies the step limit ends the question instead of raising for a retry."""
    monkeypatch.setattr(settings, "AGENT_RECURSION_LIMIT", 4)
    graph, model = _graph(InMemorySaver(), *[_call_echo() for _ in range(9)])
    before = metric_value("agent_errors_total", error_type="loop")

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    event = publish.call_args.args[0]
    assert isinstance(event, AgentErrorEvent)
    assert event.error_type == "loop"
    assert metric_value("agent_errors_total", error_type="loop") == before + 1
    assert len(model.seen) == 2
    assert not await redis_client.exists(RedisKeys.agent_thread_lock(THREAD_ID))


async def test_question_after_a_loop_starts_clean(
    publish: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies the abandoned loop does not leak into the next question."""
    saver = InMemorySaver()
    looping, _ = _graph(saver, *[_call_echo() for _ in range(9)])
    with monkeypatch.context() as patched:
        patched.setattr(settings, "AGENT_RECURSION_LIMIT", 4)
        await agent_ask_task(USER_ID, THREAD_ID, "q1", 1, graph=looping)
    graph, model = _graph(saver, AIMessage("a2"))

    await agent_ask_task(USER_ID, THREAD_ID, "q2", 2, graph=graph)

    assert _contents(model, 0) == ["q2"]
    assert publish.call_args.args[0].answer == "a2"


async def test_expired_lock_does_not_lose_the_answer(
    publish: AsyncMock, mocker: Any
) -> None:
    """Verifies a run that outlived its lock still answers without an error."""
    graph, _ = _graph(InMemorySaver(), AIMessage("late"))
    mocker.patch("redis.asyncio.lock.Lock.release", side_effect=LockError("expired"))

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    assert publish.call_args.args[0].answer == "late"


async def test_tool_result_reaches_answer_through_real_tool(
    publish: AsyncMock,
) -> None:
    """Verifies the full loop agent -> tools -> agent runs inside the task."""
    graph, model = _graph(InMemorySaver(), _call_echo(), AIMessage("The note says hi."))

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    history = (await graph.aget_state(CONFIG)).values["messages"]
    assert isinstance(history[2], ToolMessage)
    assert publish.call_args.args[0].answer == "The note says hi."


async def test_retry_after_crash_continues_same_question(publish: AsyncMock) -> None:
    """Verifies a retried task recognises its own run and does not start over."""
    saver = InMemorySaver()
    crashing, _ = _graph(saver, _call_echo())  # no reply left after the tool step
    with pytest.raises(IndexError):
        await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=crashing)
    graph, model = _graph(saver, AIMessage("done"))

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    assert _contents(model, 0) == ["q", "tool_call", "echo:hi"]
    assert publish.call_args.args[0].answer == "done"


async def test_retry_after_crash_between_steps_is_not_taken_for_an_answer(
    publish: AsyncMock,
) -> None:
    """Verifies a run cut off before its step was saved goes on instead of ending.

    The model has replied with a tool call, but the next step is not there yet. In
    this combination of stream modes LangGraph reports an update before saving it.
    """
    saver = InMemorySaver()
    crashing, _ = _graph(saver, _call_echo())
    question = new_question(HumanMessage("q", id="ask-100"))
    parts: Any = crashing.astream(question, CONFIG, stream_mode=["messages", "updates"])
    async with aclosing(parts):
        async for mode, _ in parts:
            if mode == "updates":
                break
    graph, model = _graph(saver, AIMessage("done"))

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    assert _contents(model, 0) == ["q", "tool_call", "echo:hi"]
    assert publish.call_args.args[0].answer == "done"


async def test_question_in_new_session_does_not_see_old_dialog(
    publish: AsyncMock,
) -> None:
    """Verifies the task keeps history per thread_id, not per user."""
    saver = InMemorySaver()
    old, _ = _graph(saver, AIMessage("a1"))
    await agent_ask_task(USER_ID, THREAD_ID, "q1", 1, graph=old)
    graph, model = _graph(saver, AIMessage("a2"))

    await agent_ask_task(USER_ID, f"{USER_ID}:1", "q2", 2, graph=graph)

    assert _contents(model, 0) == ["q2"]
    assert publish.call_args.args[0].user_id == USER_ID


@pytest.mark.usefixtures("gym_note")
async def test_answer_lists_notes_the_agent_opened(publish: AsyncMock) -> None:
    """Verifies the filenames from the run's tool messages reach the answer event."""
    graph = _notes_graph(InMemorySaver(), _open_gym_note(), AIMessage("3x a week."))

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    event = publish.call_args.args[0]
    assert (event.answer, event.sources) == ("3x a week.", ["Gym.md"])


@pytest.mark.usefixtures("gym_note")
async def test_republished_answer_keeps_its_sources(publish: AsyncMock) -> None:
    """Verifies an answer published again after a crash still lists its notes."""
    saver = InMemorySaver()
    finished = _notes_graph(saver, _open_gym_note(), AIMessage("3x a week."))
    await finished.ainvoke(new_question(HumanMessage("q", id="ask-100")), CONFIG)

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=_notes_graph(saver))

    assert publish.call_args.args[0].sources == ["Gym.md"]


async def test_answer_after_a_rejected_search_lists_no_sources(
    publish: AsyncMock, mocker: MockerFixture
) -> None:
    """Verifies "found nothing" is published without the notes that missed."""
    mocker.patch.object(settings, "AGENT_MAX_REWRITES", 0)
    mocker.patch(
        "modules.ai.tools.core.search_notes",
        return_value=[NoteHit(filepath="Gym.md", score=0.3)],
    )
    search = AIMessage(
        "", tool_calls=[{"name": "search_notes", "args": {"query": "car"}, "id": "s"}]
    )
    verdict = AIMessage(
        "",
        tool_calls=[
            {
                "name": "GradeResult",
                "args": {"relevant": False, "reason": "Not about a car."},
                "id": "g",
            }
        ],
    )
    model = ScriptedChatModel(replies=[search, verdict, AIMessage("Found nothing.")])
    graph = build_agent_graph(model, [search_notes_tool], InMemorySaver())

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    event = publish.call_args.args[0]
    assert (event.answer, event.sources) == ("Found nothing.", [])


@pytest.mark.usefixtures("publish")
async def test_question_is_one_trace_of_the_user(traces: Traces) -> None:
    """Verifies cleaning up after a broken run does not add traces to the answer's."""
    saver = InMemorySaver()
    await _cut_off_after_agent(saver, "ask-99")
    graph, _ = _graph(saver, AIMessage("done"))

    await agent_ask_task(USER_ID, THREAD_ID, "q", 100, graph=graph)

    [run] = [step for step in traces() if step.parent is None]
    assert trace_attribute(run, "session.id") == THREAD_ID
    assert trace_attribute(run, "user.id") == str(USER_ID)
    assert "telegram" in trace_attribute(run, "langfuse.trace.tags")
