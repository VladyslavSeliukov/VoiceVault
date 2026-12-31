import asyncio
from collections import Counter
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langfuse import Langfuse
from langgraph.checkpoint.memory import InMemorySaver

from core import tracing
from core.config import settings
from modules.agent.runs import run_config
from modules.ai.agent.graph import build_agent_graph
from modules.ai.agent.state import new_question
from tests.helpers import Traces, trace_attribute
from tests.unit.test_agent_graph import TOOLS, ScriptedChatModel, _grade, _search


def _config(session_id: str = "42:0") -> Any:
    """Return a config that traces one run."""
    return tracing.trace_config(session_id, user_id="42", tags=["telegram"])


def test_nothing_is_added_and_started_when_tracing_is_off(mocker: Any) -> None:
    """Verifies a run is the same as before, and no client is waiting to send."""
    client = mocker.patch.object(tracing, "Langfuse")

    assert _config() == {}
    client.assert_not_called()


@pytest.mark.usefixtures("traces")
def test_every_run_gets_its_own_handler() -> None:
    """Verifies two runs cannot write into the state of one handler."""
    first, second = _config(), _config()

    assert first["callbacks"][0] is not second["callbacks"][0]


@pytest.mark.usefixtures("traces")
def test_unknown_user_is_left_out() -> None:
    """Verifies there is no user called "None" in Langfuse."""
    config = tracing.trace_config("api:1", user_id=None, tags=["api"])

    assert config["metadata"] == {
        "langfuse_session_id": "api:1",
        "langfuse_tags": ["api"],
    }


async def test_all_steps_of_the_agent_are_in_one_trace(traces: Traces) -> None:
    """Verifies every node, model call and tool of a run can be seen together.

    The nodes call the model without passing a config on, so this also proves that
    LangChain hands the handler down by itself.
    """
    replies = [
        _search("tires"),
        _grade(relevant=False),
        AIMessage("winter tires"),
        _search("winter tires"),
        _grade(relevant=True),
        AIMessage("Rack 14"),
    ]
    graph = build_agent_graph(ScriptedChatModel(replies=replies), TOOLS)

    await graph.ainvoke(new_question(HumanMessage("Where?")), _config())

    steps = traces()
    names = Counter(step.name for step in steps)
    assert names["LangGraph"] == 1
    assert (names["agent"], names["tools"]) == (3, 2)
    assert (names["grade_documents"], names["rewrite_query"]) == (2, 1)
    assert (names["ScriptedChatModel"], names["search_notes"]) == (6, 2)
    assert len({step.context.trace_id for step in steps if step.context}) == 1
    for step in steps:
        assert trace_attribute(step, "session.id") == "42:0"
        assert trace_attribute(step, "user.id") == "42"
        assert trace_attribute(step, "langfuse.trace.tags") == ("telegram",)


async def test_runs_at_the_same_time_stay_apart(traces: Traces) -> None:
    """Verifies the steps of parallel questions keep their own sessions."""
    model = ScriptedChatModel(replies=[AIMessage("yes") for _ in range(3)])
    graph = build_agent_graph(model, TOOLS, InMemorySaver())

    await asyncio.gather(
        *(
            graph.ainvoke(
                new_question(HumanMessage("?")),
                run_config(thread, source="telegram"),
            )
            for thread in ("1:0", "2:0", "3:0")
        )
    )

    traces_and_sessions = {
        (step.context.trace_id, trace_attribute(step, "session.id"))
        for step in traces()
        if step.context
    }
    assert len(traces_and_sessions) == 3
    assert {session for _, session in traces_and_sessions} == {"1:0", "2:0", "3:0"}


def test_steps_of_other_libraries_are_not_sent(traces: Traces) -> None:
    """Verifies FastMCP cannot add traces of its own next to ours."""
    _config()
    resources = tracing.langfuse_client()._resources
    assert resources
    assert resources.tracer_provider
    other = resources.tracer_provider.get_tracer("fastmcp")

    with other.start_as_current_span(
        "tools/call list_tags", attributes={"gen_ai.tool.name": "list_tags"}
    ):
        pass

    assert traces() == []


@pytest.mark.usefixtures("traces")
async def test_stop_sends_what_is_left(mocker: Any) -> None:
    """Verifies the client is stopped, which also empties its memory."""
    _config()
    shutdown = mocker.patch.object(Langfuse, "shutdown")

    await tracing.stop_tracing()

    shutdown.assert_called_once_with()


async def test_stop_without_a_client_starts_none(mocker: Any) -> None:
    """Verifies a process that traced nothing has nothing to wait for."""
    client = mocker.patch.object(tracing, "Langfuse")

    await tracing.stop_tracing()

    client.assert_not_called()


@pytest.mark.usefixtures("traces")
def test_client_uses_the_settings(mocker: Any) -> None:
    """Verifies the traces go to the project and the server from the settings."""
    client = mocker.patch.object(tracing, "Langfuse")

    _config()

    arguments = client.call_args.kwargs
    assert arguments["public_key"] == settings.LANGFUSE_PUBLIC_KEY
    assert arguments["secret_key"] == "sk"
    assert arguments["base_url"] == settings.LANGFUSE_HOST
    assert arguments["environment"] == "test"
