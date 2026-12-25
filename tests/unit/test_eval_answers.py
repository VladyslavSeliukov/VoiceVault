from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from pytest_mock import MockerFixture

from core.config import settings
from core.exceptions import (
    AgentLoopError,
    AgentModelUnavailableError,
    LLMProcessingError,
)
from eval.answers import ask_agent, ask_rag, collect_answers
from eval.schemas import EvalDataset, Reply
from modules.rag.schemas import RagContext
from modules.telegram.templates import UI
from tests.helpers import eval_case


@pytest.fixture
def dataset() -> EvalDataset:
    """Two questions.

    Returns:
        The dataset.
    """
    cases = [eval_case(id="brakes"), eval_case(id="tires")]
    return EvalDataset.model_validate({"cases": cases})


@pytest.fixture
def find(mocker: MockerFixture) -> AsyncMock:
    """Replace the note search of /rag.

    Returns:
        Mock that finds one note.
    """
    context = RagContext(found=["Brakes.md"], sources=["Brakes.md"], text="$4,200")
    return mocker.patch("eval.answers.find_context", return_value=context)


@pytest.fixture
def generate(mocker: MockerFixture) -> AsyncMock:
    """Replace the model of /rag.

    Returns:
        Mock that always gives the same answer.
    """
    return mocker.patch(
        "eval.answers.generate_rag_response", return_value="It's $4,200"
    )


def _graph(**behaviour: Any) -> AsyncMock:
    """Build a fake agent graph.

    Args:
        **behaviour: What its ainvoke returns or raises.

    Returns:
        Mock with the methods the eval uses.
    """
    return AsyncMock(ainvoke=AsyncMock(**behaviour))


async def test_rag_answer(find: AsyncMock, generate: AsyncMock) -> None:
    """The judge will see the same notes the model got."""
    reply = await ask_rag("How much?")

    assert reply == Reply(text="It's $4,200", notes="$4,200")
    find.assert_awaited_once_with("How much?")
    generate.assert_awaited_once_with(query="How much?", context="$4,200")


async def test_rag_without_notes(find: AsyncMock, generate: AsyncMock) -> None:
    """Without notes the user gets a fixed message and the model is not asked."""
    find.return_value = RagContext(found=[], sources=[], text="")

    assert await ask_rag("Dog?") == Reply(text=UI.RAG_NO_NOTES, notes="")
    generate.assert_not_awaited()


async def test_agent_answer() -> None:
    """The last message is the answer; the notes are what the tools returned."""
    messages = [
        HumanMessage("How much?"),
        AIMessage("Let me look"),
        ToolMessage("- Brakes.md", tool_call_id="1"),
        AIMessage(""),
        ToolMessage("Cost: $4,200", tool_call_id="2"),
        AIMessage("It's $4,200"),
    ]
    graph = _graph(return_value={"messages": messages})

    reply = await ask_agent(graph, "How much?")

    assert reply == Reply(text="It's $4,200", notes="- Brakes.md\n\nCost: $4,200")
    state, config = graph.ainvoke.await_args.args
    assert state["messages"][0].text == "How much?"
    assert config == {"recursion_limit": settings.AGENT_RECURSION_LIMIT}


async def test_looping_agent_is_a_known_failure() -> None:
    """A run out of steps is reported the way the bot reports it."""
    with pytest.raises(AgentLoopError):
        await ask_agent(_graph(side_effect=GraphRecursionError), "How much?")


@pytest.mark.usefixtures("find", "generate")
async def test_every_question_is_asked_in_every_run(dataset: EvalDataset) -> None:
    """Both systems answer all questions as many times as asked."""
    graph = _graph(return_value={"messages": [AIMessage("$4,200")]})

    answers = await collect_answers(dataset, graph, runs=2)

    assert [(a.run, a.case_id, a.system) for a in answers] == [
        (1, "brakes", "rag"),
        (1, "brakes", "agent"),
        (1, "tires", "rag"),
        (1, "tires", "agent"),
        (2, "brakes", "rag"),
        (2, "brakes", "agent"),
        (2, "tires", "rag"),
        (2, "tires", "agent"),
    ]
    assert {a.text for a in answers} == {"It's $4,200", "$4,200"}
    assert all(a.error is None and a.seconds >= 0 for a in answers)


@pytest.mark.usefixtures("find")
async def test_failure_is_recorded(dataset: EvalDataset, generate: AsyncMock) -> None:
    """A failed answer stays in the results, and the run goes on."""
    generate.side_effect = [LLMProcessingError("too slow"), "It's $4,200"]
    graph = _graph(return_value={"messages": [AIMessage("$4,200")]})

    failed, _, answered, _ = await collect_answers(dataset, graph, runs=1)

    assert (failed.text, failed.error) == (None, "LLMProcessingError: too slow")
    assert (answered.text, answered.error) == ("It's $4,200", None)


@pytest.mark.usefixtures("find", "generate")
async def test_unavailable_model_stops_the_run(dataset: EvalDataset) -> None:
    """A model that is switched off must not look like a bad agent."""
    graph = _graph(side_effect=AgentModelUnavailableError("no connection"))

    with pytest.raises(AgentModelUnavailableError):
        await collect_answers(dataset, graph, runs=1)
