from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import AzureChatOpenAI
from langgraph.errors import GraphRecursionError
from pydantic import SecretStr
from pytest_mock import MockerFixture

from core.config import settings
from core.exceptions import (
    AgentLoopError,
    AgentModelUnavailableError,
    LLMProcessingError,
)
from eval.answers.collect import (
    Ask,
    ask_agent,
    ask_rag,
    collect_answers,
    rag_model,
)
from eval.answers.schemas import AnswersReport, Reply, System
from eval.dataset.schemas import EvalCase
from eval.harness.progress import resume
from modules.ai.llm.prompts import RAG_SYSTEM_PROMPT
from modules.rag.schemas import RagContext
from modules.telegram.templates import UI
from tests.helpers import eval_case


@pytest.fixture
def cases() -> list[EvalCase]:
    """Two questions.

    Returns:
        The questions.
    """
    return [EvalCase.model_validate(eval_case(id=one)) for one in ("brakes", "tires")]


@pytest.fixture
def report() -> AnswersReport:
    """Report of a run that has just started.

    Returns:
        The report without answers.
    """
    return AnswersReport(
        created_at=datetime.now(UTC),
        commit="abc1234",
        llm_model="llm",
        embedding_model="embedding",
        answers=[],
    )


@pytest.fixture
def find(mocker: MockerFixture) -> AsyncMock:
    """Replace the note search of /rag.

    Returns:
        Mock that finds one note.
    """
    context = RagContext(found=["Brakes.md"], sources=["Brakes.md"], text="$4,200")
    return mocker.patch("eval.answers.collect.find_context", return_value=context)


@pytest.fixture
def generate(mocker: MockerFixture) -> AsyncMock:
    """Replace the model of /rag.

    Returns:
        Mock that always gives the same answer.
    """
    return mocker.patch(
        "eval.answers.collect.generate_rag_response", return_value="It's $4,200"
    )


def _graph(**behaviour: Any) -> AsyncMock:
    """Build a fake agent graph.

    Args:
        **behaviour: What its ainvoke returns or raises.

    Returns:
        Mock with the methods the eval uses.
    """
    return AsyncMock(ainvoke=AsyncMock(**behaviour))


def _systems(graph: AsyncMock) -> dict[System, Ask[EvalCase]]:
    """Return both systems, the way the eval asks them."""
    return {
        "rag": lambda case: ask_rag(case.question),
        "agent": partial(ask_agent, graph),
    }


async def test_rag_answer(find: AsyncMock, generate: AsyncMock) -> None:
    """The judge will see the same notes the model got."""
    reply = await ask_rag("How much?")

    assert reply == Reply(text="It's $4,200", notes="$4,200")
    find.assert_awaited_once_with("How much?")
    generate.assert_awaited_once_with(query="How much?", context="$4,200")


@pytest.mark.usefixtures("find")
async def test_rag_on_another_model_gets_the_same_prompt(generate: AsyncMock) -> None:
    """Only the model differs, so a comparison of models is fair."""
    model = AsyncMock(ainvoke=AsyncMock(return_value=AIMessage("$4,200, by Claude")))

    reply = await ask_rag("How much?", model)

    assert reply == Reply(text="$4,200, by Claude", notes="$4,200")
    system, question = model.ainvoke.await_args.args[0]
    assert system.text == RAG_SYSTEM_PROMPT.format(context="$4,200")
    assert question.text == "How much?"
    generate.assert_not_awaited()


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("ollama", type(None)),
        ("anthropic", ChatAnthropic),
        ("azure", AzureChatOpenAI),
    ],
)
def test_rag_changes_the_model_only_together_with_the_agent(
    monkeypatch: pytest.MonkeyPatch, provider: str, expected: type
) -> None:
    """By default the eval measures the model the bot really uses."""
    monkeypatch.setattr(settings, "AGENT_PROVIDER", provider)
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr(settings, "AZURE_OPENAI_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr(settings, "AZURE_OPENAI_ENDPOINT", "https://azure.test")
    monkeypatch.setattr(settings, "AZURE_OPENAI_API_VERSION", "2026-01-01")

    assert isinstance(rag_model(), expected)


async def test_rag_without_notes(find: AsyncMock, generate: AsyncMock) -> None:
    """Without notes the user gets a fixed message and the model is not asked."""
    find.return_value = RagContext(found=[], sources=[], text="")

    assert await ask_rag("Dog?") == Reply(text=UI.RAG_NO_NOTES, notes="")
    generate.assert_not_awaited()


async def test_agent_answer(cases: list[EvalCase]) -> None:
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

    reply = await ask_agent(graph, cases[0])

    assert reply == Reply(text="It's $4,200", notes="- Brakes.md\n\nCost: $4,200")
    state, config = graph.ainvoke.await_args.args
    assert state["messages"][0].text == cases[0].question
    assert config["recursion_limit"] == settings.AGENT_RECURSION_LIMIT
    assert config["configurable"]["thread_id"].startswith("eval:brakes:")
    assert "callbacks" not in config


async def test_looping_agent_is_a_known_failure(cases: list[EvalCase]) -> None:
    """A run out of steps is reported the way the bot reports it."""
    with pytest.raises(AgentLoopError):
        await ask_agent(_graph(side_effect=GraphRecursionError), cases[0])


@pytest.mark.usefixtures("find", "generate")
async def test_every_question_is_asked_in_every_run(
    cases: list[EvalCase], report: AnswersReport, tmp_path: Path
) -> None:
    """Both systems answer all questions twice."""
    graph = _graph(return_value={"messages": [AIMessage("$4,200")]})

    await collect_answers(cases, _systems(graph), report, tmp_path / "progress.json")

    assert [(a.run, a.case_id, a.system) for a in report.answers] == [
        (1, "brakes", "rag"),
        (1, "brakes", "agent"),
        (1, "tires", "rag"),
        (1, "tires", "agent"),
        (2, "brakes", "rag"),
        (2, "brakes", "agent"),
        (2, "tires", "rag"),
        (2, "tires", "agent"),
    ]
    texts = {(a.system, a.text) for a in report.answers}
    assert texts == {("rag", "It's $4,200"), ("agent", "$4,200")}
    assert all(a.error is None and a.seconds >= 0 for a in report.answers)


@pytest.mark.usefixtures("find")
async def test_failure_is_recorded(
    cases: list[EvalCase], report: AnswersReport, tmp_path: Path, generate: AsyncMock
) -> None:
    """A failed answer stays in the results, and the run goes on."""
    generate.side_effect = [LLMProcessingError("too slow"), *["It's $4,200"] * 3]
    graph = _graph(return_value={"messages": [AIMessage("$4,200")]})

    await collect_answers(cases, _systems(graph), report, tmp_path / "progress.json")

    failed, answered = report.answers[0], report.answers[2]
    assert (failed.text, failed.error) == (None, "LLMProcessingError: too slow")
    assert (answered.text, answered.error) == ("It's $4,200", None)


@pytest.mark.usefixtures("find", "generate")
async def test_stopped_run_is_continued(
    cases: list[EvalCase], report: AnswersReport, tmp_path: Path
) -> None:
    """Nothing answered before the stop is lost or asked again.

    The run is stopped by a model that is switched off, which must not look like
    a bad agent either.
    """
    progress = tmp_path / "progress.json"
    state = {"messages": [AIMessage("$4,200")]}
    graph = _graph(side_effect=[state, AgentModelUnavailableError("no connection")])
    with pytest.raises(AgentModelUnavailableError):
        await collect_answers(
            cases, _systems(graph), report.model_copy(deep=True), progress
        )

    continued = resume(progress, report)
    assert [(a.case_id, a.system) for a in continued.answers] == [
        ("brakes", "rag"),
        ("brakes", "agent"),
        ("tires", "rag"),
    ]

    graph = _graph(return_value=state)
    await collect_answers(cases, _systems(graph), continued, progress)
    assert len(continued.answers) == 8
    assert graph.ainvoke.await_count == 3


async def test_dialog_is_timed_by_its_last_answer(
    cases: list[EvalCase], report: AnswersReport, tmp_path: Path
) -> None:
    """The user waits for one answer at a time, not for the whole dialog."""
    reply = Reply(text="Ron", notes="", seconds=12.34, dialog=["User: Who?"])

    async def ask(case: EvalCase) -> Reply:
        """Return a reply that has measured itself."""
        return reply

    await collect_answers(cases[:1], {"agent": ask}, report, tmp_path / "progress")

    assert {(a.seconds, *a.dialog) for a in report.answers} == {(12.3, "User: Who?")}
