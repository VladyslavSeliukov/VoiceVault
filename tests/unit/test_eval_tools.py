from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, tool
from pytest_mock import MockerFixture

from eval.dataset.schemas import EvalDataset
from eval.harness.progress import resume
from eval.tools.choices import (
    choose_tools,
    first_tool_call,
    format_tools,
    measure_tools,
)
from eval.tools.schemas import ToolChoice, ToolMetrics, ToolsReport
from modules.ai.agent.graph import AgentGraph, build_agent_graph
from tests.helpers import eval_case
from tests.unit.test_agent_graph import ScriptedChatModel

JULY = {"date_from": date(2026, 7, 1), "date_to": date(2026, 7, 31)}


@tool
def search_notes(query: str) -> str:
    """Fail the test: the eval must stop before any tool runs."""
    pytest.fail(f"the tool ran with {query!r}")


def _call(name: str, **args: Any) -> AIMessage:
    """Return a model reply that calls one tool."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


def _graph(*replies: AIMessage) -> AgentGraph:
    """Return an agent whose model gives these replies in turn."""
    tools: list[BaseTool] = [search_notes]
    return build_agent_graph(ScriptedChatModel(replies=list(replies)), tools)


@pytest.fixture
def report() -> ToolsReport:
    """Report of a run that has just started.

    Returns:
        The report without calls.
    """
    return ToolsReport(
        created_at=datetime.now(UTC),
        commit="abc1234",
        usage=[],
        metrics=[],
        choices=[],
    )


@pytest.fixture
def _single_run(mocker: MockerFixture) -> None:
    """Ask every question once: the fake model has one reply."""
    mocker.patch("eval.tools.choices.RUNS", 1)


def _dataset(**changes: Any) -> EvalDataset:
    """Return a dataset with one question, with some fields replaced."""
    return EvalDataset.model_validate({"cases": [eval_case(**changes)]})


async def test_first_call_is_returned_without_running_it() -> None:
    """Of several calls the first counts, and the tool is never executed."""
    reply = AIMessage(
        "",
        tool_calls=[
            {"name": "search_notes", "args": {"query": "brakes"}, "id": "1"},
            {"name": "get_note", "args": {"filename": "a.md"}, "id": "2"},
        ],
    )

    call = await first_tool_call(_graph(reply), "How much?")

    assert call is not None
    assert (call["name"], call["args"]) == ("search_notes", {"query": "brakes"})


async def test_answer_without_a_tool() -> None:
    """An agent that answers from its head has made no call."""
    assert await first_tool_call(_graph(AIMessage("$4,200")), "How much?") is None


@pytest.mark.parametrize(
    ("expected", "arguments", "right"),
    [
        (None, {}, True),
        (None, {"tags": []}, True),
        (None, {"tags": ["car"]}, False),
        (None, {"date_from": "2026-07-01"}, False),
        (JULY, {"date_from": "2026-07-01", "date_to": "2026-07-31"}, True),
        (JULY, {"date_from": "2026-07-01"}, False),
        (JULY, {"date_from": "2026-06-01", "date_to": "2026-06-30"}, False),
        (JULY, {"date_from": "July", "date_to": "2026-07-31"}, False),
        (
            JULY,
            {"date_from": "2026-07-01", "date_to": "2026-07-31", "tags": ["work"]},
            False,
        ),
        ({"tags": ["car", "work"]}, {"tags": ["work", "car"]}, True),
        ({"tags": ["car"]}, {}, False),
    ],
)
@pytest.mark.usefixtures("_single_run")
async def test_filters(
    expected: dict[str, Any] | None,
    arguments: dict[str, Any],
    right: bool,
    report: ToolsReport,
    tmp_path: Path,
) -> None:
    """Filters must be exactly the expected ones, invalid ones never match."""
    dataset = _dataset(expected_filters=expected)
    graph = _graph(_call("search_notes", query="outage", **arguments))

    await choose_tools(dataset, graph, "qwen", report, tmp_path / "tools.json")

    [choice] = report.choices
    assert choice.right_tool
    assert choice.right_filters is right


@pytest.mark.parametrize(
    ("expected_tool", "reply", "right_tool", "right_filters"),
    [
        ("search_notes", _call("get_note", filename="a.md"), False, False),
        ("search_notes", AIMessage("$4,200"), False, False),
        ("get_note", _call("get_note", filename="a.md"), True, None),
        ("get_note", _call("search_notes", query="a"), False, None),
    ],
)
@pytest.mark.usefixtures("_single_run")
async def test_tool(
    expected_tool: str,
    reply: AIMessage,
    right_tool: bool,
    right_filters: bool | None,
    report: ToolsReport,
    tmp_path: Path,
) -> None:
    """Without the expected search its filters are wrong too."""
    dataset = _dataset(expected_tool=expected_tool)

    graph = _graph(reply)
    await choose_tools(dataset, graph, "qwen", report, tmp_path / "tools.json")

    [choice] = report.choices
    assert (choice.right_tool, choice.right_filters) == (right_tool, right_filters)


async def test_every_question_is_asked_in_every_run(
    report: ToolsReport, tmp_path: Path
) -> None:
    """Both runs of a model are recorded under its name."""
    graph = _graph(_call("search_notes", query="a"), AIMessage("$4,200"))

    await choose_tools(_dataset(), graph, "qwen", report, tmp_path / "tools.json")

    assert [(c.model, c.run, c.tool) for c in report.choices] == [
        ("qwen", 1, "search_notes"),
        ("qwen", 2, None),
    ]


async def test_stopped_run_is_continued(report: ToolsReport, tmp_path: Path) -> None:
    """The second model starts where the first try was stopped.

    The fake model stops the run when it has no reply left.
    """
    progress = tmp_path / "tools.json"
    calls = [_call("search_notes", query=query) for query in ("a", "b", "c", "d")]
    await choose_tools(_dataset(), _graph(*calls[:2]), "qwen", report, progress)
    with pytest.raises(IndexError):
        await choose_tools(_dataset(), _graph(calls[2]), "claude", report, progress)

    continued = resume(progress, report.model_copy(update={"choices": []}))
    assert len(continued.choices) == 3
    await choose_tools(_dataset(), _graph(), "qwen", continued, progress)
    await choose_tools(_dataset(), _graph(calls[3]), "claude", continued, progress)

    assert [(c.model, c.run, c.arguments["query"]) for c in continued.choices] == [
        ("qwen", 1, "a"),
        ("qwen", 2, "b"),
        ("claude", 1, "c"),
        ("claude", 2, "d"),
    ]


def test_metrics_are_averaged_per_model_and_run() -> None:
    """Questions with and without expected filters have shares of their own."""
    cases = [
        eval_case(id="july", expected_filters=JULY),
        eval_case(id="brakes"),
        eval_case(id="tires"),
        eval_case(id="open", expected_tool="get_note"),
    ]
    dataset = EvalDataset.model_validate({"cases": cases})

    def choice(
        run: int, case_id: str, right_tool: bool, right_filters: bool | None
    ) -> ToolChoice:
        """Return one choice of Qwen."""
        return ToolChoice(
            run=run,
            model="qwen",
            case_id=case_id,
            tool="search_notes",
            arguments={},
            right_tool=right_tool,
            right_filters=right_filters,
        )

    choices = [
        choice(1, "july", True, True),
        choice(1, "brakes", True, True),
        choice(1, "tires", True, False),
        choice(1, "open", False, None),
        choice(2, "july", True, False),
        choice(2, "brakes", True, True),
        choice(2, "tires", True, True),
        choice(2, "open", True, None),
    ]

    assert [
        (m.model, m.run, m.tool_accuracy, m.filters_set, m.filters_not_invented)
        for m in measure_tools(dataset, choices)
    ] == [("qwen", 1, 0.75, 1, 0.5), ("qwen", 2, 1, 0, 1)]


def test_format_tools() -> None:
    """The table has a line per model with the average of its runs."""

    def row(model: str, run: int, tool_accuracy: float) -> ToolMetrics:
        """Return one row of metrics."""
        return ToolMetrics(
            model=model,
            run=run,
            tool_accuracy=tool_accuracy,
            filters_set=0.5,
            filters_not_invented=1,
        )

    rows = [row("qwen", 1, 0.9), row("qwen", 2, 1), row("claude", 1, 1)]

    assert [line.split() for line in format_tools(rows).splitlines()] == [
        ["model", "right", "tool", "filters", "set", "none", "invented"],
        ["qwen", "95%", "(90-100)", "50%", "100%"],
        ["claude", "100%", "50%", "100%"],
    ]
