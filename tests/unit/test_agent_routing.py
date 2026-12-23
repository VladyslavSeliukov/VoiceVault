from typing import Literal

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from pytest_mock import MockerFixture

from core.config import settings
from modules.ai.agent.history import SEARCH_TOOL_NAME
from modules.ai.agent.routing import route_after_grade, route_after_tools
from modules.ai.agent.state import AgentState, new_question
from modules.ai.tools.langchain import search_notes_tool


def _result(name: str, status: Literal["success", "error"] = "success") -> ToolMessage:
    """Build the result of one tool call.

    Args:
        name: Tool that produced it.
        status: Whether the call worked.

    Returns:
        A ToolMessage as the tools node would add it.
    """
    return ToolMessage("result", tool_call_id=f"call-{name}", name=name, status=status)


def _after_tools(*messages: AnyMessage) -> AgentState:
    """Build the state right after a tools step.

    Args:
        *messages: Messages that follow the question, oldest first.

    Returns:
        Graph state with the question and those messages.
    """
    state = new_question(HumanMessage("q"))
    state["messages"] = [*state["messages"], *messages]
    return state


def _graded(*, relevant: bool, rewrites: int) -> AgentState:
    """Build the state right after the grader gave its verdict.

    Args:
        relevant: The grader's verdict.
        rewrites: Rewrites already spent on this question.

    Returns:
        Graph state with that verdict and counter.
    """
    state = new_question(HumanMessage("q"))
    state["relevant"] = relevant
    state["rewrites"] = rewrites
    return state


def test_search_tool_name_matches_the_real_tool() -> None:
    """Verifies renaming the tool cannot silently switch grading off."""
    assert search_notes_tool.name == SEARCH_TOOL_NAME


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        ([_result("search_notes")], "grade_documents"),
        ([_result("get_note")], "agent"),
        ([_result("list_tags")], "agent"),
        ([_result("get_note"), _result("search_notes")], "grade_documents"),
        ([_result("search_notes", status="error")], "agent"),
    ],
    ids=["search", "get_note", "list_tags", "search_among_others", "failed_search"],
)
def test_route_after_tools_grades_only_successful_searches(
    results: list[ToolMessage], expected: str
) -> None:
    """Verifies which tool steps go to the grader.

    Args:
        results: ToolMessages of the latest tools step.
        expected: Node the graph should go to.
    """
    calls = AIMessage("", tool_calls=[])

    assert route_after_tools(_after_tools(calls, *results)) == expected


def test_route_after_tools_ignores_searches_of_earlier_steps() -> None:
    """Verifies an already graded search does not send a later get_note to grading."""
    state = _after_tools(
        AIMessage("", tool_calls=[]),
        _result("search_notes"),
        AIMessage("", tool_calls=[]),
        _result("get_note"),
    )

    assert route_after_tools(state) == "agent"


@pytest.mark.parametrize(
    ("relevant", "rewrites", "expected"),
    [
        (True, 0, "agent"),
        (False, 0, "rewrite_query"),
        (False, 1, "rewrite_query"),
        (False, 2, "agent"),
        (True, 2, "agent"),
    ],
    ids=["relevant", "first_miss", "second_miss", "budget_used", "relevant_at_limit"],
)
def test_route_after_grade_rewrites_until_the_budget_is_used(
    relevant: bool, rewrites: int, expected: str
) -> None:
    """Verifies the routing with the default budget of two rewrites.

    Args:
        relevant: The grader's verdict.
        rewrites: Rewrites already spent.
        expected: Node the graph should go to.
    """
    assert settings.AGENT_MAX_REWRITES == 2

    assert route_after_grade(_graded(relevant=relevant, rewrites=rewrites)) == expected


def test_route_after_grade_follows_a_bigger_budget(mocker: MockerFixture) -> None:
    """Verifies the limit comes from settings, not from a number in the code."""
    mocker.patch.object(settings, "AGENT_MAX_REWRITES", 5)

    assert route_after_grade(_graded(relevant=False, rewrites=4)) == "rewrite_query"
    assert route_after_grade(_graded(relevant=False, rewrites=5)) == "agent"


def test_route_after_grade_never_rewrites_with_zero_budget(
    mocker: MockerFixture,
) -> None:
    """Verifies AGENT_MAX_REWRITES=0 keeps grading but turns rewriting off."""
    mocker.patch.object(settings, "AGENT_MAX_REWRITES", 0)

    assert route_after_grade(_graded(relevant=False, rewrites=0)) == "agent"
