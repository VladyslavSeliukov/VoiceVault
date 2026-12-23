from typing import Literal

from core.config import settings
from modules.ai.agent.history import latest_searches
from modules.ai.agent.state import AgentState


def route_after_tools(state: AgentState) -> Literal["grade_documents", "agent"]:
    """Send fresh search results to the grader, everything else to the agent.

    Only the latest tools step counts, so a search that was already graded is
    not graded again. A search that failed on invalid arguments is not graded
    either: the agent has to fix its call, not rephrase the question.

    Args:
        state: Graph state right after the tools node.

    Returns:
        "grade_documents" if the step ran search_notes successfully,
        otherwise "agent".
    """
    _, results = latest_searches(state["messages"])
    return "grade_documents" if results else "agent"


def route_after_grade(state: AgentState) -> Literal["agent", "rewrite_query"]:
    """Let the agent answer, or rephrase the question and search again.

    Args:
        state: Graph state with the grader's verdict.

    Returns:
        "agent" if the results are relevant or the rewrite budget is used up,
        otherwise "rewrite_query".
    """
    if state["relevant"] or state["rewrites"] >= settings.AGENT_MAX_REWRITES:
        return "agent"
    return "rewrite_query"
