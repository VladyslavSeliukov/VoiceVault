from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import add_messages


class AgentState(TypedDict):
    """State shared by every node of the agent graph.

    The fields other than messages belong to one question and are reset when
    the next question starts, see new_question.

    Attributes:
        messages: Conversation history; new messages are appended, not replaced.
        rewrites: How many times the agent has rephrased the search query.
        relevant: The grader's verdict on the latest search results.
        grade_reason: Why the grader gave that verdict.
        rewritten_query: A rephrased query the agent should search with next, or
            None when there is none to use.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    rewrites: int
    relevant: bool
    grade_reason: str
    rewritten_query: str | None


def new_question(question: HumanMessage) -> AgentState:
    """Build the graph input that starts a new question in a conversation.

    The per-question fields start from scratch, so the rewrite budget and the
    last verdict of the previous question do not carry over to this one.

    Args:
        question: The user's question.

    Returns:
        State update with the question and fresh per-question fields.
    """
    return {
        "messages": [question],
        "rewrites": 0,
        "relevant": False,
        "grade_reason": "",
        "rewritten_query": None,
    }
