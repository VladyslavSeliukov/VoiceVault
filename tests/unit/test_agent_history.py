from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from modules.ai.agent.history import current_question, fit_history

LONG = "x" * 400  # about 100 tokens by the length-based estimate


def _tool_turn(question: str, result: str) -> list[AnyMessage]:
    """Build one question answered after a single tool call.

    Args:
        question: Text of the question.
        result: Text the tool returned.

    Returns:
        The turn's messages: question, tool call, tool result, answer.
    """
    call = AIMessage(
        "", tool_calls=[{"name": "get_note", "args": {}, "id": f"call-{question}"}]
    )
    return [
        HumanMessage(question),
        call,
        ToolMessage(result, tool_call_id=f"call-{question}"),
        AIMessage(f"answer to {question}"),
    ]


def test_short_history_is_sent_whole() -> None:
    """Verifies nothing is dropped while the dialog fits the budget."""
    messages = [*_tool_turn("q1", "note"), HumanMessage("q2")]

    assert fit_history(messages, max_tokens=1000) == messages


def test_oldest_turns_are_dropped_first() -> None:
    """Verifies the kept part is the newest one and starts with a question."""
    messages = [*_tool_turn("q1", LONG), *_tool_turn("q2", LONG), HumanMessage("q3")]

    kept = fit_history(messages, max_tokens=150)

    assert [m.content for m in kept] == ["q2", "", LONG, "answer to q2", "q3"]


def test_tool_result_is_never_sent_without_its_call() -> None:
    """Verifies a budget ending inside a tool turn drops the whole turn."""
    messages = [*_tool_turn("q1", LONG), HumanMessage("q2")]
    budget = count_tokens_approximately(messages[2:])  # fits from the tool result

    kept = fit_history(messages, max_tokens=budget)

    assert kept == [messages[-1]]


def test_current_question_is_kept_even_over_budget() -> None:
    """Verifies a run too big for the budget still reaches the model whole."""
    messages = [*_tool_turn("q1", "note"), *_tool_turn("q2", LONG * 10)[:3]]

    kept = fit_history(messages, max_tokens=50)

    assert kept == messages[4:]


def test_empty_history_stays_empty() -> None:
    """Verifies an empty thread gives an empty history, not an error."""
    assert fit_history([], max_tokens=100) == []


def test_history_without_a_question_has_no_question_text() -> None:
    """Verifies a history with no HumanMessage gives an empty question."""
    assert current_question([AIMessage("hello")]) == ""
