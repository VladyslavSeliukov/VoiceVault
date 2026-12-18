from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately

# Name of the tool whose results are graded. Kept as a string, so the graph
# does not import the tools and their database clients; a test checks it
# still matches the real tool.
SEARCH_TOOL_NAME = "search_notes"


def fit_history(messages: list[AnyMessage], max_tokens: int) -> list[BaseMessage]:
    """Keep the newest part of the conversation that fits the model's budget.

    Old turns are dropped from the start, and the kept part always begins with
    a question, so a tool result is never sent without the call that asked for
    it. The current question and its tool results are kept even when they alone
    are over budget, because the model cannot answer without them.

    Tokens are estimated from the text length, not counted by the model's
    tokenizer, so the budget should leave a margin.

    Args:
        messages: The whole conversation stored for the thread.
        max_tokens: Most tokens the kept messages may take.

    Returns:
        The messages to send to the model, oldest first.
    """
    trimmed = trim_messages(
        messages,
        max_tokens=max_tokens,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
    )
    if trimmed:
        return trimmed

    current = max(
        (i for i, message in enumerate(messages) if isinstance(message, HumanMessage)),
        default=0,
    )
    return list(messages[current:])


def current_question(messages: list[AnyMessage]) -> str:
    """Find the text of the question the agent is answering now.

    Args:
        messages: Conversation history.

    Returns:
        The text of the last HumanMessage, or an empty string if there is none.
    """
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.text
    return ""


def latest_searches(messages: list[AnyMessage]) -> tuple[list[str], list[ToolMessage]]:
    """Collect the searches of the latest tools step and the queries behind them.

    The latest step is the run of ToolMessages at the end of the history; the
    AIMessage right before it holds the calls with their arguments. A search
    that failed on invalid arguments is left out: it found nothing to judge.

    Args:
        messages: Conversation history.

    Returns:
        The queries and the results of the successful searches, oldest first.
        Both lists are empty if the latest step ran no successful search.
    """
    results: list[ToolMessage] = []
    calls: AIMessage | None = None
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            calls = message if isinstance(message, AIMessage) else None
            break
        if message.name == SEARCH_TOOL_NAME and message.status == "success":
            results.append(message)
    results.reverse()

    ids = {result.tool_call_id for result in results}
    queries = [
        str(call["args"].get("query", ""))
        for call in (calls.tool_calls if calls else [])
        if call["id"] in ids
    ]
    return queries, results
