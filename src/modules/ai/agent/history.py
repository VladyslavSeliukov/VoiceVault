from langchain_core.messages import AnyMessage, BaseMessage, HumanMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately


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
