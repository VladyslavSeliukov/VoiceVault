from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage

from modules.ai.agent.history import SEARCH_TOOL_NAME, latest_searches
from modules.ai.tools.langchain import get_note_tool


def _filenames(messages: list[AnyMessage], tool_name: str) -> list[str]:
    """Collect the filenames one tool reported, in the order it reported them.

    A failed call has no artifact, so a note that could not be read is skipped.

    Args:
        messages: Messages of one question's run.
        tool_name: Name of the tool whose results to read.

    Returns:
        Filenames without repeats.
    """
    names: dict[str, None] = {}
    for message in messages:
        if isinstance(message, ToolMessage) and message.name == tool_name:
            names.update(dict.fromkeys(message.artifact or []))
    return list(names)


def _last_search_filenames(run: list[AnyMessage]) -> list[str]:
    """Collect the notes found by the last tools step that searched.

    Earlier searches of the same question were rejected by the grader and
    rephrased, so their notes are not what the answer is based on.

    Args:
        run: Messages of one question's run.

    Returns:
        Filenames without repeats, or an empty list if nothing was searched.
    """
    for end in range(len(run), 0, -1):
        _, results = latest_searches(run[:end])
        if results:
            return _filenames(list(results), SEARCH_TOOL_NAME)
    return []


def collect_sources(
    messages: list[AnyMessage], question_id: str, *, relevant: bool
) -> list[str]:
    """List the notes an answer is based on.

    Notes the agent opened are the sources. If it opened none, the answer came
    from the search results themselves, so the notes of the last search are
    listed; earlier searches of the question were rejected and rephrased.
    If the grader rejected the last search too, nothing is listed: an answer
    like "I found no notes" is not based on the notes that did not fit.
    Only the run of the given question counts, not earlier ones in the dialog.

    Args:
        messages: Conversation history after the question was answered.
        question_id: Id of the question's HumanMessage.
        relevant: The grader's last verdict on this question's searches.

    Returns:
        Filenames of the source notes, in the order the agent got them.
    """
    start = next(
        (
            i
            for i, message in enumerate(messages)
            if isinstance(message, HumanMessage) and message.id == question_id
        ),
        len(messages),
    )
    run = messages[start + 1 :]
    opened = _filenames(run, get_note_tool.name)
    if opened or not relevant:
        return opened
    return _last_search_filenames(run)
