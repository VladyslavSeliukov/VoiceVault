from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage

from modules.ai.tools.langchain import get_note_tool, search_notes_tool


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


def collect_sources(messages: list[AnyMessage], question_id: str) -> list[str]:
    """List the notes an answer is based on.

    Notes the agent opened are the sources. If it opened none, the answer came
    from the search results themselves, so the notes it found are listed.
    Only the run of the given question counts, not earlier ones in the dialog.

    Args:
        messages: Conversation history after the question was answered.
        question_id: Id of the question's HumanMessage.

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
    return _filenames(run, get_note_tool.name) or _filenames(
        run, search_notes_tool.name
    )
