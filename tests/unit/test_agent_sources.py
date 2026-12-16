from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from modules.agent.sources import collect_sources

QUESTION_ID = "ask-2"


def _found(*filenames: str) -> ToolMessage:
    """Build the result of a search_notes call.

    Args:
        *filenames: Paths of the notes the search returned.

    Returns:
        Tool message carrying the paths as its artifact.
    """
    return ToolMessage(
        "hits", tool_call_id="call", name="search_notes", artifact=list(filenames)
    )


def _opened(filename: str) -> ToolMessage:
    """Build the result of a successful get_note call.

    Args:
        filename: Name of the note that was read.

    Returns:
        Tool message carrying the filename as its artifact.
    """
    return ToolMessage(
        "body", tool_call_id="call", name="get_note", artifact=[filename]
    )


def _run(*tool_results: ToolMessage) -> list[AnyMessage]:
    """Build a dialog whose last question used the given tool results.

    The earlier question opened "old.md", which must never leak into the
    sources of the current one.

    Args:
        *tool_results: Tool messages of the current question's run.

    Returns:
        Conversation history ending with the answer.
    """
    return [
        HumanMessage("first", id="ask-1"),
        _opened("old.md"),
        AIMessage("first answer"),
        HumanMessage("second", id=QUESTION_ID),
        *tool_results,
        AIMessage("second answer"),
    ]


def test_opened_notes_are_the_sources() -> None:
    """Verifies notes only found by search are left out once one was opened."""
    messages = _run(_found("a.md", "b.md", "c.md"), _opened("b.md"))

    assert collect_sources(messages, QUESTION_ID) == ["b.md"]


def test_found_notes_are_the_sources_when_none_was_opened() -> None:
    """Verifies an answer built from search results alone lists what was found."""
    messages = _run(_found("a.md", "b.md"))

    assert collect_sources(messages, QUESTION_ID) == ["a.md", "b.md"]


def test_repeated_notes_are_listed_once_in_order() -> None:
    """Verifies a note seen twice is listed once, where it first appeared."""
    messages = _run(_found("b.md", "a.md"), _found("a.md", "c.md"))

    assert collect_sources(messages, QUESTION_ID) == ["b.md", "a.md", "c.md"]


def test_note_that_failed_to_open_is_not_a_source() -> None:
    """Verifies a get_note error, which has no artifact, adds nothing."""
    failed = ToolMessage(
        "not found", tool_call_id="call", name="get_note", status="error"
    )
    messages = _run(_found("a.md"), failed)

    assert collect_sources(messages, QUESTION_ID) == ["a.md"]


def test_answer_without_tools_has_no_sources() -> None:
    """Verifies notes used by earlier questions are not reported again."""
    assert collect_sources(_run(), QUESTION_ID) == []


def test_unknown_question_has_no_sources() -> None:
    """Verifies a question missing from the history yields no sources."""
    assert collect_sources(_run(_opened("a.md")), "ask-404") == []
