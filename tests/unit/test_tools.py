from datetime import UTC, date, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from core.config import settings
from core.exceptions import DatabaseError, NoteNotFoundError, VaultIOError
from modules.ai.budget import CUT_MARK, estimate_tokens
from modules.ai.tools import core
from modules.ai.tools.langchain import (
    create_note_tool,
    get_note_tool,
    list_tags_tool,
    search_notes_tool,
)
from modules.ai.tools.schemas import CreatedNote
from modules.vector.schemas import NoteHit

NOTE_ARGS = {"title": "Gym plan", "summary": "Go three times a week."}
RUN_CONFIG: RunnableConfig = {
    "configurable": {"thread_id": "tg-42", "source": "2026-12-05_1432_a8f3.md"}
}


@pytest.fixture
def mock_embedding(mocker: Any) -> AsyncMock:
    """Replace the embedding model.

    Returns:
        Mock that takes the query and returns its vector.
    """
    mock: AsyncMock = mocker.patch(
        "modules.ai.tools.core.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1, 0.2],
    )
    return mock


@pytest.fixture
def mock_qdrant_search(mocker: Any, mock_embedding: AsyncMock) -> AsyncMock:
    """Replace the vector search and the embedding of the query.

    Returns:
        Mock that takes the vector and the filters and returns the hits.
    """
    mock: AsyncMock = mocker.patch(
        "modules.ai.tools.core.qdrant.search_notes",
        new_callable=AsyncMock,
        return_value=[],
    )
    return mock


@pytest.fixture
def mock_read_note(mocker: Any) -> AsyncMock:
    mock: AsyncMock = mocker.patch(
        "modules.ai.tools.core.read_note_content",
        new_callable=AsyncMock,
        return_value="gym body",
    )
    return mock


@pytest.fixture
def mock_transcript(mocker: Any) -> AsyncMock:
    """Replace the raw transcript of the note.

    Returns:
        Mock that takes the note's text and returns the transcript.
    """
    mock: AsyncMock = mocker.patch(
        "modules.ai.tools.core.read_raw_transcript",
        new_callable=AsyncMock,
        return_value="squats with Anna",
    )
    return mock


@pytest.fixture
def mock_get_all_tags(mocker: Any) -> AsyncMock:
    mock: AsyncMock = mocker.patch(
        "modules.ai.tools.core.get_all_tags",
        new_callable=AsyncMock,
        return_value=["health", "work"],
    )
    return mock


@pytest.fixture
def mock_session_factory(mocker: Any) -> MagicMock:
    """Replace the tool's session factory with one yielding a fake session.

    `factory()` returns an async context manager whose `__aenter__` gives
    the session, so tests can check which session was used and that
    `__aexit__` closed it.

    Returns:
        The patched session factory.
    """
    factory: MagicMock = mocker.patch("modules.ai.tools.langchain.AsyncSessionLocal")
    factory.return_value.__aenter__.return_value = MagicMock(name="session")
    return factory


async def _call_as_model(
    tool: BaseTool, args: dict[str, Any], config: RunnableConfig | None = None
) -> ToolMessage:
    """Invoke a tool the way an agent does, with a tool call from the model.

    Args:
        tool: The tool to invoke.
        args: Arguments as the model sent them, before validation.
        config: Run config the agent would pass along, if any.

    Returns:
        The tool message that would go back to the model.
    """
    message = await tool.ainvoke(
        {"type": "tool_call", "id": "call_1", "name": tool.name, "args": args},
        config=config,
    )
    assert isinstance(message, ToolMessage)
    return message


async def test_core_converts_days_to_half_open_utc_range(
    mock_qdrant_search: AsyncMock,
) -> None:
    await core.search_notes(
        "gym", tags=["health"], date_from=date(2026, 11, 1), date_to=date(2026, 11, 30)
    )

    mock_qdrant_search.assert_awaited_once_with(
        [0.1, 0.2],
        tags=["health"],
        date_from=datetime(2026, 11, 1, tzinfo=UTC),
        date_to=datetime(2026, 12, 1, tzinfo=UTC),
        limit=5,
    )


async def test_core_without_dates_passes_no_range(
    mock_qdrant_search: AsyncMock,
) -> None:
    await core.search_notes("gym")

    kwargs = mock_qdrant_search.call_args.kwargs
    assert kwargs["date_from"] is None
    assert kwargs["date_to"] is None


async def test_tool_parses_model_arguments(mock_qdrant_search: AsyncMock) -> None:
    await search_notes_tool.ainvoke({
        "query": "gym",
        "date_from": "2026-11-01",
        "date_to": "2026-11-30",
    })

    kwargs = mock_qdrant_search.call_args.kwargs
    assert kwargs["date_from"] == datetime(2026, 11, 1, tzinfo=UTC)
    assert kwargs["date_to"] == datetime(2026, 12, 1, tzinfo=UTC)


async def test_tool_formats_hits_as_text(mock_qdrant_search: AsyncMock) -> None:
    mock_qdrant_search.return_value = [
        NoteHit(
            filepath="gym.md",
            score=0.812,
            tags=["health", "sport"],
            created_at=datetime(2026, 11, 12, 18, 30, tzinfo=UTC),
            snippet="Leg day, new squat record.",
        ),
        NoteHit(filepath="legacy.md", score=0.5),
    ]

    result = await search_notes_tool.ainvoke({"query": "gym"})

    assert result == (
        "- gym.md | created: 2026-11-12 | tags: health, sport | score: 0.81\n"
        "  Leg day, new squat record.\n"
        "- legacy.md | created: unknown | tags: none | score: 0.50"
    )


async def test_tool_reports_empty_result(mock_qdrant_search: AsyncMock) -> None:
    result = await search_notes_tool.ainvoke({"query": "gym"})

    assert result == "No matching notes found."


async def test_search_tool_reports_found_paths_as_artifact(
    mock_qdrant_search: AsyncMock,
) -> None:
    """Verifies found paths reach the code but stay out of the model's text."""
    mock_qdrant_search.return_value = [
        NoteHit(filepath="gym.md", score=0.8),
        NoteHit(filepath="work/plan.md", score=0.6),
    ]

    message = await _call_as_model(search_notes_tool, {"query": "gym"})

    assert message.artifact == ["gym.md", "work/plan.md"]
    assert isinstance(message.content, str)
    assert message.content.startswith("- gym.md |")


async def test_search_tool_reports_no_paths_when_nothing_matched(
    mock_qdrant_search: AsyncMock,
) -> None:
    """Verifies an empty search leaves an empty artifact."""
    message = await _call_as_model(search_notes_tool, {"query": "gym"})

    assert message.artifact == []


async def test_tool_reports_invalid_args_to_model(
    mock_qdrant_search: AsyncMock,
) -> None:
    message = await _call_as_model(
        search_notes_tool, {"query": "gym", "tags": "work", "limit": 500}
    )

    assert message.status == "error"
    assert message.content == (
        "Invalid arguments: tags: Input should be a valid list; "
        "limit: Input should be less than or equal to 20. "
        "Fix them and call the tool again."
    )
    mock_qdrant_search.assert_not_awaited()


@pytest.mark.parametrize("query", ["", " \n"], ids=["empty", "blank"])
async def test_search_tool_rejects_a_query_without_words(
    query: str, mock_embedding: AsyncMock, mock_qdrant_search: AsyncMock
) -> None:
    """Verifies the model is asked for a query, and nothing is searched.

    The vector of an empty text has no dimensions, so Qdrant would fail the run.
    """
    message = await _call_as_model(search_notes_tool, {"query": query, "tags": ["car"]})

    assert message.status == "error"
    assert message.content == (
        "Invalid arguments: query: String should have at least 1 character. "
        "Fix them and call the tool again."
    )
    mock_embedding.assert_not_awaited()
    mock_qdrant_search.assert_not_awaited()


async def test_core_get_note_returns_content(
    mock_read_note: AsyncMock, mock_transcript: AsyncMock
) -> None:
    """Verifies the transcript is not even read unless asked for."""
    assert await core.get_note("Gym.md") == "gym body"

    mock_read_note.assert_awaited_once_with("Gym.md")
    mock_transcript.assert_not_awaited()


@pytest.mark.usefixtures("mock_read_note")
async def test_core_get_note_adds_the_transcript(mock_transcript: AsyncMock) -> None:
    """Verifies the note comes first and its own link is followed."""
    text = await core.get_note("Gym.md", include_raw=True)

    assert text == "gym body\n\nFull transcript:\nsquats with Anna"
    mock_transcript.assert_awaited_once_with("gym body")


@pytest.mark.usefixtures("mock_read_note")
async def test_core_get_note_says_when_there_is_no_transcript(
    mock_transcript: AsyncMock,
) -> None:
    """Verifies the model does not take a missing transcript for a missing fact."""
    mock_transcript.return_value = None

    text = await core.get_note("Gym.md", include_raw=True)

    assert text == f"gym body\n\n{core.NO_TRANSCRIPT}"


@pytest.mark.usefixtures("mock_read_note")
async def test_core_get_note_cuts_a_long_transcript(
    mock_transcript: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies one long recording cannot fill the agent's context window."""
    monkeypatch.setattr(settings, "AGENT_TRANSCRIPT_MAX_TOKENS", 100)
    mock_transcript.return_value = "squats " * 1000

    text = await core.get_note("Gym.md", include_raw=True)

    assert text.startswith("gym body")
    assert text.endswith(CUT_MARK)
    assert estimate_tokens(text) < 110


async def test_core_get_note_raises_when_missing(mock_read_note: AsyncMock) -> None:
    mock_read_note.return_value = None

    with pytest.raises(NoteNotFoundError):
        await core.get_note("Nope.md")


async def test_get_note_tool_returns_content(mock_read_note: AsyncMock) -> None:
    message = await _call_as_model(get_note_tool, {"filename": "Gym.md"})

    assert message.status == "success"
    assert message.content == "gym body"
    assert message.artifact == ["Gym.md"]


@pytest.mark.usefixtures("mock_read_note", "mock_transcript")
async def test_get_note_tool_passes_include_raw() -> None:
    """Verifies the model's choice reaches the vault; the source is still the note."""
    message = await _call_as_model(
        get_note_tool, {"filename": "Gym.md", "include_raw": True}
    )

    assert message.content == "gym body\n\nFull transcript:\nsquats with Anna"
    assert message.artifact == ["Gym.md"]


def test_get_note_schema_explains_the_transcript() -> None:
    """Verifies the model is told when to ask for the transcript, but need not."""
    function = convert_to_openai_tool(get_note_tool)["function"]

    assert "include_raw=true" in function["description"]
    assert (
        "transcript"
        in function["parameters"]["properties"]["include_raw"]["description"]
    )
    assert function["parameters"]["required"] == ["filename"]


async def test_get_note_tool_reports_missing_note(mock_read_note: AsyncMock) -> None:
    mock_read_note.return_value = None

    message = await _call_as_model(get_note_tool, {"filename": "Nope.md"})

    assert message.status == "error"
    assert message.content == (
        "Note 'Nope.md' not found. Call search_notes to get exact filenames."
    )
    assert message.artifact is None


async def test_get_note_tool_reports_missing_filename(
    mock_read_note: AsyncMock,
) -> None:
    message = await _call_as_model(get_note_tool, {})

    assert message.status == "error"
    assert message.content == (
        "Invalid arguments: filename: Field required. Fix them and call the tool again."
    )
    mock_read_note.assert_not_awaited()


def test_tool_schema_exposes_descriptions_to_model() -> None:
    function = convert_to_openai_tool(search_notes_tool)["function"]
    schema = function["parameters"]

    assert function["name"] == "search_notes"
    assert "voice notes" in function["description"]
    assert set(schema["properties"]) == {
        "query",
        "tags",
        "date_from",
        "date_to",
        "limit",
    }
    assert schema["required"] == ["query"]
    assert all("description" in field for field in schema["properties"].values())


async def test_core_list_tags_reads_with_given_session(
    mock_get_all_tags: AsyncMock,
) -> None:
    session = MagicMock(name="session")

    assert await core.list_tags(session) == ["health", "work"]

    mock_get_all_tags.assert_awaited_once_with(session)


async def test_list_tags_tool_returns_comma_separated_tags(
    mock_get_all_tags: AsyncMock, mock_session_factory: MagicMock
) -> None:
    message = await _call_as_model(list_tags_tool, {})

    assert message.status == "success"
    assert message.content == "health, work"

    context = mock_session_factory.return_value
    mock_get_all_tags.assert_awaited_once_with(context.__aenter__.return_value)
    context.__aexit__.assert_awaited_once()


async def test_list_tags_tool_reports_empty_taxonomy(
    mock_get_all_tags: AsyncMock, mock_session_factory: MagicMock
) -> None:
    mock_get_all_tags.return_value = []

    message = await _call_as_model(list_tags_tool, {})

    assert message.status == "success"
    assert message.content == "No tags exist yet."


async def test_list_tags_tool_reports_database_error(
    mock_get_all_tags: AsyncMock, mock_session_factory: MagicMock
) -> None:
    mock_get_all_tags.side_effect = DatabaseError("connection refused")

    message = await _call_as_model(list_tags_tool, {})

    assert message.status == "error"
    assert message.content == (
        "Tags are unavailable due to a database error. "
        "Do not retry; tell the user to try again later."
    )
    mock_session_factory.return_value.__aexit__.assert_awaited_once()


@pytest.fixture
def mock_core_create_note(mocker: Any) -> AsyncMock:
    mock: AsyncMock = mocker.patch(
        "modules.ai.tools.core.create_note",
        new_callable=AsyncMock,
        return_value=CreatedNote(filename="Gym plan.md"),
    )
    return mock


async def test_core_create_note_takes_no_lock_when_taxonomy_fails(
    mock_get_all_tags: AsyncMock, mocker: Any
) -> None:
    mock_get_all_tags.side_effect = DatabaseError("connection refused")
    lock = mocker.patch(
        "modules.ai.tools.core.check_and_set_idempotency", new_callable=AsyncMock
    )

    with pytest.raises(DatabaseError):
        await core.create_note(
            MagicMock(name="session"),
            title="Gym plan",
            summary="Go three times a week.",
            tags=[],
            action_points=[],
            thread_id="tg-42",
            source="2026-12-05_1432_a8f3.md",
        )

    lock.assert_not_awaited()


def test_create_note_schema_hides_run_context() -> None:
    function = convert_to_openai_tool(create_note_tool)["function"]

    assert function["name"] == "create_note"
    assert set(function["parameters"]["properties"]) == {
        "title",
        "summary",
        "tags",
        "action_points",
    }


async def test_create_note_tool_passes_run_context_to_core(
    mock_core_create_note: AsyncMock, mock_session_factory: MagicMock
) -> None:
    message = await _call_as_model(
        create_note_tool, {**NOTE_ARGS, "tags": ["health"]}, RUN_CONFIG
    )

    assert message.status == "success"
    assert message.content == "Saved note 'Gym plan.md'."
    kwargs = mock_core_create_note.call_args.kwargs
    assert kwargs["thread_id"] == "tg-42"
    assert kwargs["source"] == "2026-12-05_1432_a8f3.md"
    assert kwargs["tags"] == ["health"]
    assert kwargs["action_points"] == []


async def test_create_note_tool_reports_dropped_tags(
    mock_core_create_note: AsyncMock, mock_session_factory: MagicMock
) -> None:
    mock_core_create_note.return_value = CreatedNote(
        filename="Gym plan.md", dropped_tags=["wrk", "gymm"]
    )

    message = await _call_as_model(create_note_tool, NOTE_ARGS, RUN_CONFIG)

    assert message.content == (
        "Saved note 'Gym plan.md'. Dropped unknown tags: wrk, gymm."
    )


async def test_create_note_tool_reports_duplicate_as_success(
    mock_core_create_note: AsyncMock, mock_session_factory: MagicMock
) -> None:
    mock_core_create_note.return_value = None

    message = await _call_as_model(create_note_tool, NOTE_ARGS, RUN_CONFIG)

    assert message.status == "success"
    assert message.content == (
        "A note for this voice message is already saved. Do not create it again."
    )


async def test_create_note_tool_reports_storage_error(
    mock_core_create_note: AsyncMock, mock_session_factory: MagicMock
) -> None:
    mock_core_create_note.side_effect = VaultIOError("disk full")

    message = await _call_as_model(create_note_tool, NOTE_ARGS, RUN_CONFIG)

    assert message.status == "error"
    assert message.content == (
        "The note was not saved due to a storage error. "
        "Do not retry; tell the user to try again later."
    )


async def test_create_note_tool_fails_loudly_without_source(
    mock_core_create_note: AsyncMock, mock_session_factory: MagicMock
) -> None:
    with pytest.raises(KeyError, match="source"):
        await _call_as_model(
            create_note_tool,
            NOTE_ARGS,
            {"configurable": {"thread_id": "tg-42"}},
        )

    mock_core_create_note.assert_not_awaited()
