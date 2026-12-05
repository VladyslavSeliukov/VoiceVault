from datetime import UTC, date, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from core.exceptions import DatabaseError, NoteNotFoundError
from modules.ai.tools import core
from modules.ai.tools.langchain import (
    get_note_tool,
    list_tags_tool,
    search_notes_tool,
)
from modules.vector.schemas import NoteHit


@pytest.fixture
def mock_qdrant_search(mocker: Any) -> AsyncMock:
    mocker.patch(
        "modules.ai.tools.core.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1, 0.2],
    )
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


async def _call_as_model(tool: BaseTool, args: dict[str, Any]) -> ToolMessage:
    """Invoke a tool the way an agent does, with a tool call from the model.

    Args:
        tool: The tool to invoke.
        args: Arguments as the model sent them, before validation.

    Returns:
        The tool message that would go back to the model.
    """
    message = await tool.ainvoke({
        "type": "tool_call",
        "id": "call_1",
        "name": tool.name,
        "args": args,
    })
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
        ),
        NoteHit(filepath="legacy.md", score=0.5),
    ]

    result = await search_notes_tool.ainvoke({"query": "gym"})

    assert result == (
        "- gym.md | created: 2026-11-12 | tags: health, sport | score: 0.81\n"
        "- legacy.md | created: unknown | tags: none | score: 0.50"
    )


async def test_tool_reports_empty_result(mock_qdrant_search: AsyncMock) -> None:
    result = await search_notes_tool.ainvoke({"query": "gym"})

    assert result == "No matching notes found."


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


async def test_core_get_note_returns_content(mock_read_note: AsyncMock) -> None:
    assert await core.get_note("Gym.md") == "gym body"

    mock_read_note.assert_awaited_once_with("Gym.md")


async def test_core_get_note_raises_when_missing(mock_read_note: AsyncMock) -> None:
    mock_read_note.return_value = None

    with pytest.raises(NoteNotFoundError):
        await core.get_note("Nope.md")


async def test_get_note_tool_returns_content(mock_read_note: AsyncMock) -> None:
    message = await _call_as_model(get_note_tool, {"filename": "Gym.md"})

    assert message.status == "success"
    assert message.content == "gym body"


async def test_get_note_tool_reports_missing_note(mock_read_note: AsyncMock) -> None:
    mock_read_note.return_value = None

    message = await _call_as_model(get_note_tool, {"filename": "Nope.md"})

    assert message.status == "error"
    assert message.content == (
        "Note 'Nope.md' not found. Call search_notes to get exact filenames."
    )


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
