from datetime import UTC, date, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from modules.ai.tools import core
from modules.ai.tools.langchain import search_notes_tool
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


async def test_tool_rejects_out_of_range_limit(mock_qdrant_search: AsyncMock) -> None:
    with pytest.raises(ValidationError):
        await search_notes_tool.ainvoke({"query": "gym", "limit": 500})

    mock_qdrant_search.assert_not_awaited()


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
