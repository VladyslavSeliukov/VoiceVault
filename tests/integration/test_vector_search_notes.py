from datetime import UTC, datetime
from typing import Any

import pytest

from core.config import settings
from core.exceptions import VectorStorageError
from modules.vector.qdrant import search_notes, upsert_note_vector
from modules.vector.schemas import NoteVector

pytestmark = pytest.mark.asyncio

NOV_1 = datetime(2026, 11, 1, tzinfo=UTC)
DEC_1 = datetime(2026, 12, 1, tzinfo=UTC)


def _vector(axis: int) -> list[float]:
    """Return a unit vector pointing along the given axis."""
    vector = [0.0] * settings.QDRANT_VECTOR_SIZE
    vector[axis] = 1.0
    return vector


async def _add(
    filepath: str, tags: list[str], created_at: datetime, axis: int = 0
) -> None:
    """Store a note whose vector points along the given axis."""
    note = NoteVector(
        filepath=filepath,
        vector=_vector(axis),
        tags=tags,
        created_at=created_at,
        note_type="Analysed",
        snippet=f"Text of {filepath}",
    )
    await upsert_note_vector(settings.QDRANT_COLLECTION_NAME, note)


async def _paths(**kwargs: Any) -> list[str]:
    hits = await search_notes(_vector(0), **kwargs)
    return [hit.filepath for hit in hits]


async def test_search_without_filters_returns_all_notes() -> None:
    await _add("a.md", ["work"], datetime(2026, 10, 5, tzinfo=UTC))
    await _add("b.md", ["health"], datetime(2026, 11, 12, tzinfo=UTC))

    assert sorted(await _paths()) == ["a.md", "b.md"]


async def test_search_by_tag_matches_any_of_given_tags() -> None:
    await _add("work.md", ["work"], NOV_1)
    await _add("gym.md", ["health", "sport"], NOV_1)
    await _add("diary.md", ["personal"], NOV_1)

    assert sorted(await _paths(tags=["sport", "work"])) == ["gym.md", "work.md"]


async def test_search_by_date_range_includes_start_and_excludes_end() -> None:
    await _add("oct_31.md", [], datetime(2026, 10, 31, 23, 59, 59, tzinfo=UTC))
    await _add("nov_1.md", [], NOV_1)
    await _add("nov_30.md", [], datetime(2026, 11, 30, 23, 59, 59, tzinfo=UTC))
    await _add("dec_1.md", [], DEC_1)

    paths = await _paths(date_from=NOV_1, date_to=DEC_1)

    assert sorted(paths) == ["nov_1.md", "nov_30.md"]


async def test_search_with_only_date_from_is_open_ended() -> None:
    await _add("old.md", [], datetime(2026, 10, 1, tzinfo=UTC))
    await _add("new.md", [], DEC_1)

    assert await _paths(date_from=NOV_1) == ["new.md"]


async def test_search_combines_tag_and_date_filters() -> None:
    await _add("gym_nov.md", ["health"], datetime(2026, 11, 12, tzinfo=UTC))
    await _add("gym_oct.md", ["health"], datetime(2026, 10, 12, tzinfo=UTC))
    await _add("work_nov.md", ["work"], datetime(2026, 11, 12, tzinfo=UTC))

    paths = await _paths(tags=["health"], date_from=NOV_1, date_to=DEC_1)

    assert paths == ["gym_nov.md"]


async def test_filter_is_applied_before_limit() -> None:
    for i in range(3):
        await _add(f"close_{i}.md", ["work"], NOV_1, axis=0)
    await _add("far_gym.md", ["health"], NOV_1, axis=1)

    paths = await _paths(tags=["health"], limit=1)

    assert paths == ["far_gym.md"]


async def test_search_returns_parsed_metadata() -> None:
    created = datetime(2026, 11, 12, 18, 30, tzinfo=UTC)
    await _add("gym.md", ["health"], created)

    hits = await search_notes(_vector(0))

    assert hits[0].tags == ["health"]
    assert hits[0].created_at == created
    assert hits[0].note_type == "Analysed"
    assert hits[0].snippet == "Text of gym.md"
    assert hits[0].score == pytest.approx(1.0)


async def test_search_error_raises_vector_storage_error(mocker: Any) -> None:
    mocker.patch(
        "modules.vector.qdrant.qdrant_client.query_points",
        side_effect=Exception("DB down"),
    )

    with pytest.raises(VectorStorageError, match="filtered note search"):
        await search_notes([0.1])
