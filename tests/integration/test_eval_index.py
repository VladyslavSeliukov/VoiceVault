from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, select

from core.config import settings
from core.db import AsyncSessionLocal
from eval.harness import index
from eval.harness.environment import EVAL_COLLECTION, NOTES_COUNT
from models.note_index import NoteIndex
from models.tag import Tag
from modules.vector.qdrant import qdrant_client

pytestmark = pytest.mark.asyncio

VECTOR = [0.1] * settings.QDRANT_VECTOR_SIZE


@pytest_asyncio.fixture(autouse=True)
async def clean_up() -> AsyncGenerator[None, None]:
    """Leave no eval data behind for other tests.

    Yields:
        Nothing.
    """
    yield
    async with AsyncSessionLocal() as session:
        await session.execute(delete(NoteIndex))
        await session.execute(delete(Tag))
        await session.commit()
    await qdrant_client.delete_collection(EVAL_COLLECTION)


@pytest.fixture
def eval_database(mocker: Any) -> None:
    """Pass the test container's database off as the eval one."""
    mocker.patch.object(index, "EVAL_DATABASE", settings.POSTGRES_DB)


@pytest.fixture
def embed(mocker: Any) -> Any:
    """Replace the embedding model.

    Returns:
        The mock, to count calls.
    """
    return mocker.patch("modules.vector.sync.generate_embedding", return_value=VECTOR)


async def test_refuses_to_clear_another_database() -> None:
    """Verifies nothing is deleted when connected to a non-eval database."""
    async with AsyncSessionLocal() as session:
        session.add(NoteIndex(filepath="mine.md", last_modified=datetime.now(UTC)))
        await session.commit()

    with pytest.raises(RuntimeError, match="Refusing to clear"):
        await index.prepare_eval_data()

    async with AsyncSessionLocal() as session:
        assert "mine.md" in (await session.scalars(select(NoteIndex.filepath))).all()


@pytest.mark.usefixtures("eval_database")
async def test_indexes_once_and_reuses_vectors(embed: Any) -> None:
    """Verifies the second run embeds nothing but still has notes and tags."""
    assert await index.prepare_eval_data() is True
    assert await index.prepare_eval_data() is False

    assert embed.call_count == NOTES_COUNT
    assert (await qdrant_client.count(EVAL_COLLECTION)).count == NOTES_COUNT
    async with AsyncSessionLocal() as session:
        assert "travel" in (await session.scalars(select(Tag.name))).all()


@pytest.mark.usefixtures("eval_database")
async def test_changed_embedding_model_rebuilds_index(
    embed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies vectors of the old model are never measured as the new one's."""
    await index.prepare_eval_data()
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "another-model")

    assert await index.prepare_eval_data() is True
    assert embed.call_count == 2 * NOTES_COUNT


@pytest.mark.usefixtures("eval_database")
async def test_missing_note_stops_the_run_and_is_retried(embed: Any) -> None:
    """Verifies an incomplete index is reported and not reused later."""
    embed.side_effect = [Exception("Ollama hiccup"), *[VECTOR] * (NOTES_COUNT - 1)]
    with pytest.raises(RuntimeError, match="Indexed 49 of 50"):
        await index.prepare_eval_data()

    embed.side_effect = None
    assert await index.prepare_eval_data() is True


@pytest.mark.usefixtures("eval_database", "embed")
async def test_lost_note_rebuilds_index() -> None:
    """Verifies a collection that lost a note is not measured as a complete one."""
    await index.prepare_eval_data()
    points, _ = await qdrant_client.scroll(EVAL_COLLECTION, limit=1)
    await qdrant_client.delete(EVAL_COLLECTION, points_selector=[points[0].id])

    assert await index.prepare_eval_data() is True
    assert (await qdrant_client.count(EVAL_COLLECTION)).count == NOTES_COUNT
