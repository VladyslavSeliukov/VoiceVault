from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, select

from core.config import settings
from core.db import AsyncSessionLocal
from eval import index
from eval.environment import EVAL_COLLECTION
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


async def _prepare() -> bool:
    """Do what the eval suite does at the start of a run.

    Returns:
        True if the notes were indexed.
    """
    await index.prepare_database()
    return await index.ensure_index()


async def test_refuses_to_clear_another_database() -> None:
    """Verifies nothing is deleted when connected to a non-eval database."""
    async with AsyncSessionLocal() as session:
        session.add(NoteIndex(filepath="mine.md", last_modified=datetime.now(UTC)))
        await session.commit()

    with pytest.raises(RuntimeError, match="Refusing to clear"):
        await index.prepare_database()

    async with AsyncSessionLocal() as session:
        assert "mine.md" in (await session.scalars(select(NoteIndex.filepath))).all()


async def test_indexes_once_and_reuses_vectors(eval_database: None, embed: Any) -> None:
    """Verifies the second run embeds nothing but still has notes and tags."""
    assert await _prepare() is True
    assert await _prepare() is False

    assert embed.call_count == 50
    assert (await qdrant_client.count(EVAL_COLLECTION)).count == 50
    async with AsyncSessionLocal() as session:
        assert "travel" in (await session.scalars(select(Tag.name))).all()


async def test_changed_embedding_model_rebuilds_index(
    eval_database: None, embed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies vectors of the old model are never measured as the new one's."""
    await _prepare()
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "another-model")

    assert await _prepare() is True
    assert embed.call_count == 100


async def test_changed_note_changes_fingerprint(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies an edited note is noticed."""
    monkeypatch.setattr(index, "NOTES", tmp_path)
    (tmp_path / "a.md").write_text("$4,200")
    before = index.index_fingerprint()
    (tmp_path / "a.md").write_text("$4,300")

    assert index.index_fingerprint() != before


async def test_missing_note_stops_the_run_and_is_retried(
    eval_database: None, embed: Any
) -> None:
    """Verifies an incomplete index is reported and not reused later."""
    embed.side_effect = [Exception("Ollama hiccup"), *[VECTOR] * 49]
    with pytest.raises(RuntimeError, match="Indexed 49 of 50"):
        await _prepare()

    embed.side_effect = None
    assert await _prepare() is True
