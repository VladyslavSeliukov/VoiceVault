from datetime import UTC, datetime
from typing import Any

import pytest

from core.config import settings
from core.exceptions import VectorStorageError
from modules.vector.qdrant import (
    init_qdrant,
    qdrant_client,
    search_vectors,
    upsert_note_vector,
)
from modules.vector.schemas import NoteVector

CREATED_AT = datetime(2026, 11, 12, 18, 30, tzinfo=UTC)

pytestmark = pytest.mark.asyncio


def _note(filepath: str, vector: list[float]) -> NoteVector:
    """Return a note without metadata, for tests that do not look at it."""
    return NoteVector(
        filepath=filepath,
        vector=vector,
        tags=[],
        created_at=CREATED_AT,
        note_type=None,
        snippet="",
    )


class TestQdrantLifecycle:
    """Integration tests for real vector database operations using Testcontainers."""

    async def test_qdrant_lifecycle_success(self) -> None:
        """Verifies successful upsertion and retrieval of vector embeddings."""
        vector: list[float] = [0.1] * settings.QDRANT_VECTOR_SIZE

        await upsert_note_vector(
            settings.QDRANT_COLLECTION_NAME, _note("test_path.md", vector)
        )

        results: list[str] = await search_vectors(vector, limit=1)

        assert len(results) > 0
        assert "test_path.md" in results

    async def test_upsert_stores_note_metadata_in_payload(self) -> None:
        """Verify tags, creation date and type are written to the point payload."""
        vector: list[float] = [0.1] * settings.QDRANT_VECTOR_SIZE

        note = NoteVector(
            filepath="gym.md",
            vector=vector,
            tags=["health", "sport"],
            created_at=CREATED_AT,
            note_type="Analysed",
            snippet="Gym day.",
        )

        await upsert_note_vector(settings.QDRANT_COLLECTION_NAME, note)

        points, _ = await qdrant_client.scroll(
            settings.QDRANT_COLLECTION_NAME, with_payload=True
        )
        assert points[0].payload == {
            "filepath": "gym.md",
            "tags": ["health", "sport"],
            "created_at": "2026-11-12T18:30:00+00:00",
            "note_type": "Analysed",
            "snippet": "Gym day.",
        }

    async def test_init_qdrant_creates_payload_indexes(self) -> None:
        """Verify filtered-search fields are indexed with the right types."""
        await init_qdrant(settings.QDRANT_COLLECTION_NAME)

        info = await qdrant_client.get_collection(settings.QDRANT_COLLECTION_NAME)

        assert info.payload_schema["tags"].data_type == "keyword"
        assert info.payload_schema["created_at"].data_type == "datetime"


class TestQdrantErrorHandling:
    """Tests for error propagation when the Qdrant database is unreachable."""

    async def test_init_qdrant_error(self, mocker: Any) -> None:
        """Verify VectorStorageError is raised on collection existence check failure."""
        mocker.patch(
            "modules.vector.qdrant.qdrant_client.collection_exists",
            side_effect=Exception("DB down"),
        )

        with pytest.raises(VectorStorageError, match="Failed to initialize"):
            await init_qdrant(settings.QDRANT_COLLECTION_NAME)

    async def test_upsert_error(self, mocker: Any) -> None:
        """Verifies VectorStorageError is raised when point upsertion fails."""
        mocker.patch(
            "modules.vector.qdrant.qdrant_client.upsert",
            side_effect=Exception("DB down"),
        )

        with pytest.raises(VectorStorageError, match="Failed to upsert"):
            await upsert_note_vector(
                settings.QDRANT_COLLECTION_NAME, _note("test.md", [0.1])
            )

    async def test_search_error(self, mocker: Any) -> None:
        """Verifies VectorStorageError is raised when vector search fails."""
        mocker.patch(
            "modules.vector.qdrant.qdrant_client.query_points",
            side_effect=Exception("DB down"),
        )

        with pytest.raises(VectorStorageError, match="Failed to execute"):
            await search_vectors([0.1])
