from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from core.config import settings
from core.exceptions import VectorStorageError
from modules.vector.cron import sync_vault_to_qdrant_task
from modules.vector.qdrant import qdrant_client
from modules.vector.sync import sync_vault

pytestmark = pytest.mark.asyncio

OTHER_COLLECTION = "other_notes"


@pytest_asyncio.fixture
async def other_collection() -> AsyncGenerator[str, None]:
    """Name a second collection and drop it after the test.

    Yields:
        Name of a collection that does not exist yet.
    """
    yield OTHER_COLLECTION
    await qdrant_client.delete_collection(OTHER_COLLECTION)


async def _filepaths(collection_name: str) -> list[str]:
    """Return the note paths stored in a collection."""
    points, _ = await qdrant_client.scroll(collection_name, with_payload=True)
    return [point.payload["filepath"] for point in points if point.payload]


async def test_sync_indexes_given_vault_into_given_collection(
    tmp_path: Path, mocker: Any, other_collection: str
) -> None:
    """Verifies another vault never reaches the main collection."""
    processed = tmp_path / "other_vault" / "Processed"
    processed.mkdir(parents=True)
    (processed / "only_in_other_vault.md").write_text("Fictional note.")
    (Path(settings.OBSIDIAN_DIR) / "Processed" / "main_vault.md").write_text("Mine.")
    mocker.patch(
        "modules.vector.sync.generate_embedding",
        return_value=[0.1] * settings.QDRANT_VECTOR_SIZE,
    )

    await sync_vault(tmp_path / "other_vault", other_collection)

    assert await _filepaths(other_collection) == ["only_in_other_vault.md"]
    assert await _filepaths(settings.QDRANT_COLLECTION_NAME) == []


async def test_notes_come_back_after_qdrant_lost_them(mocker: Any) -> None:
    """Verifies the search does not stay empty when Postgres still knows the notes."""
    vault = Path(settings.OBSIDIAN_DIR)
    (vault / "Processed" / "note.md").write_text("Fictional note.")
    mocker.patch(
        "modules.vector.sync.generate_embedding",
        return_value=[0.1] * settings.QDRANT_VECTOR_SIZE,
    )
    await sync_vault(vault, settings.QDRANT_COLLECTION_NAME)
    await qdrant_client.delete_collection(settings.QDRANT_COLLECTION_NAME)

    await sync_vault(vault, settings.QDRANT_COLLECTION_NAME)

    assert await _filepaths(settings.QDRANT_COLLECTION_NAME) == ["note.md"]


async def test_sync_reports_how_many_notes_failed(mocker: Any) -> None:
    """Verifies an empty file is no failure, while a note without a vector is one."""
    processed = Path(settings.OBSIDIAN_DIR) / "Processed"
    (processed / "empty.md").write_text("\n")
    (processed / "failing.md").write_text("Text.")
    mocker.patch(
        "modules.vector.sync.generate_embedding",
        side_effect=VectorStorageError("no model"),
    )

    failed = await sync_vault(processed.parent, settings.QDRANT_COLLECTION_NAME)

    assert failed == 1


async def test_cron_task_syncs_main_vault_into_main_collection(mocker: Any) -> None:
    """Verifies the scheduled task passes the production vault and collection."""
    mock_sync = mocker.patch("modules.vector.cron.sync_vault")

    await sync_vault_to_qdrant_task()

    mock_sync.assert_awaited_once_with(
        vault_path=Path(settings.OBSIDIAN_DIR),
        collection_name=settings.QDRANT_COLLECTION_NAME,
    )
