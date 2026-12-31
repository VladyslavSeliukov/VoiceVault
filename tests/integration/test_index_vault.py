from pathlib import Path
from typing import Any

import pytest

import index_vault
from core.config import settings
from core.db import AsyncSessionLocal
from modules.tags.service import get_all_tags
from modules.vector.qdrant import qdrant_client

pytestmark = pytest.mark.asyncio


async def test_vault_is_ready_for_the_agent(mocker: Any) -> None:
    """Verifies one run fills the collection and the table of tags."""
    note = Path(settings.OBSIDIAN_DIR) / "Processed" / "tires.md"
    note.write_text("---\ntags:\n  - winter-tires\n---\n\nChanged the tires.")
    mocker.patch(
        "modules.vector.sync.generate_embedding",
        return_value=[0.1] * settings.QDRANT_VECTOR_SIZE,
    )
    close = mocker.patch.object(index_vault, "close_azure")

    assert await index_vault.index_vault() == 0

    count = await qdrant_client.count(settings.QDRANT_COLLECTION_NAME, exact=True)
    assert count.count == 1
    async with AsyncSessionLocal() as session:
        assert "winter-tires" in await get_all_tags(session)
    close.assert_awaited_once_with()


async def test_connections_are_closed_after_a_failure(mocker: Any) -> None:
    """Verifies a failed run ends instead of hanging on open connections."""
    mocker.patch.object(
        index_vault, "sync_vault", side_effect=ConnectionError("qdrant")
    )
    close = mocker.patch.object(index_vault, "close_azure")

    with pytest.raises(ConnectionError):
        await index_vault.index_vault()

    close.assert_awaited_once_with()
