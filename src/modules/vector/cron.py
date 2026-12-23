from pathlib import Path

from core.broker import broker
from core.config import settings
from modules.vector.sync import sync_vault


@broker.task(
    task_name="sync_vault_to_qdrant",
    schedule=[{"cron": settings.VECTOR_SYNC_CRON}],
)
async def sync_vault_to_qdrant_task() -> None:
    """Synchronize the user's Obsidian vault with the main Qdrant collection.

    Runs on schedule and right after a new note is saved. The work itself is done
    by `sync_vault`, whose errors propagate unchanged.
    """
    await sync_vault(
        vault_path=Path(settings.OBSIDIAN_DIR),
        collection_name=settings.QDRANT_COLLECTION_NAME,
    )
