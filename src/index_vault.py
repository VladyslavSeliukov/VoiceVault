import asyncio
import sys
from pathlib import Path

from core.config import settings
from core.db import AsyncSessionLocal, engine
from core.logger import logger
from modules.ai.azure import close_azure
from modules.obsidian.frontmatter import parse_note
from modules.tags.service import add_missing_tags
from modules.vector.sync import sync_vault


def _used_tags(notes_dir: Path) -> set[str]:
    """Collect the tags of all notes.

    Args:
        notes_dir: The vault's 'Processed' folder.

    Returns:
        Tag names, each once.
    """
    return {
        tag
        for path in notes_dir.rglob("*.md")
        for tag in parse_note(path.read_text(encoding="utf-8")).meta.tags
    }


async def index_vault() -> int:
    """Index the vault once, for a place where no worker does it every minute.

    A new database knows no tags, while the agent offers the known ones as filters, so
    those of the notes are added.

    Returns:
        How many notes could not be indexed.
    """
    vault = Path(settings.OBSIDIAN_DIR)
    try:
        failed = await sync_vault(vault, settings.QDRANT_COLLECTION_NAME)
        async with AsyncSessionLocal() as session:
            await add_missing_tags(session, _used_tags(vault / "Processed"))
    finally:
        await close_azure()
        await engine.dispose()
    return failed


if __name__ == "__main__":
    if failed_notes := asyncio.run(index_vault()):
        logger.error(f"[index] {failed_notes} notes are not indexed, see above")
        sys.exit(1)
