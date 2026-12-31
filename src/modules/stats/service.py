import asyncio
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from core.exceptions import DatabaseError
from core.logger import logger
from models.note_index import NoteIndex
from modules.obsidian.frontmatter import parse_note
from modules.stats.calculations import calculate_stats
from modules.stats.schemas import NoteStats

# Starts with a letter or a digit, so "##" and "- [ ]" are not words.
_WORD = re.compile(r"\w\S*")


def _read_notes(notes_dir: Path) -> pd.DataFrame:
    """Read what the statistics need from every note of the vault.

    Empty files are skipped, as the search index does. A file that cannot be read is
    logged and skipped, so one broken note does not hide the statistics of the others.

    Args:
        notes_dir: The vault's 'Processed' folder.

    Returns:
        One row per note: filepath inside the folder, created, tags and words.
    """
    rows = []
    for path in notes_dir.rglob("*.md"):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            logger.exception(f"[stats] Failed to read note {path}")
            continue
        if not text.strip():
            continue
        note = parse_note(text)
        rows.append((
            str(path.relative_to(notes_dir)),
            note.meta.created,
            note.meta.tags,
            len(_WORD.findall(note.body)),
        ))
    return pd.DataFrame(rows, columns=["filepath", "created", "tags", "words"])


async def _read_index(session: AsyncSession) -> pd.DataFrame:
    """Read which notes the search index knows.

    pandas works only with a synchronous connection. run_sync gives it one and still
    waits for the database without blocking the event loop.

    Args:
        session: Open database session.

    Returns:
        One row per indexed note: filepath and last_modified.

    Raises:
        DatabaseError: If the table cannot be read.
    """
    query = select(NoteIndex.filepath, NoteIndex.last_modified)
    try:
        connection = await session.connection()
        return await connection.run_sync(
            lambda sync_connection: pd.read_sql_query(query, sync_connection)
        )
    except (SQLAlchemyError, pd.errors.DatabaseError) as e:
        logger.exception("[stats] Error reading the search index")
        raise DatabaseError("Failed to read the search index") from e


async def collect_stats(session: AsyncSession) -> NoteStats:
    """Collect the statistics of the vault.

    The files are read and the numbers calculated in a thread: both would stop the
    event loop, and with it every other message to the bot.

    Args:
        session: Open database session.

    Returns:
        The statistics up to the current day.
    """
    notes = await asyncio.to_thread(
        _read_notes, Path(settings.OBSIDIAN_DIR) / "Processed"
    )
    index = await _read_index(session)
    today = datetime.now(settings.TIMEZONE).date()
    return await asyncio.to_thread(
        calculate_stats, notes, index, settings.TIMEZONE, today
    )
