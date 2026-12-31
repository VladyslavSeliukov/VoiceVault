from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from core.db import AsyncSessionLocal
from core.exceptions import DatabaseError, VoiceVaultError
from core.logger import logger
from core.metrics.definitions import BusinessMetrics
from models.note_index import NoteIndex
from modules.ai.embeddings import generate_embedding
from modules.obsidian.frontmatter import make_snippet, parse_note
from modules.vector.qdrant import (
    init_qdrant,
    is_collection_empty,
    upsert_note_vector,
)
from modules.vector.schemas import NoteVector


def _count_error(error_type: str) -> None:
    """Count a note that could not be indexed.

    Args:
        error_type: Label of the error in the metric.
    """
    BusinessMetrics.DOMAIN_ERRORS.labels(error_type=error_type).inc()


async def _is_up_to_date(
    session: AsyncSession, filepath: str, modified_at: datetime
) -> bool:
    """Check whether the current version of a file has already been indexed.

    Args:
        session: Open database session.
        filepath: Path of the note inside 'Processed'.
        modified_at: Last modification time of the file.

    Returns:
        True if the file has not changed since it was indexed.
    """
    stmt = select(NoteIndex).where(NoteIndex.filepath == filepath)
    record = (await session.execute(stmt)).scalar_one_or_none()
    return record is not None and record.last_modified >= modified_at


async def _mark_indexed(
    session: AsyncSession, filepath: str, modified_at: datetime
) -> None:
    """Remember which version of a file is stored in Qdrant.

    Args:
        session: Open database session; the caller commits.
        filepath: Path of the note inside 'Processed'.
        modified_at: Modification time of the indexed version.
    """
    stmt = (
        insert(NoteIndex)
        .values(filepath=filepath, last_modified=modified_at)
        .on_conflict_do_update(
            index_elements=["filepath"], set_={"last_modified": modified_at}
        )
    )
    await session.execute(stmt)


async def _forget_lost_notes(session: AsyncSession, collection_name: str) -> None:
    """Clear the sync records if Qdrant has lost the notes they are about.

    Qdrant may come back empty, for example without its volume. The records would
    still call every note indexed, and the search would find nothing until each file
    is changed.

    Args:
        session: Open database session; the caller commits.
        collection_name: Qdrant collection the records are about.
    """
    if not await is_collection_empty(collection_name):
        return
    if await session.scalar(select(NoteIndex.filepath).limit(1)):
        logger.warning("[vector] The collection is empty, indexing every note again")
        await session.execute(delete(NoteIndex))


async def _vectorize(content: str, filepath: str, modified_at: datetime) -> NoteVector:
    """Turn the text of a note into a vector with the metadata for search.

    Args:
        content: Full text of the markdown file.
        filepath: Path of the note inside 'Processed'.
        modified_at: Used as the creation time if the note does not name one.

    Returns:
        The note, ready to be written to Qdrant.
    """
    note = parse_note(content)
    return NoteVector(
        filepath=filepath,
        vector=await generate_embedding(content),
        tags=note.meta.tags,
        created_at=note.meta.created or modified_at,
        note_type=note.meta.type,
        snippet=make_snippet(note.body, settings.NOTE_SNIPPET_MAX_CHARS),
    )


async def _sync_note(
    session: AsyncSession, notes_dir: Path, path: Path, collection_name: str
) -> bool:
    """Index one note if it is new or has changed.

    Errors while reading or indexing the note are logged and counted, not
    raised, so one broken file does not stop the others. It is not marked as
    indexed, so the next sync tries it again.

    Args:
        session: Open database session; the caller commits.
        notes_dir: The vault's 'Processed' folder.
        path: Markdown file inside that folder.
        collection_name: Qdrant collection to write to.

    Returns:
        False if the note should be in the index and could not be put there.
    """
    filepath = str(path.relative_to(notes_dir))
    modified_at = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    if await _is_up_to_date(session, filepath, modified_at):
        return True

    logger.info(f"[vector] Indexing changed/new file: {filepath}")
    try:
        content = path.read_text(encoding="utf-8")
        if not content.strip():
            return True
        note = await _vectorize(content, filepath, modified_at)
        await upsert_note_vector(collection_name, note)
        await _mark_indexed(session, filepath, modified_at)
        return True
    except OSError:
        logger.exception(f"[vector] Failed to read file {filepath}")
        _count_error("cron_file_read_error")
    except VoiceVaultError:
        logger.exception(f"[vector] Domain error processing {filepath}")
        _count_error("cron_domain_error")
    except Exception:
        logger.exception(f"[vector] Unexpected error processing {filepath}")
        _count_error("cron_unexpected_error")
    return False


async def sync_vault(vault_path: Path, collection_name: str) -> int:
    """Synchronize a vault's processed notes with a Qdrant collection.

    Scans the vault's 'Processed' folder for '.md' files and compares their
    OS-level modification timestamps against the state stored in PostgreSQL
    (`NoteIndex`). For any new or modified file, it reads the content, parses the
    frontmatter, generates a semantic embedding using the local model, upserts the
    vector to Qdrant together with the note's tags, creation date, type and the
    beginning of its text, and updates the synchronization state in PostgreSQL.
    Notes without a 'created' field fall back to the file's modification time.

    `NoteIndex` knows a note only by its path inside 'Processed', not by vault or
    collection. Two vaults must therefore use two databases. If the collection is
    empty, the records are cleared and every note is indexed again.

    Individual file processing errors (e.g., read errors or embedding generation
    failures) are caught and logged, allowing the rest of the batch to complete
    without interruption.

    Args:
        vault_path: Root folder of the vault, the one that contains 'Processed'.
        collection_name: Qdrant collection to write to; created if missing.

    Returns:
        How many notes could not be indexed; the next sync tries them again.

    Raises:
        DatabaseError: If a PostgreSQL database transaction fails during synchronization
        VoiceVaultError: If a domain-specific error occurs during vault synchronization
        (e.g., during Qdrant initialization).
    """
    logger.info("[vector] Starting Obsidian vault synchronization...")

    try:
        await init_qdrant(collection_name)

        notes_dir = vault_path / "Processed"
        async with AsyncSessionLocal() as session:
            await _forget_lost_notes(session, collection_name)
            indexed = [
                await _sync_note(session, notes_dir, path, collection_name)
                for path in notes_dir.rglob("*.md")
            ]
            await session.commit()

        logger.info("[vector] Vault synchronization complete.")
        return indexed.count(False)

    except SQLAlchemyError as e:
        logger.exception("[vector] Database error during vault synchronization")
        raise DatabaseError(
            "Failed to synchronize vault to Qdrant due to DB error"
        ) from e
    except VoiceVaultError:
        logger.exception("[vector] Domain error during vault synchronization")
        raise
    except Exception:
        logger.exception("[vector] Fatal unexpected error during vault synchronization")
        raise
