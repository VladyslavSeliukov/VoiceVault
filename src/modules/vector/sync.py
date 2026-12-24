from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError

from core.config import settings
from core.db import AsyncSessionLocal
from core.exceptions import DatabaseError, VoiceVaultError
from core.logger import logger
from core.metrics.definitions import BusinessMetrics
from models.note_index import NoteIndex
from modules.ai.embeddings import generate_embedding
from modules.obsidian.frontmatter import make_snippet, parse_note
from modules.vector.qdrant import init_qdrant, upsert_note_vector
from modules.vector.schemas import NoteVector


async def sync_vault(vault_path: Path, collection_name: str) -> None:
    """Synchronize a vault's processed notes with a Qdrant collection.

    Scans the vault's 'Processed' folder for '.md' files and compares their
    OS-level modification timestamps against the state stored in PostgreSQL
    (`NoteIndex`). For any new or modified file, it reads the content, parses the
    frontmatter, generates a semantic embedding using the local model, upserts the
    vector to Qdrant together with the note's tags, creation date, type and the
    beginning of its text, and updates the synchronization state in PostgreSQL.
    Notes without a 'created' field fall back to the file's modification time.

    `NoteIndex` knows a note only by its path inside 'Processed', not by vault or
    collection. Two vaults must therefore use two databases, and a collection
    that was recreated stays empty until the table is cleared.

    Individual file processing errors (e.g., read errors or embedding generation
    failures) are caught and logged, allowing the rest of the batch to complete
    without interruption.

    Args:
        vault_path: Root folder of the vault, the one that contains 'Processed'.
        collection_name: Qdrant collection to write to; created if missing.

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
            for file_path in notes_dir.rglob("*.md"):
                rel_path = str(file_path.relative_to(notes_dir))

                mtime_ts = file_path.stat().st_mtime
                curr_mtime = datetime.fromtimestamp(mtime_ts, tz=UTC)

                stmt = select(NoteIndex).where(NoteIndex.filepath == rel_path)
                result = await session.execute(stmt)
                record = result.scalar_one_or_none()

                if record and record.last_modified >= curr_mtime:
                    continue

                logger.info(f"[vector] Indexing changed/new file: {rel_path}")

                try:
                    content = file_path.read_text(encoding="utf-8")
                    if not content.strip():
                        continue

                    note = parse_note(content)
                    vector = await generate_embedding(content)

                    note_vector = NoteVector(
                        filepath=rel_path,
                        vector=vector,
                        tags=note.meta.tags,
                        created_at=note.meta.created or curr_mtime,
                        note_type=note.meta.type,
                        snippet=make_snippet(
                            note.body, settings.NOTE_SNIPPET_MAX_CHARS
                        ),
                    )
                    await upsert_note_vector(collection_name, note_vector)

                    upsert_stmt = (
                        insert(NoteIndex)
                        .values(filepath=rel_path, last_modified=curr_mtime)
                        .on_conflict_do_update(
                            index_elements=["filepath"],
                            set_={"last_modified": curr_mtime},
                        )
                    )
                    await session.execute(upsert_stmt)

                except OSError:
                    BusinessMetrics.DOMAIN_ERRORS.labels(
                        error_type="cron_file_read_error"
                    ).inc()
                    logger.exception(f"[vector] Failed to read file {rel_path}")
                except VoiceVaultError:
                    logger.exception(f"[vector] Domain error processing {rel_path}")
                    BusinessMetrics.DOMAIN_ERRORS.labels(
                        error_type="cron_domain_error"
                    ).inc()
                except Exception:
                    BusinessMetrics.DOMAIN_ERRORS.labels(
                        error_type="cron_unexpected_error"
                    ).inc()
                    logger.exception(f"[vector] Unexpected error processing {rel_path}")

            await session.commit()

        logger.info("[vector] Vault synchronization complete.")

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
