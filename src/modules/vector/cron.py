from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError

from core.broker import broker
from core.config import settings
from core.db import AsyncSessionLocal
from core.exceptions import DatabaseError, VoiceVaultError
from core.logger import logger
from core.metrics.definitions import BusinessMetrics
from models.note_index import NoteIndex
from modules.ai.embeddings import generate_embedding
from modules.obsidian.frontmatter import make_snippet, parse_note
from modules.vector.qdrant import init_qdrant, upsert_note_vector


@broker.task(
    task_name="sync_vault_to_qdrant",
    schedule=[{"cron": settings.VECTOR_SYNC_CRON}],
)
async def sync_vault_to_qdrant_task() -> None:
    """Synchronize processed Obsidian markdown notes with the Qdrant vector database.

    This scheduled background task scans the 'Processed' subdirectory of the
    Obsidian vault for '.md' files. It compares their OS-level modification timestamps
    against the state stored in the PostgreSQL database (`NoteIndex`). For any
    new or modified files, it reads the content, parses the frontmatter,
    generates a semantic embedding using the local model, upserts the vector to
    Qdrant together with the note's tags, creation date, type and the beginning
    of its text, and updates the synchronization state in PostgreSQL. Notes
    without a 'created' field fall back to the file's modification time.

    Individual file processing errors (e.g., read errors or embedding generation
    failures) are caught and logged, allowing the rest of the batch to complete
    without interruption.

    Raises:
        DatabaseError: If a PostgreSQL database transaction fails during synchronization
        VoiceVaultError: If a domain-specific error occurs during vault synchronization
        (e.g., during Qdrant initialization).
    """
    logger.info("[vector] Starting scheduled Obsidian vault synchronization...")

    try:
        await init_qdrant()

        vault_path = Path(settings.OBSIDIAN_DIR) / "Processed"

        async with AsyncSessionLocal() as session:
            for file_path in vault_path.rglob("*.md"):
                rel_path = str(file_path.relative_to(vault_path))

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

                    await upsert_note_vector(
                        filepath=rel_path,
                        vector=vector,
                        tags=note.meta.tags,
                        created_at=note.meta.created or curr_mtime,
                        note_type=note.meta.type,
                        snippet=make_snippet(
                            note.body, settings.NOTE_SNIPPET_MAX_CHARS
                        ),
                    )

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
