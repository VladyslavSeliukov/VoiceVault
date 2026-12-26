import hashlib
from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from core.exceptions import NoteNotFoundError
from core.logger import logger
from core.redis import RedisKeys
from modules.ai.budget import cut_to_tokens
from modules.ai.embeddings import generate_embedding
from modules.ai.llm.schemas import NoteAnalysis
from modules.ai.tools.schemas import CreatedNote
from modules.obsidian.service import (
    read_note_content,
    read_raw_transcript,
    save_processed_note,
)
from modules.rag.transcripts import join_transcript
from modules.tags.service import get_all_tags
from modules.vector import qdrant
from modules.vector.schemas import NoteHit
from modules.voice.buffer import check_and_set_idempotency, remove_idempotency_lock

NO_TRANSCRIPT = "The full transcript of this note is not available."


def _day_start(day: date) -> datetime:
    """Return midnight UTC at the start of the given day."""
    return datetime.combine(day, time.min, tzinfo=UTC)


async def search_notes(
    query: str,
    tags: list[str] | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = 5,
) -> list[NoteHit]:
    """Find notes semantically close to a text query, optionally filtered.

    Framework-agnostic tool logic: shared by the LangChain wrapper and,
    later, the MCP server. Whole days are converted to a half-open UTC
    range, so `date_to` is inclusive for the caller.

    Args:
        query: Free-text description of what to look for.
        tags: Keep notes that have at least one of these tags.
        date_from: First day to include.
        date_to: Last day to include.
        limit: Maximum number of notes to return.

    Returns:
        Matching notes ordered by similarity, best first.
    """
    vector = await generate_embedding(query)
    return await qdrant.search_notes(
        vector,
        tags=tags,
        date_from=_day_start(date_from) if date_from else None,
        date_to=_day_start(date_to + timedelta(days=1)) if date_to else None,
        limit=limit,
    )


async def get_note(filename: str, include_raw: bool = False) -> str:
    """Return the full text of a processed note, with its transcript if asked.

    Paths that point outside the 'Processed' folder are treated as missing,
    so the caller cannot tell them apart from a note that does not exist.

    Args:
        filename: Name of the note inside the vault's 'Processed' folder.
        include_raw: Whether to add the raw transcript the note was made from.

    Returns:
        The note's markdown, including its frontmatter. If the transcript was
        asked for but is not there, the text says so: otherwise the caller could
        not tell that from a transcript without the detail it needs.

    Raises:
        NoteNotFoundError: If the note is missing, unreadable or outside
            the 'Processed' folder.
    """
    content = await read_note_content(filename)
    if content is None:
        raise NoteNotFoundError(filename)
    if not include_raw:
        return content

    transcript = await read_raw_transcript(content)
    if transcript is None:
        return f"{content.rstrip()}\n\n{NO_TRANSCRIPT}"
    short = cut_to_tokens(transcript, settings.AGENT_TRANSCRIPT_MAX_TOKENS)
    return join_transcript(content, short)


async def list_tags(session: AsyncSession) -> list[str]:
    """Return the tags a note is allowed to have.

    The caller owns the session, so the same logic works with any session
    lifecycle: one per tool call in the agent, or the MCP server's own.
    A DatabaseError from the tags service propagates unchanged.

    Args:
        session: Open database session to read the tag taxonomy from.

    Returns:
        All tag names, sorted alphabetically.
    """
    return await get_all_tags(session)


def _note_lock_key(thread_id: str, source: str) -> str:
    """Build the idempotency key for the note created from one voice message.

    Uses only values set by the caller, never the model's arguments: after a
    retry the model may word the same note differently, but the conversation
    and the voice message stay the same.

    Args:
        thread_id: Conversation the agent runs in.
        source: Raw transcript file the conversation started from.

    Returns:
        The Redis key of the lock.
    """
    # The separator keeps ('ab', 'c') and ('a', 'bc') from colliding.
    note_hash = hashlib.sha256(f"{thread_id}\n{source}".encode()).hexdigest()
    return RedisKeys.agent_note_idempotency(note_hash)


async def create_note(
    session: AsyncSession,
    *,
    title: str,
    summary: str,
    tags: list[str],
    action_points: list[str],
    thread_id: str,
    source: str,
) -> CreatedNote | None:
    """Save a processed note, at most once per voice message.

    Tags are matched against the taxonomy in code rather than trusted to the
    prompt: unknown ones are dropped and reported back. The taxonomy is read
    before the lock is taken, so a database failure leaves no lock behind.
    If saving fails, the lock is released and the error re-raised, so a retry
    can still save the note.

    Args:
        session: Open database session to read the tag taxonomy from.
        title: Short title, also used as the filename.
        summary: Main points of the voice message.
        tags: Requested tags, normalized like stored ones before matching.
        action_points: Tasks mentioned in the voice message.
        thread_id: Conversation the agent runs in.
        source: Raw transcript file, linked from the note's frontmatter.

    Returns:
        The saved file and any dropped tags, or None if a note was already
        saved for this voice message.
    """
    allowed = set(await get_all_tags(session))
    requested = list(dict.fromkeys(tag.strip().lower() for tag in tags))
    kept = [tag for tag in requested if tag in allowed]
    dropped = [tag for tag in requested if tag not in allowed]

    lock_key = _note_lock_key(thread_id, source)
    if not await check_and_set_idempotency(lock_key):
        logger.info(f"[tools] Note for '{source}' already saved, skipping")
        return None

    analysis = NoteAnalysis(
        title=title, summary=summary, tags=kept, action_points=action_points
    )
    try:
        filename = await save_processed_note(analysis, raw_filename=source)
    except Exception:
        await remove_idempotency_lock(lock_key)
        raise

    return CreatedNote(filename=filename, dropped_tags=dropped)
