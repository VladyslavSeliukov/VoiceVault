from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from core.exceptions import NoteNotFoundError
from modules.ai.embeddings import generate_embedding
from modules.obsidian.service import read_note_content
from modules.tags.service import get_all_tags
from modules.vector import qdrant
from modules.vector.schemas import NoteHit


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


async def get_note(filename: str) -> str:
    """Return the full text of a processed note.

    Paths that point outside the 'Processed' folder are treated as missing,
    so the caller cannot tell them apart from a note that does not exist.

    Args:
        filename: Name of the note inside the vault's 'Processed' folder.

    Returns:
        The note's markdown, including its frontmatter.

    Raises:
        NoteNotFoundError: If the note is missing, unreadable or outside
            the 'Processed' folder.
    """
    content = await read_note_content(filename)
    if content is None:
        raise NoteNotFoundError(filename)
    return content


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
