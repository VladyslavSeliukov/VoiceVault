from datetime import UTC, date, datetime, time, timedelta

from modules.ai.embeddings import generate_embedding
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
