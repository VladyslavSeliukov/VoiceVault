from datetime import date

from langchain_core.tools import StructuredTool

from modules.ai.tools import core
from modules.ai.tools.schemas import SearchNotesArgs
from modules.vector.schemas import NoteHit


def _format_hit(hit: NoteHit) -> str:
    """Render one search hit as a single line the model can read.

    Args:
        hit: The search hit to render.

    Returns:
        A line with the path, creation day, tags and similarity score.
    """
    created = hit.created_at.date().isoformat() if hit.created_at else "unknown"
    tags = ", ".join(hit.tags) or "none"
    return (
        f"- {hit.filepath} | created: {created} | tags: {tags} | score: {hit.score:.2f}"
    )


async def _search_notes(
    query: str,
    tags: list[str] | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = 5,
) -> str:
    """Run the note search and format hits as the tool message content.

    Args:
        query: Free-text description of what to look for.
        tags: Keep notes that have at least one of these tags.
        date_from: First day to include.
        date_to: Last day to include.
        limit: Maximum number of notes to return.

    Returns:
        One line per hit, or a short notice when nothing matched.
    """
    hits = await core.search_notes(query, tags, date_from, date_to, limit)
    if not hits:
        return "No matching notes found."
    return "\n".join(_format_hit(hit) for hit in hits)


search_notes_tool = StructuredTool.from_function(
    coroutine=_search_notes,
    name="search_notes",
    description=(
        "Search the user's personal voice notes by meaning. Use it whenever the "
        "user asks what they said, planned or noted about something. Add tags or "
        "a date range only when the user mentions them, and turn relative dates "
        "like 'in November' or 'last week' into exact days."
    ),
    args_schema=SearchNotesArgs,
)
