"""What a model reads about the note tools: descriptions, results and errors.

Shared by every wrapper around `core`, so the agent and MCP clients get the same
words whichever way they call a tool.
"""

from modules.vector.schemas import NoteHit

SEARCH_NOTES = (
    "Search the user's personal voice notes by meaning. Use it whenever the "
    "user asks what they said, planned or noted about something. Add tags or "
    "a date range only when the user mentions them, and turn relative dates "
    "like 'in November' or 'last week' into exact days."
)
GET_NOTE = (
    "Read one note by its exact filename. A note is a short summary of a voice "
    "message, so small details like names, prices or exact words may be "
    "missing from it. They are in the full transcript: call this tool with "
    "include_raw=true before you say that the notes do not have the answer."
)
LIST_TAGS = "List every tag a note can be labelled with."

SEARCH_UNAVAILABLE = (
    "Search is unavailable due to an embedding model or vector database error. "
    "Do not retry; tell the user to try again later."
)
TAGS_UNAVAILABLE = (
    "Tags are unavailable due to a database error. "
    "Do not retry; tell the user to try again later."
)


def _format_hit(hit: NoteHit) -> str:
    """Render one search hit as text the model can read.

    Args:
        hit: The search hit to render.

    Returns:
        A line with the path, creation day, tags and similarity score, and
        below it the beginning of the note's text if it was indexed.
    """
    created = hit.created_at.date().isoformat() if hit.created_at else "unknown"
    tags = ", ".join(hit.tags) or "none"
    line = (
        f"- {hit.filepath} | created: {created} | tags: {tags} | score: {hit.score:.2f}"
    )
    return f"{line}\n  {hit.snippet}" if hit.snippet else line


def format_hits(hits: list[NoteHit]) -> str:
    """Render the result of a note search.

    Args:
        hits: The found notes, best first.

    Returns:
        The hits one under another, or a short notice when nothing matched.
    """
    if not hits:
        return "No matching notes found."
    return "\n".join(_format_hit(hit) for hit in hits)


def format_tags(tags: list[str]) -> str:
    """Render the tag taxonomy.

    Args:
        tags: All tag names.

    Returns:
        Tag names separated by commas, or a notice when there are none.
    """
    return ", ".join(tags) or "No tags exist yet."


def note_not_found(filename: str) -> str:
    """Tell the model that a note does not exist and what to do about it.

    Args:
        filename: The filename the model asked for.

    Returns:
        The error text.
    """
    return f"Note '{filename}' not found. Call search_notes to get exact filenames."
