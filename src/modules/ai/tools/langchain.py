from datetime import date

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool, ToolException
from pydantic import ValidationError

from core.db import AsyncSessionLocal
from core.exceptions import (
    BufferStateError,
    DatabaseError,
    NoteNotFoundError,
    VaultIOError,
)
from modules.ai.tools import core
from modules.ai.tools.schemas import CreateNoteArgs, GetNoteArgs, SearchNotesArgs
from modules.vector.schemas import NoteHit


def _format_validation_error(error: ValidationError) -> str:
    """Describe invalid tool arguments so the model can fix its next call.

    Args:
        error: The error raised while validating the tool arguments.

    Returns:
        One line listing each invalid field and what is wrong with it.
    """
    problems = []
    for err in error.errors():
        field = ".".join(str(part) for part in err["loc"])
        problems.append(f"{field}: {err['msg']}")

    summary = "; ".join(problems)
    return f"Invalid arguments: {summary}. Fix them and call the tool again."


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


async def _search_notes(
    query: str,
    tags: list[str] | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = 5,
) -> tuple[str, list[str]]:
    """Run the note search and format hits as the tool message content.

    Args:
        query: Free-text description of what to look for.
        tags: Keep notes that have at least one of these tags.
        date_from: First day to include.
        date_to: Last day to include.
        limit: Maximum number of notes to return.

    Returns:
        The hits as text, or a short notice when nothing matched, for the model;
        and the paths of the found notes, kept as the message artifact.
    """
    hits = await core.search_notes(query, tags, date_from, date_to, limit)
    if not hits:
        return "No matching notes found.", []
    content = "\n".join(_format_hit(hit) for hit in hits)
    return content, [hit.filepath for hit in hits]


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
    response_format="content_and_artifact",
    handle_validation_error=_format_validation_error,
)


async def _get_note(filename: str, include_raw: bool = False) -> tuple[str, list[str]]:
    """Read a note and turn a missing file into an error the model can act on.

    Args:
        filename: Exact filename of the note.
        include_raw: Whether to add the raw transcript the note was made from.

    Returns:
        The full markdown of the note for the model, with the transcript if asked,
        and the filename, kept as the message artifact.

    Raises:
        ToolException: If the note does not exist; the tool reports the message
            to the model instead of failing.
    """
    try:
        content = await core.get_note(filename, include_raw)
    except NoteNotFoundError as e:
        msg = f"Note '{filename}' not found. Call search_notes to get exact filenames."
        raise ToolException(msg) from e
    return content, [filename]


get_note_tool = StructuredTool.from_function(
    coroutine=_get_note,
    name="get_note",
    description=(
        "Read one note by its exact filename. A note is a short summary of a voice "
        "message, so small details like names, prices or exact words may be "
        "missing from it. They are in the full transcript: call this tool with "
        "include_raw=true before you say that the notes do not have the answer."
    ),
    args_schema=GetNoteArgs,
    response_format="content_and_artifact",
    handle_tool_error=True,
    handle_validation_error=_format_validation_error,
)


async def _list_tags() -> str:
    """Read the tag taxonomy in a session that lives for this one call.

    Returns:
        Tag names separated by commas, or a notice when there are none.

    Raises:
        ToolException: If the database is unavailable; the tool reports the
            message to the model instead of failing.
    """
    try:
        async with AsyncSessionLocal() as session:
            tags = await core.list_tags(session)
    except DatabaseError as e:
        msg = (
            "Tags are unavailable due to a database error. "
            "Do not retry; tell the user to try again later."
        )
        raise ToolException(msg) from e

    if not tags:
        return "No tags exist yet."
    return ", ".join(tags)


list_tags_tool = StructuredTool.from_function(
    coroutine=_list_tags,
    name="list_tags",
    description="List every tag a note can be labelled with.",
    handle_tool_error=True,
    handle_validation_error=_format_validation_error,
)


async def _create_note(
    title: str,
    summary: str,
    config: RunnableConfig,
    tags: list[str] | None = None,
    action_points: list[str] | None = None,
) -> str:
    """Save a note for the voice message this conversation started from.

    `config` is filled in by LangChain and is not part of the model's schema.
    A missing `thread_id` or `source` is a bug in the code that started the
    agent, not something the model can fix, so it is not reported as text.

    Args:
        title: Short title, also used as the filename.
        summary: Main points of the voice message.
        config: Run config carrying `thread_id` and `source` in `configurable`.
        tags: Requested tags.
        action_points: Tasks mentioned in the voice message.

    Returns:
        A confirmation with the filename, or a notice that the note exists.

    Raises:
        ToolException: If storage fails; the tool reports the message to the
            model instead of failing.
    """
    configurable = config.get("configurable", {})
    thread_id: str = configurable["thread_id"]
    source: str = configurable["source"]

    try:
        async with AsyncSessionLocal() as session:
            created = await core.create_note(
                session,
                title=title,
                summary=summary,
                tags=tags or [],
                action_points=action_points or [],
                thread_id=thread_id,
                source=source,
            )
    except (DatabaseError, VaultIOError, BufferStateError) as e:
        msg = (
            "The note was not saved due to a storage error. "
            "Do not retry; tell the user to try again later."
        )
        raise ToolException(msg) from e

    if created is None:
        return "A note for this voice message is already saved. Do not create it again."

    reply = f"Saved note '{created.filename}'."
    if created.dropped_tags:
        reply += f" Dropped unknown tags: {', '.join(created.dropped_tags)}."
    return reply


create_note_tool = StructuredTool.from_function(
    coroutine=_create_note,
    name="create_note",
    description=(
        "Save a new note from the user's voice message. "
        "Call list_tags first and use only those tags."
    ),
    args_schema=CreateNoteArgs,
    handle_tool_error=True,
    handle_validation_error=_format_validation_error,
)
