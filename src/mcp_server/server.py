from fastmcp import FastMCP
from fastmcp.exceptions import ResourceError, ToolError
from fastmcp.tools import ToolResult
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from core.config import settings
from core.db import AsyncSessionLocal
from core.exceptions import DatabaseError, NoteNotFoundError, VectorStorageError
from mcp_server.auth import SharedTokenVerifier
from modules.ai.tools import core, texts
from modules.ai.tools.schemas import (
    FirstDay,
    FoundNotes,
    HitLimit,
    IncludeRaw,
    LastDay,
    NoteFilename,
    SearchQuery,
    TagFilter,
)

READ_ONLY = {"readOnlyHint": True}

mcp = FastMCP(
    "VoiceVault",
    instructions=(
        "The user's personal voice notes. "
        "Name the files of the notes your answer is based on."
    ),
    # The client sees what is wrong with its arguments and the texts of ToolError
    # and ResourceError. Any other error may contain paths or connection details,
    # so the client only learns that the call failed.
    mask_error_details=True,
    # Checked only over HTTP: a stdio client started this process itself.
    auth=(
        SharedTokenVerifier(settings.MCP_AUTH_TOKEN)
        if settings.MCP_AUTH_TOKEN
        else None
    ),
)


# The tools answer with ready text. Without output_schema=None FastMCP would send
# the same text a second time as structured content. Only search_notes adds data.
@mcp.tool(description=texts.SEARCH_NOTES, annotations=READ_ONLY, output_schema=None)
async def search_notes(
    query: SearchQuery,
    tags: TagFilter = None,
    date_from: FirstDay = None,
    date_to: LastDay = None,
    limit: HitLimit = 5,
) -> ToolResult:
    """Run the note search for an MCP client.

    Args:
        query: Free-text description of what to look for.
        tags: Keep notes that have at least one of these tags.
        date_from: First day to include.
        date_to: Last day to include.
        limit: Maximum number of notes to return.

    Returns:
        The found notes as text, or a short notice when nothing matched, and the
        same notes as data.

    Raises:
        ToolError: If the embedding model or Qdrant is unavailable.
    """
    try:
        hits = await core.search_notes(query, tags, date_from, date_to, limit)
    except VectorStorageError as e:
        raise ToolError(texts.SEARCH_UNAVAILABLE) from e
    return ToolResult(
        content=texts.format_hits(hits), structured_content=FoundNotes(hits=hits)
    )


@mcp.tool(description=texts.GET_NOTE, annotations=READ_ONLY, output_schema=None)
async def get_note(filename: NoteFilename, include_raw: IncludeRaw = False) -> str:
    """Read one note for an MCP client.

    Args:
        filename: Exact filename of the note.
        include_raw: Whether to add the raw transcript the note was made from.

    Returns:
        The full markdown of the note, with the transcript if asked.

    Raises:
        ToolError: If the note does not exist.
    """
    try:
        return await core.get_note(filename, include_raw)
    except NoteNotFoundError as e:
        raise ToolError(texts.note_not_found(filename)) from e


@mcp.tool(description=texts.LIST_TAGS, annotations=READ_ONLY, output_schema=None)
async def list_tags() -> str:
    """Read the tag taxonomy for an MCP client.

    Returns:
        Tag names separated by commas, or a notice when there are none.

    Raises:
        ToolError: If the database is unavailable.
    """
    try:
        async with AsyncSessionLocal() as session:
            tags = await core.list_tags(session)
    except DatabaseError as e:
        raise ToolError(texts.TAGS_UNAVAILABLE) from e
    return texts.format_tags(tags)


@mcp.resource(
    "note://{filename}",
    name="note",
    description="The full text of one note, by its exact filename.",
    mime_type="text/markdown",
)
async def note(filename: str) -> str:
    """Give an MCP client the text of a note by its address.

    Args:
        filename: Exact filename of the note, already decoded from the URI.

    Returns:
        The full markdown of the note.

    Raises:
        ResourceError: If the note does not exist.
    """
    try:
        return await core.get_note(filename)
    except NoteNotFoundError as e:
        raise ResourceError(texts.note_not_found(filename)) from e


@mcp.custom_route("/health", methods=["GET"])
async def health(_request: Request) -> PlainTextResponse:
    """Tell Docker that the server accepts requests.

    The route is open without the token, so it says nothing else.

    Args:
        _request: The HTTP request; FastMCP passes it to every route.

    Returns:
        The text "ok".
    """
    return PlainTextResponse("ok")


def main() -> None:
    """Serve MCP clients over the transport from the settings."""
    if settings.MCP_TRANSPORT == "stdio":
        mcp.run(transport="stdio", show_banner=False)
    else:
        mcp.run(
            transport="http",
            host=settings.MCP_HOST,
            port=settings.MCP_PORT,
            show_banner=False,
        )


if __name__ == "__main__":
    main()
