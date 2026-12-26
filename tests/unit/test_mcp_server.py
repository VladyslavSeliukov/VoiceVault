import os
import sys
from collections.abc import AsyncGenerator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import quote

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.utilities.tests import ASGIServer, asgi_server
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp.shared.exceptions import MCPError
from mcp.types import TextContent, TextResourceContents

from core.config import settings
from core.exceptions import DatabaseError, VectorStorageError
from mcp_server.server import main, mcp
from modules.ai.tools import texts
from modules.ai.tools.langchain import get_note_tool, list_tags_tool, search_notes_tool
from modules.ai.tools.schemas import FoundNotes
from modules.vector.schemas import NoteHit
from tests.helpers import run_with_env

TOKEN = os.environ["MCP_AUTH_TOKEN"]
AGENT_TOOLS: list[BaseTool] = [search_notes_tool, get_note_tool, list_tags_tool]


@pytest.fixture
async def client() -> AsyncGenerator[Client[Any], None]:
    """Connect to the server inside this process, without a transport.

    Yields:
        A client that has finished the MCP handshake.
    """
    async with Client(mcp) as connected:
        yield connected


@pytest.fixture
async def http_server() -> AsyncGenerator[ASGIServer, None]:
    """Serve the real HTTP app, with its token check, without opening a port.

    Yields:
        The server and the clients that can reach it.
    """
    async with asgi_server(mcp) as server:
        yield server


@pytest.fixture
def mock_search(mocker: Any) -> AsyncMock:
    """Replace the note search.

    Returns:
        Mock that finds nothing until a test gives it hits.
    """
    mock: AsyncMock = mocker.patch(
        "modules.ai.tools.core.search_notes", new_callable=AsyncMock, return_value=[]
    )
    return mock


@pytest.fixture
def mock_list_tags(mocker: Any) -> AsyncMock:
    """Replace the read of the tag taxonomy.

    Returns:
        Mock that takes a session and returns two tags.
    """
    mock: AsyncMock = mocker.patch(
        "modules.ai.tools.core.list_tags",
        new_callable=AsyncMock,
        return_value=["health", "work"],
    )
    return mock


@pytest.fixture
def mock_session_factory(mocker: Any) -> MagicMock:
    """Replace the database sessions the server opens.

    Returns:
        The patched session factory.
    """
    factory: MagicMock = mocker.patch("mcp_server.server.AsyncSessionLocal")
    return factory


async def _call(client: Client[Any], tool: str, **args: Any) -> tuple[str, bool]:
    """Call a tool the way an MCP client does.

    Args:
        client: Connected client.
        tool: Name of the tool.
        **args: Arguments of the call.

    Returns:
        The text of the reply and whether the server marked it as an error.
    """
    result = await client.call_tool(tool, args, raise_on_error=False)
    [content] = result.content
    assert isinstance(content, TextContent)
    if tool != "search_notes":
        assert result.structured_content is None, "the text is sent twice"
    return content.text, result.is_error


async def test_server_offers_the_same_tools_as_the_agent(client: Client[Any]) -> None:
    """Verifies names, descriptions and arguments match the LangChain tools.

    create_note is not offered: notes are made only from voice messages.
    """
    offered = {
        tool.name: (
            tool.description,
            tool.input_schema["properties"],
            tool.input_schema.get("required", []),
        )
        for tool in await client.list_tools()
    }

    expected = {}
    for agent_tool in AGENT_TOOLS:
        function = convert_to_openai_tool(agent_tool)["function"]
        schema = function["parameters"]
        expected[agent_tool.name] = (
            function["description"],
            schema["properties"],
            schema.get("required", []),
        )
    assert offered == expected


async def test_tools_are_marked_as_read_only(client: Client[Any]) -> None:
    """Verifies clients are told that no tool changes anything."""
    for tool in await client.list_tools():
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True


async def test_search_notes_passes_arguments_and_formats_hits(
    client: Client[Any], mock_search: AsyncMock
) -> None:
    """Verifies every filter reaches the search and hits come back as text."""
    mock_search.return_value = [
        NoteHit(
            filepath="Gym plan.md",
            score=0.81,
            tags=["health"],
            created_at=datetime(2026, 11, 3, tzinfo=UTC),
            snippet="Go three times a week.",
        )
    ]

    text, is_error = await _call(
        client,
        "search_notes",
        query="gym",
        tags=["health"],
        date_from="2026-11-01",
        date_to="2026-11-30",
        limit=3,
    )

    assert not is_error
    assert text == (
        "- Gym plan.md | created: 2026-11-03 | tags: health | score: 0.81\n"
        "  Go three times a week."
    )
    mock_search.assert_awaited_once_with(
        "gym", ["health"], date(2026, 11, 1), date(2026, 11, 30), 3
    )


@pytest.mark.parametrize("found", [[], [NoteHit(filepath="Gym plan.md", score=0.81)]])
async def test_search_notes_sends_the_hits_as_data_too(
    client: Client[Any], mock_search: AsyncMock, found: list[NoteHit]
) -> None:
    """Verifies a program can read the filenames without parsing the text."""
    mock_search.return_value = found

    result = await client.call_tool("search_notes", {"query": "gym"})

    assert FoundNotes.model_validate(result.structured_content) == FoundNotes(
        hits=found
    )


async def test_search_notes_reports_unavailable_storage(
    client: Client[Any], mock_search: AsyncMock
) -> None:
    """Verifies the client is told not to retry, without connection details."""
    mock_search.side_effect = VectorStorageError("qdrant:6333 refused")

    assert await _call(client, "search_notes", query="gym") == (
        texts.SEARCH_UNAVAILABLE,
        True,
    )


async def test_search_notes_rejects_invalid_arguments(
    client: Client[Any], mock_search: AsyncMock
) -> None:
    """Verifies the client is told which argument is wrong, so it can fix it."""
    text, is_error = await _call(client, "search_notes", query="gym", limit=99)

    assert is_error
    assert "limit" in text
    assert "less than or equal to 20" in text
    mock_search.assert_not_awaited()


@pytest.mark.parametrize("query", ["", " \n"], ids=["empty", "blank"])
async def test_search_notes_rejects_a_query_without_words(
    client: Client[Any], mock_search: AsyncMock, query: str
) -> None:
    """Verifies the client learns what to fix, as the agent does."""
    text, is_error = await _call(client, "search_notes", query=query)

    assert is_error
    assert "String should have at least 1 character" in text
    mock_search.assert_not_awaited()


async def test_unexpected_error_does_not_leak_its_text(
    client: Client[Any], mock_search: AsyncMock
) -> None:
    """Verifies the text of an error we did not expect stays on the server."""
    mock_search.side_effect = RuntimeError("password=hunter2")

    text, is_error = await _call(client, "search_notes", query="gym")

    assert is_error
    assert "hunter2" not in text


async def test_get_note_reads_the_note_and_its_transcript(client: Client[Any]) -> None:
    """Verifies the note comes from the vault, with its transcript only if asked."""
    vault = Path(settings.OBSIDIAN_DIR)
    note = "---\nsource: '[[raw.md]]'\n---\n\nTrain with a coach."
    (vault / "Processed" / "Gym plan.md").write_text(note)
    (vault / "RAW" / "raw.md").write_text("The coach is Anna.")

    short, _ = await _call(client, "get_note", filename="Gym plan.md")
    full, _ = await _call(client, "get_note", filename="Gym plan.md", include_raw=True)

    assert short == note
    assert full.startswith(note)
    assert "The coach is Anna." in full


@pytest.mark.parametrize("filename", ["Nope.md", "../RAW/raw.md"])
async def test_get_note_reports_missing_note(
    client: Client[Any], filename: str
) -> None:
    """Verifies a path outside 'Processed' looks the same as a missing note."""
    (Path(settings.OBSIDIAN_DIR) / "RAW" / "raw.md").write_text("The coach is Anna.")

    assert await _call(client, "get_note", filename=filename) == (
        texts.note_not_found(filename),
        True,
    )


async def test_list_tags_reads_in_its_own_session(
    client: Client[Any], mock_list_tags: AsyncMock, mock_session_factory: MagicMock
) -> None:
    """Verifies the call gets its own session and closes it."""
    session_context = mock_session_factory.return_value

    assert await _call(client, "list_tags") == ("health, work", False)

    mock_list_tags.assert_awaited_once_with(session_context.__aenter__.return_value)
    session_context.__aexit__.assert_awaited_once()


@pytest.mark.usefixtures("mock_session_factory")
async def test_list_tags_reports_database_error(
    client: Client[Any], mock_list_tags: AsyncMock
) -> None:
    """Verifies a stopped database is reported as text the model can act on."""
    mock_list_tags.side_effect = DatabaseError("connection refused")

    assert await _call(client, "list_tags") == (texts.TAGS_UNAVAILABLE, True)


async def test_server_offers_notes_as_a_resource(client: Client[Any]) -> None:
    """Verifies clients see one address template that covers every note."""
    [template] = await client.list_resource_templates()

    assert template.uri_template == "note://{filename}"
    assert template.mime_type == "text/markdown"


@pytest.mark.parametrize(
    "filename", ["Gym plan.md", "Café résumé.md", "50% off.md", "Trip: day 1?.md"]
)
async def test_note_resource_returns_the_text(
    client: Client[Any], filename: str
) -> None:
    """Verifies filenames survive the encoding a URI needs."""
    note = "---\ntype: Analysed\n---\n\nTrain with a coach."
    (Path(settings.OBSIDIAN_DIR) / "Processed" / filename).write_text(note)

    [content] = await client.read_resource(f"note://{quote(filename, safe='')}")

    assert isinstance(content, TextResourceContents)
    assert content.text == note


async def test_note_resource_reports_missing_note(client: Client[Any]) -> None:
    """Verifies the client learns which note is missing."""
    with pytest.raises(MCPError, match="Note 'Nope.md' not found"):
        await client.read_resource("note://Nope.md")


@pytest.mark.parametrize("path", ["../RAW/raw.md", "..%2FRAW%2Fraw.md"])
async def test_note_resource_cannot_leave_the_folder(
    client: Client[Any], path: str
) -> None:
    """Verifies an address cannot point outside 'Processed', encoded or not."""
    (Path(settings.OBSIDIAN_DIR) / "RAW" / "raw.md").write_text("The coach is Anna.")

    with pytest.raises(MCPError, match="not found"):
        await client.read_resource(f"note://{path}")


@pytest.mark.parametrize(
    "authorization",
    [None, "Bearer wrong", "Bearer töken", f"Bearer {TOKEN[:-1]}", f"Basic {TOKEN}"],
    ids=["none", "wrong", "not ascii", "cut", "other scheme"],
)
async def test_http_without_the_token_gets_401(
    http_server: ASGIServer, authorization: str | None
) -> None:
    """Verifies nobody gets to the notes without the exact token."""
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    headers = {b"Authorization": authorization.encode()} if authorization else None

    async with http_server.http_client() as http:
        response = await http.post(http_server.url, json=request, headers=headers)

    assert response.status_code == 401
    assert "bearer" in response.headers["www-authenticate"].lower()


async def test_http_with_the_token_offers_the_tools(http_server: ASGIServer) -> None:
    """Verifies a client with the token can list the tools and call one."""
    async with http_server.client(auth=TOKEN) as client:
        names = {tool.name for tool in await client.list_tools()}
        reply = await _call(client, "get_note", filename="Nope.md")

    assert names == {tool.name for tool in AGENT_TOOLS}
    assert reply == (texts.note_not_found("Nope.md"), True)


async def test_health_is_open_without_the_token(http_server: ASGIServer) -> None:
    """Verifies Docker can check the server without knowing the secret."""
    async with http_server.http_client() as http:
        response = await http.get("/health")

    assert (response.status_code, response.text) == (200, "ok")


def test_transport_comes_from_settings(
    mocker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies the server listens where the settings say, stdio by default."""
    run = mocker.patch.object(mcp, "run")

    main()
    run.assert_called_once_with(transport="stdio", show_banner=False)

    monkeypatch.setattr(settings, "MCP_TRANSPORT", "http")
    monkeypatch.setattr(settings, "MCP_HOST", "0.0.0.0")
    monkeypatch.setattr(settings, "MCP_PORT", 8123)
    main()
    run.assert_called_with(
        transport="http", host="0.0.0.0", port=8123, show_banner=False
    )


def test_start_prints_nothing_to_stdout() -> None:
    """Verifies nothing gets into the protocol channel before the server starts."""
    assert run_with_env("import mcp_server.server").stdout == ""


async def test_server_answers_over_stdio(tmp_path: Path) -> None:
    """Verifies the server answers when a client starts it as a process.

    This is how Claude Desktop runs it, without a token. The other tests talk to
    the server in memory, so they would not notice a module that breaks the start.
    """
    log_file = tmp_path / "server.log"
    env = {**os.environ, "PYTHONPATH": "src", "OBSIDIAN_DIR": str(tmp_path)}
    del env["MCP_AUTH_TOKEN"]
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        env=env,
        log_file=log_file,
    )

    async with Client(transport, timeout=30) as client:
        assert len(await client.list_tools()) == len(AGENT_TOOLS)
        text, is_error = await _call(client, "get_note", filename="Nope.md")

    assert (text, is_error) == (texts.note_not_found("Nope.md"), True)
    assert "File not found" in log_file.read_text()
