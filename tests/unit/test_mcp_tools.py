import asyncio
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import uvicorn
from fastmcp import Client
from fastmcp.utilities.http import find_available_port
from fastmcp.utilities.tests import asgi_server
from langchain.mcp import MCPAdapter
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp.shared.exceptions import MCPError

from core.config import settings
from core.exceptions import VectorStorageError
from mcp_server.server import mcp
from modules.agent.runtime import AGENT_TOOLS, load_agent_tools
from modules.agent.sources import collect_sources
from modules.ai.agent.graph import build_agent_graph
from modules.ai.agent.state import new_question
from modules.ai.tools import texts
from modules.ai.tools.mcp import build_mcp_client, load_mcp_tools
from modules.vector.schemas import NoteHit
from tests.unit.test_agent_graph import ScriptedChatModel

TOKEN = os.environ["MCP_AUTH_TOKEN"]
QUESTION_ID = "ask-1"


@pytest.fixture
async def mcp_tools() -> AsyncGenerator[list[BaseTool], None]:
    """Load the tools over HTTP from the real server, without opening a port.

    Yields:
        The tools the agent gets with AGENT_TOOLS_SOURCE=mcp.
    """
    async with asgi_server(mcp) as server:
        yield await load_mcp_tools(server.client(auth=TOKEN))


@pytest.fixture(autouse=True)
def mock_search(mocker: Any) -> AsyncMock:
    """Replace the note search behind both the local and the remote tool.

    Returns:
        Mock that finds two notes.
    """
    found = [
        NoteHit(filepath="Gym plan.md", score=0.81, snippet="Three times a week."),
        NoteHit(
            filepath="work/Plan.md",
            score=0.52,
            tags=["work"],
            created_at=datetime(2026, 11, 3, tzinfo=UTC),
        ),
    ]
    mock: AsyncMock = mocker.patch(
        "modules.ai.tools.core.search_notes", new_callable=AsyncMock, return_value=found
    )
    return mock


@pytest.fixture(autouse=True)
def note() -> None:
    """Put one note into the vault of the test."""
    path = Path(settings.OBSIDIAN_DIR) / "Processed" / "Gym plan.md"
    path.write_text("Train with a coach.")


async def _reply(tools: list[BaseTool], name: str, **args: Any) -> dict[str, Any]:
    """Call a tool the way the graph does.

    Args:
        tools: Tools of one source.
        name: Name of the tool.
        **args: Arguments chosen by the model.

    Returns:
        Everything the tool message holds, except its random id.
    """
    call = {"type": "tool_call", "id": "call", "name": name, "args": args}
    message = await next(tool for tool in tools if tool.name == name).ainvoke(call)
    assert isinstance(message, ToolMessage)
    return message.model_dump(exclude={"id"})


@asynccontextmanager
async def _server_on(port: int) -> AsyncGenerator[None, None]:
    """Run the server on a real port and stop it the way Docker does.

    run_server_async of FastMCP leaves the port taken, so it cannot restart.

    Args:
        port: Port to listen on.

    Yields:
        Nothing, once the server accepts connections.
    """
    server = uvicorn.Server(
        uvicorn.Config(mcp.http_app(), port=port, log_level="error")
    )
    serving = asyncio.create_task(server.serve())
    async with asyncio.timeout(5):
        while not server.started:
            await asyncio.sleep(0.01)
    try:
        yield
    finally:
        server.should_exit = True
        await serving


def _call(name: str, **args: Any) -> AIMessage:
    """Script a model reply that calls one tool.

    Args:
        name: Name of the tool.
        **args: Arguments of the call.

    Returns:
        The reply.
    """
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{name}-1"}])


async def test_model_sees_the_same_tools(mcp_tools: list[BaseTool]) -> None:
    """Verifies names, descriptions and arguments do not depend on the source.

    The only extra is additionalProperties, with which FastMCP says that it
    accepts no unknown arguments.
    """
    remote = [convert_to_openai_tool(tool)["function"] for tool in mcp_tools]
    for function in remote:
        assert function["parameters"].pop("additionalProperties") is False

    local = [convert_to_openai_tool(tool)["function"] for tool in AGENT_TOOLS]
    for function in [*local, *remote]:
        function["parameters"].setdefault("required", [])
    assert remote == local


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("search_notes", {"query": "gym", "date_from": "2026-11-01"}),
        ("get_note", {"filename": "Gym plan.md"}),
        ("get_note", {"filename": "Gym plan.md", "include_raw": True}),
    ],
    ids=["search", "note", "note with transcript"],
)
async def test_reply_is_the_same_as_the_local_one(
    mcp_tools: list[BaseTool], name: str, args: dict[str, Any]
) -> None:
    """Verifies text, filenames and status match, field by field."""
    remote = await _reply(mcp_tools, name, **args)

    assert remote == await _reply(AGENT_TOOLS, name, **args)
    assert remote["artifact"]


async def test_empty_search_is_the_same_as_the_local_one(
    mcp_tools: list[BaseTool], mock_search: AsyncMock
) -> None:
    """Verifies nothing found is a normal reply without filenames."""
    mock_search.return_value = []

    remote = await _reply(mcp_tools, "search_notes", query="gym")

    assert remote == await _reply(AGENT_TOOLS, "search_notes", query="gym")
    assert remote["artifact"] == []


async def test_tags_are_plain_text(mcp_tools: list[BaseTool], mocker: Any) -> None:
    """Verifies a tool that is not about notes reports no filenames."""
    mocker.patch("mcp_server.server.AsyncSessionLocal")
    mocker.patch(
        "modules.ai.tools.core.list_tags",
        new_callable=AsyncMock,
        return_value=["health", "work"],
    )

    reply = await _reply(mcp_tools, "list_tags")

    assert (reply["content"], reply["artifact"]) == ("health, work", None)


async def test_missing_note_is_an_error_without_filenames(
    mcp_tools: list[BaseTool],
) -> None:
    """Verifies a note that was not read cannot become a source."""
    reply = await _reply(mcp_tools, "get_note", filename="Nope.md")

    assert reply["content"][0]["text"] == texts.note_not_found("Nope.md")
    assert (reply["status"], reply["artifact"]) == ("error", None)


async def test_unavailable_search_is_told_to_the_model(
    mcp_tools: list[BaseTool], mock_search: AsyncMock
) -> None:
    """Verifies a broken Qdrant behind the server does not break the run."""
    mock_search.side_effect = VectorStorageError("qdrant:6333 refused")

    reply = await _reply(mcp_tools, "search_notes", query="gym")

    assert reply["status"] == "error"
    assert reply["content"][0]["text"] == texts.SEARCH_UNAVAILABLE


@pytest.mark.parametrize(
    ("steps", "sources"),
    [
        ([_call("search_notes", query="gym")], ["Gym plan.md", "work/Plan.md"]),
        (
            [
                _call("search_notes", query="gym"),
                _call("get_note", filename="Gym plan.md"),
            ],
            ["Gym plan.md"],
        ),
    ],
    ids=["found", "opened"],
)
async def test_dialog_has_the_same_sources_from_both_places(
    mcp_tools: list[BaseTool], steps: list[AIMessage], sources: list[str]
) -> None:
    """Verifies the bot lists the same notes under the same answer."""
    verdict = _call("GradeResult", relevant=True, reason="fits")
    histories: list[list[AnyMessage]] = []
    for tools in (AGENT_TOOLS, mcp_tools):
        search, *opened = steps
        replies = [search, verdict, *opened, AIMessage("Three times a week.")]
        graph = build_agent_graph(ScriptedChatModel(replies=replies), tools)
        question = HumanMessage("How often do I train?", id=QUESTION_ID)
        state = await graph.ainvoke(new_question(question))
        histories.append(state["messages"])

    local, remote = histories
    assert collect_sources(remote, QUESTION_ID, relevant=True) == sources
    assert collect_sources(local, QUESTION_ID, relevant=True) == sources
    assert [m.text for m in remote] == [m.text for m in local]


async def test_tools_survive_a_server_restart() -> None:
    """Verifies a stopped server is an error for the model, not for the worker.

    The same tools work again once the server is back, so the worker does not
    have to be restarted with it.
    """
    port = find_available_port()
    async with _server_on(port):
        client = Client(f"http://127.0.0.1:{port}/mcp", auth=TOKEN)
        tools = await load_mcp_tools(client)

    stopped = await _reply(tools, "get_note", filename="Gym plan.md")
    async with _server_on(port):
        back = await _reply(tools, "get_note", filename="Gym plan.md")

    assert stopped["status"] == "error"
    assert "may be unavailable" in str(stopped["content"])
    assert str(port) not in str(stopped["content"]), "the address is for the log only"
    assert back["content"] == "Train with a coach."


async def test_agent_loads_its_tools_from_the_server_in_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies the address and the token of the client come from settings."""
    port = find_available_port()
    monkeypatch.setattr(settings, "AGENT_TOOLS_SOURCE", "mcp")
    monkeypatch.setattr(settings, "MCP_SERVER_URL", f"http://127.0.0.1:{port}/mcp")

    async with _server_on(port):
        tools = await load_agent_tools()

    assert [tool.name for tool in tools] == [tool.name for tool in AGENT_TOOLS]
    assert not any(tool in AGENT_TOOLS for tool in tools)


async def test_agent_uses_the_local_tools_by_default() -> None:
    """Verifies the MCP server is not needed unless the settings ask for it."""
    assert await load_agent_tools() is AGENT_TOOLS


async def test_stopped_server_stops_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies the agent does not silently fall back to the local tools."""
    port = find_available_port()
    monkeypatch.setattr(settings, "AGENT_TOOLS_SOURCE", "mcp")
    monkeypatch.setattr(settings, "MCP_SERVER_URL", f"http://127.0.0.1:{port}/mcp")

    with pytest.raises(RuntimeError, match="failed to connect"):
        await load_agent_tools()


async def test_slow_server_does_not_hold_the_agent(
    monkeypatch: pytest.MonkeyPatch, mock_search: AsyncMock
) -> None:
    """Verifies MCP_TIMEOUT ends the wait and the model is told about it."""

    async def never_answer(*_args: Any) -> None:
        """Wait longer than any test."""
        await asyncio.sleep(60)

    mock_search.side_effect = never_answer
    port = find_available_port()
    monkeypatch.setattr(settings, "MCP_SERVER_URL", f"http://127.0.0.1:{port}/mcp")
    monkeypatch.setattr(settings, "MCP_TIMEOUT", 0.5)

    async with _server_on(port):
        tools = await load_mcp_tools(build_mcp_client())
        reply = await _reply(tools, "search_notes", query="gym")

    assert reply["status"] == "error"
    assert "timed out" in reply["content"][0]["text"]


async def test_wrong_token_fails_at_loading() -> None:
    """Verifies a wrong token is found at startup, not at the first question."""
    async with asgi_server(mcp) as server:
        with pytest.raises(MCPError):
            await load_mcp_tools(server.client(auth="wrong"))


async def test_other_kind_of_tool_is_refused(mocker: Any) -> None:
    """Verifies a new version of the adapter cannot change the tools unnoticed."""
    tool = mocker.Mock(spec=BaseTool)
    tool.name = "search_notes"
    mocker.patch.object(MCPAdapter, "list_tools", AsyncMock(return_value=[tool]))

    with pytest.raises(TypeError, match="search_notes"):
        await load_mcp_tools(Client("http://mcp:8000/mcp"))
