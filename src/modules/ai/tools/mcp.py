from typing import Any

from fastmcp import Client
from langchain.mcp import MCPAdapter
from langchain_core.tools import BaseTool, StructuredTool

from core.config import settings
from modules.ai.tools.langchain import get_note_tool, search_notes_tool
from modules.ai.tools.schemas import FoundNotes


def _filenames(
    tool_name: str, arguments: dict[str, Any], artifact: Any
) -> list[str] | None:
    """Name the notes behind a successful call, as the local tools do.

    Args:
        tool_name: The called tool.
        arguments: What the model called it with.
        artifact: What the adapter kept of the reply besides the text.

    Returns:
        Filenames of the notes, or None for a tool that is not about notes.
    """
    if tool_name == search_notes_tool.name:
        found = FoundNotes.model_validate(artifact["structured_content"])
        return [hit.filepath for hit in found.hits]
    if tool_name == get_note_tool.name:
        return [arguments["filename"]]
    return None


def _like_local(tool: BaseTool) -> StructuredTool:
    """Make a remote tool answer in the same form as the local one.

    The adapter returns the text as a list of blocks and drops the filenames
    into its own structure. The rest of the agent expects plain text and a list
    of filenames, and does not have to know where a tool runs.

    A failed call raises inside the adapter's coroutine and is reported to the
    model by the adapter, so only successful replies are converted.

    Args:
        tool: A tool made by the adapter.

    Returns:
        A copy with the same name, arguments and error handling.

    Raises:
        TypeError: If the adapter made a tool of another kind.
    """
    if not isinstance(tool, StructuredTool) or tool.coroutine is None:
        raise TypeError(f"MCP tool {tool.name!r} has no coroutine to wrap.")
    call = tool.coroutine

    async def call_like_local(**arguments: Any) -> tuple[str, list[str] | None]:
        """Call the remote tool and convert its reply.

        Args:
            **arguments: Arguments chosen by the model.

        Returns:
            The text for the model and the filenames for the program.
        """
        blocks, artifact = await call(**arguments)
        text = "".join(block["text"] for block in blocks)
        return text, _filenames(tool.name, arguments, artifact)

    return tool.model_copy(update={"coroutine": call_like_local})


def build_mcp_client() -> Client[Any]:
    """Build a client of the MCP server from settings.

    Returns:
        A client that is not connected yet.
    """
    token = settings.MCP_AUTH_TOKEN
    return Client(
        settings.MCP_SERVER_URL,
        auth=token.get_secret_value() if token else None,
        timeout=settings.MCP_TIMEOUT,
    )


async def load_mcp_tools(client: Client[Any]) -> list[BaseTool]:
    """Ask an MCP server for its tools and make them usable by the agent.

    Each tool keeps the client and connects again for every call, so the tools
    survive a restart of the server.

    Args:
        client: Client of the server, with its address and token.

    Returns:
        The server's tools, which answer like the local ones.
    """
    return [_like_local(tool) for tool in await MCPAdapter(client).list_tools()]
