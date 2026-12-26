from typing import Any, get_args

from langchain_core.tools import BaseTool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from core.config import settings
from core.logger import logger
from core.metrics.definitions import AgentMetrics
from modules.agent.schemas import AgentErrorType
from modules.ai.agent.graph import UNKNOWN_TOOL
from modules.ai.tools.langchain import get_note_tool, list_tags_tool, search_notes_tool
from modules.ai.tools.mcp import build_mcp_client, load_mcp_tools

CheckpointPool = AsyncConnectionPool[AsyncConnection[DictRow]]

# create_note is left out: it needs the voice message's 'source' in the config.
AGENT_TOOLS: list[BaseTool] = [search_notes_tool, get_note_tool, list_tags_tool]

# Settings the checkpointer relies on: autocommit lets setup() run
# CREATE INDEX CONCURRENTLY, dict_row matches its row["column"] reads, and
# prepare_threshold=0 keeps it working behind a transaction-mode PgBouncer.
CONNECTION_KWARGS: dict[str, Any] = {
    "autocommit": True,
    "row_factory": dict_row,
    "prepare_threshold": 0,
}


async def open_checkpoint_pool() -> CheckpointPool:
    """Open the connection pool the agent checkpointer writes through.

    Waits for the first connection, so a wrong DSN or a stopped database fails
    the worker at startup instead of at the first question. A few connections
    serve many concurrent tasks, since a task holds one only while a checkpoint
    is read or written.

    Returns:
        An open pool of dict-row connections.
    """
    pool = CheckpointPool(
        settings.POSTGRES_DSN,
        connection_class=AsyncConnection[DictRow],
        kwargs=CONNECTION_KWARGS,
        min_size=settings.AGENT_CHECKPOINT_POOL_MIN_SIZE,
        max_size=settings.AGENT_CHECKPOINT_POOL_MAX_SIZE,
        open=False,
    )
    await pool.open(wait=True)
    return pool


async def create_checkpointer(pool: CheckpointPool) -> AsyncPostgresSaver:
    """Create the Postgres checkpointer and bring its tables up to date.

    setup() is idempotent: it creates the tables on the first run and applies
    only missing migrations afterwards, so calling it on every start is safe.

    Args:
        pool: Open pool from open_checkpoint_pool.

    Returns:
        A checkpointer ready to be passed to the agent graph.
    """
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    return checkpointer


async def load_agent_tools() -> list[BaseTool]:
    """Get the agent's tools from the place the settings name.

    Called once at worker startup. If the MCP server does not answer, the error
    stops the start: falling back to the local tools would hide that the server
    is down. Taskiq starts the worker process again until the server is up.

    Returns:
        The tools to build the agent graph with.
    """
    if settings.AGENT_TOOLS_SOURCE == "local":
        return AGENT_TOOLS
    logger.info(f"[agent] Loading tools from {settings.MCP_SERVER_URL}")
    return await load_mcp_tools(build_mcp_client())


def init_agent_metrics() -> None:
    """Export the agent's labelled counters as zeros before anything happens.

    A labelled counter has no time series until its first inc(), and Prometheus
    cannot see an increase in a series that starts at 1. Without the zeros the
    first error or tool call after every restart would be missing in Grafana.
    """
    for error_type in get_args(AgentErrorType):
        AgentMetrics.ERRORS.labels(error_type=error_type)
    for tool in (*(tool.name for tool in AGENT_TOOLS), UNKNOWN_TOOL):
        AgentMetrics.TOOL_CALLS.labels(tool=tool)
