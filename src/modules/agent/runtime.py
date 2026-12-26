import asyncio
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
from modules.ai.agent.graph import UNKNOWN_TOOL, AgentGraph, build_agent_graph
from modules.ai.providers import get_chat_model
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

# The number means nothing: it only has to be the same in every process.
CHECKPOINT_SETUP_LOCK_ID = 7_202_612
CHECKPOINT_SETUP_POLL_SECONDS = 0.2
CHECKPOINT_SETUP_WAIT_SECONDS = 60


async def open_checkpoint_pool() -> CheckpointPool:
    """Open the connection pool the agent checkpointer writes through.

    Waits for the first connection, so a wrong DSN or a stopped database fails
    the process at startup instead of at the first question. A few connections
    serve many concurrent questions, since a question holds one only while a
    checkpoint is read or written.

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


async def _wait_for_setup_lock(conn: AsyncConnection[DictRow]) -> None:
    """Take the lock that lets one process at a time change the tables.

    The lock is asked for again and again instead of waiting for it inside
    Postgres. setup() runs CREATE INDEX CONCURRENTLY, which waits for every
    running statement to end, and a waiting pg_advisory_lock() is one of them:
    the two processes would block each other, and Postgres would end one of them
    with a deadlock error. If another process keeps the lock for too long, the
    start fails with TimeoutError.

    Args:
        conn: The connection that will hold the lock.
    """
    async with asyncio.timeout(CHECKPOINT_SETUP_WAIT_SECONDS):
        while True:
            cursor = await conn.execute(
                "SELECT pg_try_advisory_lock(%s) AS taken", (CHECKPOINT_SETUP_LOCK_ID,)
            )
            row = await cursor.fetchone()
            if row and row["taken"]:
                return
            await asyncio.sleep(CHECKPOINT_SETUP_POLL_SECONDS)


async def create_checkpointer(pool: CheckpointPool) -> AsyncPostgresSaver:
    """Create the Postgres checkpointer and bring its tables up to date.

    setup() creates the tables on the first run and applies only missing
    migrations afterwards, so calling it on every start is safe. Two processes
    that run it at once on an empty database are not: one of them fails on a
    table the other has just created. The lock makes the second one wait.

    setup() runs on the connection that holds the lock, so a pool with a single
    connection is enough.

    Args:
        pool: Open pool from open_checkpoint_pool.

    Returns:
        A checkpointer ready to be passed to the agent graph.
    """
    async with pool.connection() as conn:
        await _wait_for_setup_lock(conn)
        try:
            await AsyncPostgresSaver(conn).setup()
        finally:
            await conn.execute(
                "SELECT pg_advisory_unlock(%s)", (CHECKPOINT_SETUP_LOCK_ID,)
            )
    return AsyncPostgresSaver(pool)


async def load_agent_tools() -> list[BaseTool]:
    """Get the agent's tools from the place the settings name.

    Called once at startup. If the MCP server does not answer, the error stops
    the start: falling back to the local tools would hide that the server is
    down. Taskiq or Docker starts the process again until the server is up.

    Returns:
        The tools to build the agent graph with.
    """
    if settings.AGENT_TOOLS_SOURCE == "local":
        return AGENT_TOOLS
    logger.info(f"[agent] Loading tools from {settings.MCP_SERVER_URL}")
    return await load_mcp_tools(build_mcp_client())


async def create_agent_graph(pool: CheckpointPool) -> AgentGraph:
    """Build the agent every process of the application runs.

    The worker and the HTTP API both call this at startup, so a question gets
    the same model, tools and memory wherever it was asked.

    Args:
        pool: Open pool from open_checkpoint_pool. The caller closes it.

    Returns:
        The compiled graph, which saves every dialog to Postgres.
    """
    return build_agent_graph(
        get_chat_model("agent"),
        await load_agent_tools(),
        await create_checkpointer(pool),
    )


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
