from typing import Any

from langchain_core.tools import BaseTool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from core.config import settings
from modules.ai.tools.langchain import get_note_tool, list_tags_tool, search_notes_tool

CheckpointPool = AsyncConnectionPool[AsyncConnection[DictRow]]

# create_note is left out: it needs the voice message's 'source' in the config.
AGENT_TOOLS: list[BaseTool] = [search_notes_tool, get_note_tool, list_tags_tool]

# The worker runs many tasks concurrently, but each one holds a connection only
# while a checkpoint is written, so a few connections serve them all.
POOL_MIN_SIZE = 1
POOL_MAX_SIZE = 10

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
    the worker at startup instead of at the first question.

    Returns:
        An open pool of dict-row connections.
    """
    pool = CheckpointPool(
        settings.POSTGRES_DSN,
        connection_class=AsyncConnection[DictRow],
        kwargs=CONNECTION_KWARGS,
        min_size=POOL_MIN_SIZE,
        max_size=POOL_MAX_SIZE,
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
