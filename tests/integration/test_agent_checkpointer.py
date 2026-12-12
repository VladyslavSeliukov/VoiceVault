import subprocess
from collections.abc import AsyncGenerator

import pytest_asyncio

from modules.agent.runtime import (
    CheckpointPool,
    create_checkpointer,
    open_checkpoint_pool,
)

CHECKPOINTER_TABLES = {
    "checkpoint_blobs",
    "checkpoint_migrations",
    "checkpoint_writes",
    "checkpoints",
}


@pytest_asyncio.fixture
async def pool() -> AsyncGenerator[CheckpointPool, None]:
    """Open a checkpoint pool against the test Postgres and close it after.

    Yields:
        An open pool.
    """
    pool = await open_checkpoint_pool()
    yield pool
    await pool.close()


async def test_setup_creates_checkpointer_tables(pool: CheckpointPool) -> None:
    """Verifies setup() creates the four tables the checkpointer writes to."""
    await create_checkpointer(pool)

    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT tablename FROM pg_tables WHERE tablename LIKE 'checkpoint%'"
        )
        tables = {row["tablename"] for row in await cursor.fetchall()}

    assert tables == CHECKPOINTER_TABLES


async def test_setup_can_run_on_every_worker_start(pool: CheckpointPool) -> None:
    """Verifies a restart does not fail on tables that already exist."""
    await create_checkpointer(pool)
    await create_checkpointer(pool)


async def test_alembic_autogenerate_ignores_checkpointer_tables(
    pool: CheckpointPool,
) -> None:
    """Verifies autogenerate would not emit drop_table for checkpointer tables."""
    await create_checkpointer(pool)

    result = subprocess.run(
        ["alembic", "check"], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
