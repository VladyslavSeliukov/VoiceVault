import asyncio
import subprocess
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage

from core.config import settings
from modules.agent import runtime
from modules.agent.runtime import (
    AGENT_TOOLS,
    CheckpointPool,
    create_checkpointer,
    open_checkpoint_pool,
)
from modules.agent.tasks import agent_ask_task
from modules.ai.agent.graph import build_agent_graph
from tests.unit.test_agent_graph import ScriptedChatModel

THREAD_USER_ID = 4242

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


@pytest_asyncio.fixture
async def empty_database(
    pool: CheckpointPool, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[None, None]:
    """Point the settings at a new database, as on a fresh installation.

    Yields:
        Nothing; pools opened during the test connect to the new database.
    """
    async with pool.connection() as conn:
        await conn.execute("CREATE DATABASE fresh_install")
    with monkeypatch.context() as patch:
        patch.setattr(settings, "POSTGRES_DB", "fresh_install")
        yield
    async with pool.connection() as conn:
        await conn.execute("DROP DATABASE fresh_install WITH (FORCE)")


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


@pytest.mark.usefixtures("empty_database")
async def test_two_processes_can_set_up_an_empty_database_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies the worker and the API can start together on a fresh installation.

    Each pool has one connection, so the setup must not need a second one.
    """
    monkeypatch.setattr(settings, "AGENT_CHECKPOINT_POOL_MAX_SIZE", 1)
    pools = [await open_checkpoint_pool() for _ in range(2)]

    try:
        async with asyncio.timeout(10):
            await asyncio.gather(*(create_checkpointer(pool) for pool in pools))
    finally:
        for pool in pools:
            await pool.close()


async def test_setup_releases_the_lock(pool: CheckpointPool) -> None:
    """Verifies the next process does not wait for one that has finished."""
    await create_checkpointer(pool)

    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT count(*) AS held FROM pg_locks WHERE locktype = 'advisory'"
        )
        row = await cursor.fetchone()

    assert row == {"held": 0}


async def test_setup_gives_up_on_a_lock_that_is_never_released(
    pool: CheckpointPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies a stuck process makes the start fail instead of hanging silently."""
    monkeypatch.setattr(runtime, "CHECKPOINT_SETUP_WAIT_SECONDS", 0.5)

    async with pool.connection() as other_process:
        await other_process.execute(
            "SELECT pg_advisory_lock(%s)", (runtime.CHECKPOINT_SETUP_LOCK_ID,)
        )
        with pytest.raises(TimeoutError):
            await create_checkpointer(pool)
        await other_process.execute("SELECT pg_advisory_unlock_all()")


async def test_alembic_autogenerate_ignores_checkpointer_tables(
    pool: CheckpointPool,
) -> None:
    """Verifies autogenerate would not emit drop_table for checkpointer tables."""
    await create_checkpointer(pool)

    result = subprocess.run(
        ["alembic", "check"], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr


async def test_second_question_sees_first_after_worker_restart(mocker: Any) -> None:
    """Verifies the conversation survives a new pool, saver and graph.

    Each question runs on its own pool and graph, as two worker processes
    would, so the history can only come from Postgres.
    """
    mocker.patch("modules.agent.tasks.publish_ui_event", new_callable=AsyncMock)
    first = ScriptedChatModel(replies=[AIMessage("You planned a hike.")])
    second = ScriptedChatModel(replies=[AIMessage("On Saturday.")])

    for model, question, status_id in [
        (first, "What did I plan?", 1),
        (second, "When?", 2),
    ]:
        pool = await open_checkpoint_pool()
        graph = build_agent_graph(model, AGENT_TOOLS, await create_checkpointer(pool))
        await agent_ask_task(
            THREAD_USER_ID, f"{THREAD_USER_ID}:0", question, status_id, graph=graph
        )
        await pool.close()

    assert [m.content for m in second.seen[0][1:]] == [
        "What did I plan?",
        "You planned a hike.",
        "When?",
    ]
