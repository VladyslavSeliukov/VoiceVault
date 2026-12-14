import os
import subprocess
import sys
from typing import Any

import pytest

from core.config import settings
from modules.agent.runtime import open_checkpoint_pool


def _run_with_env(code: str, **env: str) -> str:
    """Run Python code in a fresh process with extra environment variables.

    Module-level objects like the engine or a task schedule read settings once
    at import, so only a new process shows what a changed .env would do.

    Args:
        code: Python source to run; it prints the value under test.
        **env: Variables to set on top of the current environment.

    Returns:
        What the code printed, without the trailing newline.
    """
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": "src", **env},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_engine_pool_is_sized_from_settings() -> None:
    """Verifies the SQLAlchemy pool follows DB_POOL_* from the environment.

    QueuePool has no public getter for max_overflow, hence _max_overflow.
    """
    printed = _run_with_env(
        "from core.db import engine; p = engine.pool; "
        "print(p.size(), p._max_overflow, p.timeout())",
        DB_POOL_SIZE="3",
        DB_POOL_MAX_OVERFLOW="4",
        DB_POOL_TIMEOUT_SECONDS="5.5",
    )

    assert printed == "3 4 5.5"


def test_vault_sync_runs_on_schedule_from_settings() -> None:
    """Verifies the vault sync task is scheduled with VECTOR_SYNC_CRON."""
    printed = _run_with_env(
        "from modules.vector.cron import sync_vault_to_qdrant_task as t; "
        "print(t.labels['schedule'][0]['cron'])",
        VECTOR_SYNC_CRON="*/15 * * * *",
    )

    assert printed == "*/15 * * * *"


async def test_checkpoint_pool_is_sized_from_settings(
    mocker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies the checkpointer pool takes its sizes from settings."""
    monkeypatch.setattr(settings, "AGENT_CHECKPOINT_POOL_MIN_SIZE", 2)
    monkeypatch.setattr(settings, "AGENT_CHECKPOINT_POOL_MAX_SIZE", 7)
    pool_class = mocker.patch("modules.agent.runtime.CheckpointPool")
    pool_class.return_value.open = mocker.AsyncMock()

    await open_checkpoint_pool()

    kwargs = pool_class.call_args.kwargs
    assert (kwargs["min_size"], kwargs["max_size"]) == (2, 7)
