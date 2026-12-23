import time
from collections.abc import Generator
from unittest.mock import AsyncMock, patch

import pytest

from core.config import settings
from core.exceptions import BufferStateError, LLMProcessingError
from core.redis import redis_client
from modules.voice.cron import check_buffers


@pytest.fixture
def flush() -> Generator[AsyncMock, None, None]:
    """Record which users are flushed instead of starting the pipeline.

    Yields:
        Mock standing in for flush_pipeline.
    """
    with patch("modules.voice.cron.flush_pipeline", new_callable=AsyncMock) as mock:
        yield mock


async def _spoke(user_id: int, minutes_ago: float) -> None:
    """Store when a user sent their last voice message.

    Args:
        user_id: Telegram user ID.
        minutes_ago: How long ago it was.
    """
    last_activity = int(time.time() - minutes_ago * 60)
    await redis_client.set(f"voicevault:activity:user:{user_id}", last_activity)


async def test_flushes_only_users_who_went_silent(flush: AsyncMock) -> None:
    """Verifies a buffer is processed after the silence timeout, not before."""
    await _spoke(1, minutes_ago=settings.FLUSH_TIMEOUT_MINUTES + 1)
    await _spoke(2, minutes_ago=settings.FLUSH_TIMEOUT_MINUTES - 1)

    await check_buffers()

    flush.assert_awaited_once_with(1)


@pytest.mark.parametrize("error", [LLMProcessingError("down"), RuntimeError("bug")])
async def test_failure_of_one_user_does_not_block_others(
    flush: AsyncMock, error: Exception
) -> None:
    """Verifies every silent user is tried even if some of them fail.

    Args:
        flush: Mock standing in for flush_pipeline.
        error: What the pipeline raises.
    """
    flush.side_effect = error
    await _spoke(1, minutes_ago=settings.FLUSH_TIMEOUT_MINUTES + 1)
    await _spoke(2, minutes_ago=settings.FLUSH_TIMEOUT_MINUTES + 1)

    await check_buffers()

    assert {call.args[0] for call in flush.await_args_list} == {1, 2}


async def test_redis_failure_is_raised_as_domain_error(flush: AsyncMock) -> None:
    """Verifies a failed scan is not mistaken for "nobody to flush"."""
    with (
        patch("modules.voice.cron.redis_client.scan_iter", side_effect=OSError("down")),
        pytest.raises(BufferStateError),
    ):
        await check_buffers()

    flush.assert_not_awaited()
