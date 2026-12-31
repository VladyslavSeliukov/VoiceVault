from datetime import date
from typing import Any

import pytest
from aiogram.types import Message

from core.exceptions import DatabaseError
from modules.stats.schemas import (
    MonthLength,
    NoteStats,
    Streak,
    TagCount,
    WeekCount,
)
from modules.telegram.handlers.stats import handle_stats_command
from modules.telegram.templates import UI

pytestmark = pytest.mark.asyncio

EMPTY = NoteStats(
    total=0,
    not_indexed=0,
    weeks=[WeekCount(start=date(2026, 3, 2), notes=0)],
    tags=[],
    months=[],
    streak=None,
)


async def _reply(mocker: Any, result: NoteStats | Exception) -> str:
    """Return what the bot answers to /stats.

    Args:
        mocker: The pytest-mock fixture.
        result: What collecting the statistics returns or raises.
    """
    mocker.patch("modules.telegram.handlers.stats.collect_stats", side_effect=[result])
    message: Any = mocker.AsyncMock(spec=Message)
    message.answer = mocker.AsyncMock()

    await handle_stats_command(message, mocker.AsyncMock())

    message.answer.assert_awaited_once()
    return str(message.answer.await_args.args[0])


async def test_message_shows_all_statistics(mocker: Any) -> None:
    """Verifies the whole text, as the user reads it."""
    stats = NoteStats(
        total=5,
        not_indexed=1,
        weeks=[
            WeekCount(start=date(2026, 3, 2), notes=3),
            WeekCount(start=date(2026, 3, 9), notes=0),
        ],
        tags=[TagCount(tag="r&d <new>", notes=2), TagCount(tag="car", notes=1)],
        months=[MonthLength(start=date(2026, 3, 1), words=64)],
        streak=Streak(days=3, start=date(2026, 3, 2), end=date(2026, 3, 4)),
    )

    assert await _reply(mocker, stats) == (
        "📊 <b>Notes:</b> 5\n"
        "🔍 <b>Not in the search yet:</b> 1\n"
        "🔥 <b>Longest streak, days:</b> 3 (02 Mar 2026 - 04 Mar 2026)\n"
        "\n"
        "📅 <b>Notes per week</b>\n"
        "<pre>02 Mar 3 ███\n"
        "09 Mar 0</pre>\n"
        "\n"
        "🏷 <b>Top tags</b>\n"
        "r&amp;d &lt;new&gt; (2), car (1)\n"
        "\n"
        "📝 <b>Average length, words</b>\n"
        "<pre>Mar 2026 64</pre>"
    )


async def test_parts_without_data_are_left_out(mocker: Any) -> None:
    """Verifies there are no empty headings when notes have no tags or dates."""
    text = await _reply(mocker, EMPTY.model_copy(update={"total": 2}))

    assert text == (
        "📊 <b>Notes:</b> 2\n\n📅 <b>Notes per week</b>\n<pre>02 Mar 0</pre>"
    )


async def test_bars_of_a_busy_week_fit_a_phone(mocker: Any) -> None:
    """Verifies long bars are scaled and one note is still visible next to them."""
    weeks = [
        WeekCount(start=date(2026, 3, 2), notes=120),
        WeekCount(start=date(2026, 3, 9), notes=1),
    ]

    text = await _reply(mocker, EMPTY.model_copy(update={"total": 9, "weeks": weeks}))

    assert f"02 Mar 120 {'█' * 12}\n09 Mar   1 █<" in text


async def test_empty_vault_gets_a_hint(mocker: Any) -> None:
    """Verifies a new user is told what to do."""
    assert await _reply(mocker, EMPTY) == UI.STATS_EMPTY


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (DatabaseError("Postgres is down"), UI.ERROR_INTERNAL),
        (RuntimeError("bug"), UI.ERROR_CRITICAL),
    ],
)
async def test_failure_is_reported(
    mocker: Any, error: Exception, expected: str
) -> None:
    """Verifies the user gets an answer when the statistics cannot be collected."""
    assert await _reply(mocker, error) == expected
