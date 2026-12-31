import html
import math
from datetime import date

from aiogram import Router
from aiogram.filters import Command
from aiogram.types import Message
from sqlalchemy.ext.asyncio import AsyncSession

from core.exceptions import VoiceVaultError
from core.logger import logger
from modules.stats.schemas import NoteStats, WeekCount
from modules.stats.service import collect_stats
from modules.telegram.templates import UI

router = Router()

# Longest bar that still fits next to its number on a phone.
_MAX_BAR = 12


def _format_day(day: date) -> str:
    """Return a date the way the message shows it, e.g. '02 Mar 2026'."""
    return day.strftime("%d %b %Y")


def _render_weeks(weeks: list[WeekCount]) -> str:
    """Draw one line with a bar for every week.

    Args:
        weeks: The weeks in the order to show them.

    Returns:
        Lines such as '02 Mar 3 ███'. A square is one note, or more if the bar of
        the busiest week would be too long otherwise.
    """
    busiest = max(week.notes for week in weeks)
    notes_per_square = max(1.0, busiest / _MAX_BAR)
    digits = len(str(busiest))
    lines = []
    for week in weeks:
        bar = "█" * math.ceil(week.notes / notes_per_square)
        lines.append(f"{week.start:%d %b} {week.notes:>{digits}} {bar}".rstrip())
    return "\n".join(lines)


def _render_stats(stats: NoteStats) -> str:
    """Turn the statistics into one Telegram message.

    Args:
        stats: Statistics of a vault with at least one note.

    Returns:
        HTML text; parts without data are left out.
    """
    summary = [UI.STATS_TOTAL.format(total=stats.total)]
    if stats.not_indexed:
        summary.append(UI.STATS_NOT_INDEXED.format(count=stats.not_indexed))
    if stats.streak:
        summary.append(
            UI.STATS_STREAK.format(
                days=stats.streak.days,
                start=_format_day(stats.streak.start),
                end=_format_day(stats.streak.end),
            )
        )

    parts = [
        "\n".join(summary),
        UI.STATS_WEEKS.format(weeks=_render_weeks(stats.weeks)),
    ]
    if stats.tags:
        tags = ", ".join(f"{html.escape(tag.tag)} ({tag.notes})" for tag in stats.tags)
        parts.append(UI.STATS_TAGS.format(tags=tags))
    if stats.months:
        months = "\n".join(f"{m.start:%b %Y} {m.words}" for m in stats.months)
        parts.append(UI.STATS_MONTHS.format(months=months))
    return "\n\n".join(parts)


@router.message(Command("stats"))
async def handle_stats_command(message: Message, session: AsyncSession) -> None:
    """Answer the /stats command with the statistics of the user's notes.

    Args:
        message: The incoming /stats message.
        session: Database session from the middleware.
    """
    try:
        stats = await collect_stats(session)
        text = _render_stats(stats) if stats.total else UI.STATS_EMPTY
    except VoiceVaultError:
        logger.exception("[stats] Domain error collecting the statistics")
        text = UI.ERROR_INTERNAL
    except Exception:
        logger.exception("[stats] Unexpected error collecting the statistics")
        text = UI.ERROR_CRITICAL
    await message.answer(text)
