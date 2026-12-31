import logging
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from core.exceptions import DatabaseError
from models.note_index import NoteIndex
from modules.stats.schemas import MonthLength, TagCount
from modules.stats.service import collect_stats

pytestmark = pytest.mark.asyncio


def _write_note(name: str, content: str | bytes) -> None:
    """Put a file into the 'Processed' folder of the test vault."""
    path = Path(settings.OBSIDIAN_DIR) / "Processed" / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())


async def test_files_and_database_are_joined(
    db_transaction: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies the whole way from the vault and Postgres to the numbers.

    The old note has no date of its own, so its month comes from the database, and
    the time zone moves it from January into February.
    """
    monkeypatch.setattr(settings, "TIMEZONE", ZoneInfo("Europe/Warsaw"))
    _write_note("folder/old.md", "---\ntags:\n  - work\n---\n\n- [ ] Don't pay $4,200")
    _write_note("new.md", "---\ncreated: 2026-07-01T10:00:00+00:00\n---\n\none")
    modified = datetime(2026, 1, 31, 23, 30, tzinfo=UTC)
    db_transaction.add_all([
        NoteIndex(filepath="folder/old.md", last_modified=modified),
        NoteIndex(filepath="deleted.md", last_modified=modified),
    ])
    await db_transaction.flush()

    stats = await collect_stats(db_transaction)

    assert (stats.total, stats.not_indexed) == (2, 1)
    assert stats.tags == [TagCount(tag="work", notes=1)]
    assert stats.months == [
        MonthLength(start=datetime(2026, 2, 1).date(), words=3),
        MonthLength(start=datetime(2026, 7, 1).date(), words=1),
    ]


async def test_current_week_is_counted(db_transaction: AsyncSession) -> None:
    """Verifies the weeks end today and not with the last note."""
    now = datetime.now(UTC).isoformat()
    _write_note("today.md", f"---\ncreated: {now}\n---\n\nText")

    stats = await collect_stats(db_transaction)

    assert stats.weeks[-1].notes == 1


async def test_unreadable_and_empty_files_are_skipped(
    db_transaction: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    """Verifies one broken file is named in the log and the rest is counted."""
    _write_note("good.md", "Text")
    _write_note("empty.md", "\n")
    _write_note("broken.md", b"\xff\xfe\x00")

    with caplog.at_level(logging.ERROR):
        stats = await collect_stats(db_transaction)

    assert stats.total == 1
    assert "broken.md" in caplog.text


async def test_vault_without_notes(db_transaction: AsyncSession) -> None:
    """Verifies an empty vault and an empty table are not an error."""
    stats = await collect_stats(db_transaction)

    assert (stats.total, stats.streak) == (0, None)


async def test_database_failure_is_a_domain_error(db_transaction: AsyncSession) -> None:
    """Verifies the error pandas wraps around the one of SQLAlchemy is caught."""
    await db_transaction.execute(text("ALTER TABLE notes_index RENAME TO gone"))

    with pytest.raises(DatabaseError):
        await collect_stats(db_transaction)
