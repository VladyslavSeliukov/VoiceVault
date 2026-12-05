from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from core.exceptions import VaultIOError
from modules.ai.tools import core
from modules.obsidian.frontmatter import parse_note
from modules.tags.service import add_tag

pytestmark = pytest.mark.asyncio

SOURCE = "2026-12-05_1432_a8f3.md"


def _processed_files() -> list[Path]:
    """Return the notes currently in the vault's 'Processed' folder."""
    return sorted((Path(settings.OBSIDIAN_DIR) / "Processed").glob("*.md"))


async def _create(session: AsyncSession, **overrides: Any) -> Any:
    """Call create_note with defaults for every argument.

    Args:
        session: Database session holding the tag taxonomy.
        **overrides: Arguments that differ from the defaults.

    Returns:
        Whatever create_note returned.
    """
    kwargs: dict[str, Any] = {
        "title": "Gym plan",
        "summary": "Go three times a week.",
        "tags": ["health"],
        "action_points": [],
        "thread_id": "tg-42",
        "source": SOURCE,
    }
    kwargs.update(overrides)
    return await core.create_note(session, **kwargs)


class TestCreateNoteIdempotency:
    """create_note against real Redis locks and a real vault folder."""

    async def test_repeated_call_does_not_create_second_file(
        self, db_transaction: AsyncSession
    ) -> None:
        """Verifies a retry with different wording still saves only one note."""
        first = await _create(db_transaction)
        second = await _create(db_transaction, title="Gym schedule", summary="3x")

        assert first is not None
        assert second is None
        assert [path.name for path in _processed_files()] == [first.filename]

    async def test_other_voice_message_gets_its_own_note(
        self, db_transaction: AsyncSession
    ) -> None:
        """Verifies the lock is per voice message, not per conversation."""
        await _create(db_transaction)
        other = await _create(db_transaction, source="2026-12-05_1500_b7c1.md")

        assert other is not None
        assert len(_processed_files()) == 2

    async def test_failed_save_releases_lock_for_retry(
        self, db_transaction: AsyncSession, mocker: Any
    ) -> None:
        """Verifies a failed write does not block the retry as a duplicate."""
        mocker.patch(
            "modules.ai.tools.core.save_processed_note",
            new_callable=AsyncMock,
            side_effect=VaultIOError("disk full"),
        )
        with pytest.raises(VaultIOError):
            await _create(db_transaction)

        mocker.stopall()
        retry = await _create(db_transaction)

        assert retry is not None
        assert len(_processed_files()) == 1


class TestCreateNoteContent:
    """What create_note writes into the note file."""

    async def test_note_keeps_only_known_tags_and_links_source(
        self, db_transaction: AsyncSession
    ) -> None:
        """Verifies tag filtering and the source link in the frontmatter."""
        await add_tag(db_transaction, "health")
        await add_tag(db_transaction, "work")

        created = await _create(db_transaction, tags=["Health", "wrk", "health"])

        assert created.dropped_tags == ["wrk"]
        text = (_processed_files()[0]).read_text(encoding="utf-8")
        meta = parse_note(text).meta
        assert meta.tags == ["health"]
        assert meta.source == f"[[{SOURCE}]]"
