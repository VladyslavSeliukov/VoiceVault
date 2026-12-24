import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from core.config import settings
from core.db import AsyncSessionLocal
from core.exceptions import DatabaseError, VectorStorageError
from models.note_index import NoteIndex
from modules.vector.cron import sync_vault_to_qdrant_task
from modules.vector.qdrant import qdrant_client
from modules.vector.schemas import NoteVector

pytestmark = pytest.mark.asyncio

# Good files on both sides of the broken ones: a failure must not stop the rest.
MIXED_FILES = {
    "good_first.md": "good",
    "err_os.md": "unreadable",
    "err_domain.md": "domain error",
    "err_unexpected.md": "unexpected error",
    "empty.md": "   ",
    "good_last.md": "good",
}


def _read_or_fail(path: Path, encoding: str) -> str:
    """Return the text of a mixed file, or fail like an unreadable one.

    Raises:
        OSError: For the file that stands for an unreadable one.
    """
    if path.name == "err_os.md":
        raise OSError("Permission denied")
    return MIXED_FILES[path.name]


async def _embed_or_fail(content: str) -> list[float]:
    """Return a vector, or fail if the text asks for an error.

    Raises:
        VectorStorageError: For the text 'domain error'.
        Exception: For the text 'unexpected error'.
    """
    if content == "domain error":
        raise VectorStorageError("Domain Error")
    if content == "unexpected error":
        raise Exception("Unknown Error")
    return [0.1] * settings.QDRANT_VECTOR_SIZE


class TestVaultSynchronization:
    """Tests for the scheduled Obsidian vault synchronization task."""

    async def test_successful_vault_synchronization(
        self, isolate_filesystem: Any, mocker: Any
    ) -> None:
        """Verifies new files are indexed and unmodified files are skipped."""
        processed_dir: Path = Path(settings.OBSIDIAN_DIR) / "Processed"
        processed_dir.mkdir(parents=True, exist_ok=True)

        test_file: Path = processed_dir / "new_note.md"
        test_file.write_text("Hello vector")

        mock_embed: Any = mocker.patch(
            "modules.vector.sync.generate_embedding", return_value=[0.1]
        )
        mocker.patch("modules.vector.sync.upsert_note_vector")

        await sync_vault_to_qdrant_task()
        mock_embed.assert_called_once()

        async with AsyncSessionLocal() as session:
            result: Any = await session.execute(
                select(NoteIndex).where(NoteIndex.filepath == "new_note.md")
            )
            assert result.scalar_one_or_none() is not None

        mock_embed.reset_mock()
        await sync_vault_to_qdrant_task()
        mock_embed.assert_not_called()

    async def test_sync_passes_frontmatter_metadata_to_qdrant(
        self, isolate_filesystem: Any, mocker: Any
    ) -> None:
        """Verify tags, created date and type from frontmatter reach the payload."""
        processed_dir: Path = Path(settings.OBSIDIAN_DIR) / "Processed"
        processed_dir.mkdir(parents=True, exist_ok=True)
        (processed_dir / "gym.md").write_text(
            "---\ntype: Analysed\ncreated: 2026-11-12T18:30:00+00:00\n"
            "tags:\n  - health\n---\n\n## Summary\nGym day."
        )
        mocker.patch("modules.vector.sync.generate_embedding", return_value=[0.1])
        mock_upsert: Any = mocker.patch("modules.vector.sync.upsert_note_vector")

        await sync_vault_to_qdrant_task()

        mock_upsert.assert_called_once_with(
            settings.QDRANT_COLLECTION_NAME,
            NoteVector(
                filepath="gym.md",
                vector=[0.1],
                tags=["health"],
                created_at=datetime(2026, 11, 12, 18, 30, tzinfo=UTC),
                note_type="Analysed",
                snippet="Gym day.",
            ),
        )

    async def test_sync_falls_back_to_mtime_without_created(
        self, isolate_filesystem: Any, mocker: Any
    ) -> None:
        """Verify notes without a 'created' field use the file mtime instead."""
        processed_dir: Path = Path(settings.OBSIDIAN_DIR) / "Processed"
        processed_dir.mkdir(parents=True, exist_ok=True)
        note: Path = processed_dir / "old.md"
        note.write_text("---\ntype: Analysed\n---\n\nLegacy note.")
        mtime = datetime.fromtimestamp(note.stat().st_mtime, tz=UTC)
        mocker.patch("modules.vector.sync.generate_embedding", return_value=[0.1])
        mock_upsert: Any = mocker.patch("modules.vector.sync.upsert_note_vector")

        await sync_vault_to_qdrant_task()

        _, note_vector = mock_upsert.call_args.args
        assert note_vector.created_at == mtime
        assert note_vector.tags == []

    async def test_synchronization_bypasses_individual_file_errors(
        self, isolate_filesystem: Any, mocker: Any
    ) -> None:
        """Verifies broken and empty files are skipped and only the rest is indexed.

        Skipped files must not be marked as indexed, or they would never be
        retried.
        """
        processed_dir: Path = Path(settings.OBSIDIAN_DIR) / "Processed"
        processed_dir.mkdir(parents=True, exist_ok=True)
        files = [processed_dir / name for name in MIXED_FILES]
        for file in files:
            file.write_text(MIXED_FILES[file.name])
        mocker.patch("modules.vector.sync.Path.rglob", return_value=files)
        mocker.patch("modules.vector.sync.Path.read_text", new=_read_or_fail)
        mocker.patch("modules.vector.sync.generate_embedding", new=_embed_or_fail)

        await sync_vault_to_qdrant_task()

        good = {"good_first.md", "good_last.md"}
        async with AsyncSessionLocal() as session:
            # Other tests leave their own rows in this table.
            stmt = select(NoteIndex.filepath).where(NoteIndex.filepath.in_(MIXED_FILES))
            marked = (await session.scalars(stmt)).all()
        points, _ = await qdrant_client.scroll(settings.QDRANT_COLLECTION_NAME)
        assert set(marked) == good
        assert {point.payload["filepath"] for point in points if point.payload} == good


class TestReindexMigration:
    """Tests for the migration that makes the next sync index every note again."""

    async def test_upgrade_clears_the_sync_state(self) -> None:
        """Verifies an already indexed note is indexed again after the upgrade."""
        subprocess.run(
            ["alembic", "downgrade", "b3402a590bc5"], check=True, capture_output=True
        )
        async with AsyncSessionLocal() as session:
            session.add(
                NoteIndex(filepath="indexed.md", last_modified=datetime.now(UTC))
            )
            await session.commit()

        subprocess.run(["alembic", "upgrade", "head"], check=True, capture_output=True)

        async with AsyncSessionLocal() as session:
            records = (await session.execute(select(NoteIndex))).scalars().all()
        assert records == []


class TestGlobalSynchronizationErrors:
    """Tests for fatal errors that halt the entire synchronization process."""

    async def test_synchronization_database_transaction_error(
        self, mocker: Any
    ) -> None:
        """Verifies DatabaseError is raised upon global session commit failure."""
        mocker.patch("modules.vector.sync.init_qdrant")

        mock_sessionmaker: Any = mocker.patch("modules.vector.sync.AsyncSessionLocal")

        mock_session_ctx: Any = mocker.AsyncMock()
        mock_sessionmaker.return_value = mock_session_ctx

        mock_session: Any = mocker.AsyncMock()
        mock_session_ctx.__aenter__.return_value = mock_session

        mock_session.commit.side_effect = SQLAlchemyError("DB Died")

        with pytest.raises(DatabaseError):
            await sync_vault_to_qdrant_task()

    async def test_synchronization_vector_storage_init_error(self, mocker: Any) -> None:
        """Verifies VectorStorageError is raised when Qdrant initialization fails."""
        mocker.patch(
            "modules.vector.sync.init_qdrant",
            side_effect=VectorStorageError("Init failed"),
        )
        with pytest.raises(VectorStorageError):
            await sync_vault_to_qdrant_task()

    async def test_synchronization_fatal_unexpected_error(self, mocker: Any) -> None:
        """Verifies unhandled generic exceptions are correctly propagated."""
        mocker.patch(
            "modules.vector.sync.init_qdrant", side_effect=Exception("Meteor strike")
        )
        with pytest.raises(Exception, match="Meteor strike"):
            await sync_vault_to_qdrant_task()
