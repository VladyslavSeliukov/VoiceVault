from pathlib import Path

import pytest

from core.config import settings
from core.exceptions import VaultIOError
from modules.ai.llm.schemas import NoteAnalysis
from modules.obsidian.service import save_processed_note, save_raw_transcript


async def test_processed_note_creates_missing_directory() -> None:
    vault = Path(settings.OBSIDIAN_DIR)
    assert not (vault / "Processed").exists()
    analysis = NoteAnalysis(title="First note", summary="A new vault", tags=["test"])

    filename = await save_processed_note(analysis, "raw.md")

    content = (vault / "Processed" / filename).read_text(encoding="utf-8")
    assert "A new vault" in content
    assert "source: '[[raw.md]]'" in content


async def test_raw_transcript_creates_missing_directory() -> None:
    vault = Path(settings.OBSIDIAN_DIR)
    assert not (vault / "RAW").exists()
    filename = await save_raw_transcript("First transcript", "test-file")
    assert (vault / "RAW" / filename).read_text(encoding="utf-8") == "First transcript"


async def test_processed_directory_creation_failure_is_wrapped() -> None:
    (Path(settings.OBSIDIAN_DIR) / "Processed").write_text("not a directory")
    analysis = NoteAnalysis(title="First note", summary="A new vault")
    with pytest.raises(VaultIOError, match="Failed to save processed note"):
        await save_processed_note(analysis, "raw.md")
