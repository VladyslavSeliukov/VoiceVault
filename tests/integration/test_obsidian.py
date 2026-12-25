from pathlib import Path
from typing import Any

import pytest

from core.config import settings
from core.exceptions import VaultIOError
from modules.ai.llm.schemas import NoteAnalysis
from modules.obsidian.frontmatter import parse_note
from modules.obsidian.service import (
    _write_obsidian_note,
    read_note_content,
    read_raw_transcript,
    save_processed_note,
    save_raw_transcript,
)

pytestmark = pytest.mark.asyncio


class TestRawTranscriptOperations:
    """Tests for saving unformatted voice transcripts to the RAW directory."""

    async def test_save_raw_transcript(self, isolate_filesystem: Any) -> None:
        """Verifies that a raw transcript is saved to the correct directory."""
        filename: str = await save_raw_transcript(
            "This is a test transcript.", "file123"
        )
        expected_path: Path = Path(settings.OBSIDIAN_DIR) / "RAW" / filename

        assert expected_path.exists()
        assert "This is a test transcript." in expected_path.read_text(encoding="utf-8")

    async def test_save_raw_transcript_os_error(
        self, isolate_filesystem: Any, mocker: Any
    ) -> None:
        """Verifies VaultIOError is raised when the OS blocks file writing."""
        mocker.patch("aiofiles.open", side_effect=OSError("No space left on device"))

        with pytest.raises(
            VaultIOError, match="Failed to write note: No space left on device"
        ):
            await save_raw_transcript("Some transcript text", "file_123")


class TestProcessedNoteOperations:
    """Tests for saving structured LLM analyses to the Processed directory."""

    async def test_save_processed_note(
        self, isolate_filesystem: Any, dummy_analysis: NoteAnalysis
    ) -> None:
        """Verify processed note is saved with correct YAML frontmatter and body."""
        filename: str = await save_processed_note(dummy_analysis, "raw_voice_123.md")
        expected_path: Path = Path(settings.OBSIDIAN_DIR) / "Processed" / filename

        assert expected_path.exists()
        content: str = expected_path.read_text(encoding="utf-8")

        assert "type: Analysed" in content
        assert "source: '[[raw_voice_123.md]]'" in content
        assert "  - pytest" in content
        assert "## Summary\nThis is a standardized summary" in content
        assert "- [ ] First test action" in content

    async def test_save_processed_note_is_readable_by_parser(
        self, isolate_filesystem: Any, dummy_analysis: NoteAnalysis
    ) -> None:
        """Verify the written frontmatter round-trips through parse_note."""
        filename: str = await save_processed_note(dummy_analysis, "raw_voice_123.md")
        content = (Path(settings.OBSIDIAN_DIR) / "Processed" / filename).read_text(
            encoding="utf-8"
        )

        meta = parse_note(content).meta

        assert meta.type == "Analysed"
        assert meta.tags == dummy_analysis.tags
        assert meta.source == "[[raw_voice_123.md]]"
        assert meta.created is not None
        assert meta.created.tzinfo is not None

    async def test_save_processed_note_name_collision(
        self, isolate_filesystem: Any, dummy_analysis: NoteAnalysis
    ) -> None:
        """Verifies automatic filename resolution when naming collisions occur."""
        first_filename: str = await save_processed_note(dummy_analysis, "raw1.md")
        assert first_filename == "Integration Test Note.md"

        second_filename: str = await save_processed_note(dummy_analysis, "raw2.md")
        assert second_filename == "Integration Test Note_1.md"

    async def test_save_processed_note_title_sanitization(
        self, isolate_filesystem: Any
    ) -> None:
        """Verify special characters in titles are sanitized for OS file safety."""
        analysis = NoteAnalysis(
            title="Idea / Project \\ Alpha", summary="Test", action_points=[], tags=[]
        )

        filename: str = await save_processed_note(analysis, "raw_123.md")
        assert filename == "Idea _ Project _ Alpha.md"

        expected_path: Path = Path(settings.OBSIDIAN_DIR) / "Processed" / filename
        assert expected_path.exists()

    async def test_save_processed_note_os_error(
        self, isolate_filesystem: Any, dummy_analysis: NoteAnalysis, mocker: Any
    ) -> None:
        """Verifies VaultIOError is raised if the filesystem denies write access."""
        mocker.patch("aiofiles.open", side_effect=OSError("Disk full"))

        with pytest.raises(VaultIOError, match="Failed to save processed note"):
            await save_processed_note(dummy_analysis, "raw.md")


class TestNoteReadingOperations:
    """Tests for reading note contents from the Obsidian vault."""

    async def test_read_note_content_valid_and_invalid(
        self, isolate_filesystem: Any, dummy_analysis: NoteAnalysis
    ) -> None:
        """Verify content retrieval succeeds and returns None for missing files."""
        filename: str = await save_processed_note(dummy_analysis, "raw1.md")

        content: str | None = await read_note_content(filename)
        assert content is not None
        assert "This is a standardized summary" in content

        missing_content: str | None = await read_note_content("does_not_exist.md")
        assert missing_content is None

    async def test_read_note_content_os_error(
        self, isolate_filesystem: Any, mocker: Any
    ) -> None:
        """Verify OS permission failures during read are caught and handled."""
        test_file: Path = Path(settings.OBSIDIAN_DIR) / "Processed" / "locked.md"
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text("Secret content")

        mocker.patch("aiofiles.open", side_effect=OSError("Permission denied"))

        result: str | None = await read_note_content("locked.md")
        assert result is None

    async def test_read_note_content_is_directory(
        self, isolate_filesystem: Any
    ) -> None:
        """Verifies directory paths bypass reading logic and safely return None."""
        dir_path: Path = Path(settings.OBSIDIAN_DIR) / "Processed" / "some_folder"
        dir_path.mkdir(parents=True)

        result: str | None = await read_note_content("some_folder")
        assert result is None

    @pytest.mark.parametrize(
        "filepath",
        [
            "../RAW/secret.md",
            "{vault}/RAW/secret.md",
            "../Processed_old/secret.md",
            "link.md",
        ],
        ids=["dotdot", "absolute", "sibling_prefix", "symlink"],
    )
    async def test_read_note_content_rejects_path_outside_processed(
        self, isolate_filesystem: Any, filepath: str
    ) -> None:
        """Verifies existing files outside 'Processed' cannot be read.

        Every target file exists, so None proves the path check rejected it
        rather than the file being missing.
        """
        vault = Path(settings.OBSIDIAN_DIR)
        secret = vault / "RAW" / "secret.md"
        secret.write_text("private", encoding="utf-8")

        sibling = vault / "Processed_old"
        sibling.mkdir()
        (sibling / "secret.md").write_text("private", encoding="utf-8")

        (vault / "Processed" / "link.md").symlink_to(secret)

        assert await read_note_content(filepath.format(vault=vault)) is None

    @pytest.mark.parametrize(
        "filepath",
        ["Gym.md", "2026/Gym.md", "2026/../Gym.md"],
        ids=["plain", "subfolder", "dotdot_inside"],
    )
    async def test_read_note_content_allows_path_inside_processed(
        self, isolate_filesystem: Any, filepath: str
    ) -> None:
        """Verifies the path check does not reject notes inside 'Processed'."""
        processed = Path(settings.OBSIDIAN_DIR) / "Processed"
        (processed / "2026").mkdir()
        (processed / "Gym.md").write_text("gym", encoding="utf-8")
        (processed / "2026" / "Gym.md").write_text("gym", encoding="utf-8")

        assert await read_note_content(filepath) == "gym"

    async def test_read_note_content_allows_vault_behind_symlink(
        self, isolate_filesystem: Path, monkeypatch: Any
    ) -> None:
        """Verifies notes are readable when OBSIDIAN_DIR itself is a symlink."""
        vault = Path(settings.OBSIDIAN_DIR)
        (vault / "Processed" / "Gym.md").write_text("gym", encoding="utf-8")

        vault_link = isolate_filesystem / "vault_link"
        vault_link.symlink_to(vault)
        monkeypatch.setattr(settings, "OBSIDIAN_DIR", str(vault_link))

        assert await read_note_content("Gym.md") == "gym"

    async def test_read_note_content_broken_encoding(
        self, isolate_filesystem: Any
    ) -> None:
        """Verifies a file that is not UTF-8 counts as unreadable."""
        path = Path(settings.OBSIDIAN_DIR) / "Processed" / "broken.md"
        path.write_bytes(b"\xff\xfe")

        assert await read_note_content("broken.md") is None


class TestRawTranscriptReading:
    """Tests for following a note's link to its raw transcript."""

    async def test_reads_what_the_bot_saved(
        self, isolate_filesystem: Any, dummy_analysis: NoteAnalysis
    ) -> None:
        """Verifies the link the bot writes leads back to the transcript."""
        raw = await save_raw_transcript("The mechanic was Ron.", "file123")
        note = await read_note_content(await save_processed_note(dummy_analysis, raw))
        assert note is not None

        assert await read_raw_transcript(note) == "The mechanic was Ron."

    @pytest.mark.parametrize(
        "note",
        [
            "Old note without frontmatter",
            "---\ntype: Analysed\n---\nNo source",
            "---\nsource: '[[gone.md]]'\n---\nThe file was deleted",
            "---\nsource: '[[blank.md]]'\n---\nThe file is empty",
        ],
        ids=["no_frontmatter", "no_source", "missing_file", "blank_file"],
    )
    async def test_no_transcript_is_not_an_error(
        self, isolate_filesystem: Any, note: str
    ) -> None:
        """Verifies the caller gets None and can go on with the note itself."""
        (Path(settings.OBSIDIAN_DIR) / "RAW" / "blank.md").write_text(" \n")

        assert await read_raw_transcript(note) is None

    @pytest.mark.parametrize(
        "target",
        ["../Processed/secret.md", "../../secret.md", "{vault}/Processed/secret.md"],
        ids=["other_folder", "outside_the_vault", "absolute"],
    )
    async def test_link_cannot_leave_the_raw_folder(
        self, isolate_filesystem: Any, target: str
    ) -> None:
        """Verifies an edited link does not put other files into the prompt.

        Every target exists, so None proves the path check rejected it.
        """
        vault = Path(settings.OBSIDIAN_DIR)
        for path in (vault / "Processed" / "secret.md", vault.parent / "secret.md"):
            path.write_text("private", encoding="utf-8")
        link = target.format(vault=vault)
        assert (vault / "RAW" / link).resolve().is_file()

        assert await read_raw_transcript(f"---\nsource: '[[{link}]]'\n---\n") is None


class TestInternalUtilities:
    """Tests for underlying file writing and YAML frontmatter generation."""

    async def test_write_obsidian_note_with_frontmatter(
        self, isolate_filesystem: Any
    ) -> None:
        """Verify internal writer structures YAML dictionaries and lists cleanly."""
        frontmatter: dict[str, Any] = {"status": "draft", "aliases": ["test", "mock"]}

        filepath: Path = await _write_obsidian_note(
            subfolder="Custom",
            filename="test_yaml.md",
            body="## Hello",
            frontmatter=frontmatter,
        )

        content: str = filepath.read_text(encoding="utf-8")

        assert "---\n" in content
        assert "status: draft\n" in content
        assert "aliases:\n  - test\n  - mock\n" in content
        assert "## Hello" in content
