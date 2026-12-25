from pathlib import Path

import pytest

from eval.harness import index


def test_changed_note_changes_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies an edited note is noticed."""
    monkeypatch.setattr(index, "NOTES", tmp_path)
    (tmp_path / "a.md").write_text("$4,200")
    before = index.index_fingerprint()
    (tmp_path / "a.md").write_text("$4,300")

    assert index.index_fingerprint() != before
