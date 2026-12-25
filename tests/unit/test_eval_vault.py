from eval.harness.environment import NOTES_COUNT, VAULT
from modules.obsidian.frontmatter import parse_note
from tests.helpers import raw_filename


def test_every_processed_note_links_to_its_own_raw_transcript() -> None:
    """Verifies the vault holds complete pairs the indexer can read."""
    raw_files = {path.name for path in (VAULT / "RAW").glob("*.md")}
    linked = set()

    for path in (VAULT / "Processed").glob("*.md"):
        meta = parse_note(path.read_text(encoding="utf-8")).meta
        assert meta.type == "Analysed", path.name
        assert meta.created is not None, path.name
        linked.add(raw_filename(meta))

    assert len(raw_files) == NOTES_COUNT
    assert linked == raw_files
