from pathlib import Path

from modules.obsidian.frontmatter import parse_note

VAULT = Path(__file__).parents[2] / "eval" / "vault"
PAIRS = 50


def test_every_processed_note_links_to_its_own_raw_transcript() -> None:
    """Verifies the vault holds 50 complete pairs the indexer can read."""
    raw_files = {path.name for path in (VAULT / "RAW").glob("*.md")}
    linked = set()

    for path in (VAULT / "Processed").glob("*.md"):
        meta = parse_note(path.read_text(encoding="utf-8")).meta
        assert meta.type == "Analysed", path.name
        assert meta.created is not None, path.name
        assert meta.source is not None, path.name
        linked.add(meta.source.removeprefix("[[").removesuffix("]]"))

    assert len(raw_files) == PAIRS
    assert linked == raw_files
