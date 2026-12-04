from datetime import UTC, datetime

from modules.obsidian.frontmatter import parse_note
from modules.obsidian.schemas import NoteMeta

PROCESSED_NOTE = """---
type: Analysed
created: 2026-12-03T10:15:42+00:00
tags:
  - work
  - health
source: '[[raw_voice_1.md]]'
---

## Summary
Went to the gym.
"""


def test_parse_note_reads_all_frontmatter_fields() -> None:
    note = parse_note(PROCESSED_NOTE)

    assert note.meta.type == "Analysed"
    assert note.meta.tags == ["work", "health"]
    assert note.meta.source == "[[raw_voice_1.md]]"
    assert note.meta.created == datetime(2026, 12, 3, 10, 15, 42, tzinfo=UTC)
    assert note.body == "## Summary\nWent to the gym.\n"


def test_parse_note_without_frontmatter_returns_whole_text_as_body() -> None:
    note = parse_note("## Summary\nNo metadata here.")

    assert note.meta == NoteMeta()
    assert note.body == "## Summary\nNo metadata here."


def test_parse_note_without_closing_delimiter_returns_whole_text_as_body() -> None:
    text = "---\ntype: Analysed\nno closing delimiter"

    note = parse_note(text)

    assert note.meta == NoteMeta()
    assert note.body == text


def test_parse_note_treats_empty_values_as_defaults() -> None:
    note = parse_note("---\ntags:\n---\nbody")

    assert note.meta.tags == []
    assert note.body == "body"


def test_parse_note_old_note_without_created_has_none() -> None:
    note = parse_note("---\ntype: Analysed\n---\nbody")

    assert note.meta.created is None


def test_parse_note_unquoted_wikilink_falls_back_to_empty_meta() -> None:
    note = parse_note("---\nsource: [[raw.md]]\n---\nbody")

    assert note.meta == NoteMeta()
    assert note.body == "body"


def test_parse_note_invalid_yaml_falls_back_to_empty_meta() -> None:
    note = parse_note("---\ntags: [unclosed\n---\nbody")

    assert note.meta == NoteMeta()
    assert note.body == "body"


def test_parse_note_keeps_horizontal_rules_in_body() -> None:
    note = parse_note("---\ntype: Analysed\n---\nabove\n---\nbelow")

    assert note.body == "above\n---\nbelow"
