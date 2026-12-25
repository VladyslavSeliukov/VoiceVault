from datetime import UTC, datetime

import pytest

from modules.obsidian.frontmatter import make_snippet, parse_note, transcript_filename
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


def test_snippet_is_one_line_without_headings() -> None:
    """Verifies the snippet starts with the note's own words, not "Summary"."""
    body = parse_note(PROCESSED_NOTE).body + "\n## Action Points\n- [ ] Buy shoes\n"

    assert make_snippet(body, 200) == "Went to the gym. - [ ] Buy shoes"


def test_long_snippet_is_cut_at_a_word_within_the_limit() -> None:
    """Verifies the limit includes the ellipsis and no word is cut in half."""
    snippet = make_snippet("Changed the oil in May", 15)

    assert snippet == "Changed the…"
    assert len(snippet) <= 15


def test_snippet_of_a_note_without_text_is_empty() -> None:
    """Verifies a note with only headings gives nothing to show."""
    assert make_snippet("## Summary\n\n", 200) == ""


def test_snippet_keeps_lines_that_start_with_an_obsidian_tag() -> None:
    """Verifies "#tag" at the start of a line is text, not a heading."""
    assert make_snippet("# Title\n#car changed the oil", 200) == "#car changed the oil"


@pytest.mark.parametrize(
    "source",
    [
        "[[raw_voice_1.md]]",
        "[[raw_voice_1]]",
        "[[raw_voice_1.md|Transcript]]",
        "[[ raw_voice_1.md ]]",
    ],
    ids=["as_the_bot_writes", "no_extension", "label", "spaces"],
)
def test_transcript_filename_reads_every_form_of_the_link(source: str) -> None:
    """The bot writes one form, but Obsidian and the user may change it."""
    assert transcript_filename(NoteMeta(source=source)) == "raw_voice_1.md"


@pytest.mark.parametrize("source", [None, "", "raw_voice_1.md", "[[]]"])
def test_transcript_filename_without_a_link(source: str | None) -> None:
    """Without a link there is no filename, and nothing is raised."""
    assert transcript_filename(NoteMeta(source=source)) is None
