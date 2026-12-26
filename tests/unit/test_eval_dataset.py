import re
from collections import Counter

import pytest

from eval.dataset.loader import load_dataset, load_dialogs
from eval.dataset.schemas import CaseGroup, EvalCase, EvalDialog
from eval.harness.environment import DATASET, DIALOGS, VAULT
from modules.obsidian.frontmatter import parse_note, transcript_filename
from modules.obsidian.schemas import ParsedNote

CASES = load_dataset(DATASET, VAULT).cases
DIALOG_CASES = load_dialogs(DIALOGS, VAULT).dialogs


def _processed(name: str) -> ParsedNote:
    """Read a processed note of the eval vault.

    Args:
        name: Filename inside 'Processed'.

    Returns:
        The parsed note.
    """
    return parse_note((VAULT / "Processed" / name).read_text(encoding="utf-8"))


def _raw(name: str) -> str:
    """Read the raw transcript a processed note was made from.

    Args:
        name: Filename of the processed note.

    Returns:
        Text of the transcript.
    """
    filename = transcript_filename(_processed(name).meta)
    assert filename is not None, f"{name} has no source link"
    return (VAULT / "RAW" / filename).read_text(encoding="utf-8")


def _contains(text: str, fact: str) -> bool:
    """Tell whether the text states the fact as a whole word or number.

    Args:
        text: Text to search in.
        fact: Fact to look for; case is ignored.

    Returns:
        True if it is there. '$20M' is not found in '$200M', nor 'Ron' in 'front'.
    """
    pattern = rf"(?<![\w$]){re.escape(fact)}(?!\w|[,.:]\d)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _is_raw_only(case: EvalCase) -> bool:
    """Tell whether none of the case's facts can be found without raw transcripts.

    Args:
        case: Case to check.

    Returns:
        True if the processed notes mention no fact of the case.
    """
    bodies = [_processed(name).body for name in case.expected_notes]
    return bool(bodies) and not any(
        _contains(body, fact) for body in bodies for fact in case.reference_facts
    )


def _check_facts(names: list[str], facts: list[str]) -> None:
    """Fail unless the notes state all the facts, and every note at least one.

    Args:
        names: Filenames of processed notes; their transcripts count too.
        facts: Facts to look for.
    """
    found: set[str] = set()
    for name in names:
        text = _processed(name).body + _raw(name)
        in_note = {fact for fact in facts if _contains(text, fact)}
        assert in_note, f"{name} states none of the facts"
        found |= in_note
    assert found == set(facts)


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        (
            "first",
            {
                "processed": 20,
                "raw_only": 8,
                "unanswerable": 6,
                "get_note": 3,
                "list_tags": 3,
            },
        ),
        (
            "second",
            {
                "processed": 30,
                "raw_only": 10,
                "unanswerable": 14,
                "get_note": 3,
                "list_tags": 3,
            },
        ),
        ("third", {"multi_note": 15}),
    ],
)
def test_dataset_has_every_kind_of_question(
    group: CaseGroup, expected: dict[str, int]
) -> None:
    """Verifies the planned mix, which the reported numbers depend on."""
    assert Counter(case.kind for case in CASES if case.group == group) == expected


def test_a_group_can_be_left_out() -> None:
    """Verifies the hard questions do not get into the usual averages."""
    usual = load_dataset(DATASET, VAULT).without_group("third").cases

    assert len(usual) == 100
    assert {case.group for case in usual} == {"first", "second"}


def test_there_are_dialogs_of_every_kind() -> None:
    """Verifies the planned mix, and that no id is shared with a single question."""
    assert Counter(dialog.kind for dialog in DIALOG_CASES) == {
        "reference": 8,
        "swap": 6,
        "narrow": 4,
        "about_dialog": 4,
        "unanswerable": 3,
    }
    assert not {dialog.id for dialog in DIALOG_CASES} & {case.id for case in CASES}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_raw_only_is_true_to_the_notes(case: EvalCase) -> None:
    """Verifies the flag matches where the facts really are."""
    assert case.raw_only is _is_raw_only(case)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_facts_are_stated_in_expected_notes(case: EvalCase) -> None:
    """Verifies every fact is really in the notes, and every note adds a fact."""
    if case.expected_tool == "list_tags":
        used = {
            tag
            for path in (VAULT / "Processed").glob("*.md")
            for tag in _processed(path.name).meta.tags
        }
        assert set(case.reference_facts) <= used
        return

    _check_facts(case.expected_notes, case.reference_facts)


@pytest.mark.parametrize(
    "dialog",
    [dialog for dialog in DIALOG_CASES if dialog.kind != "about_dialog"],
    ids=lambda dialog: dialog.id,
)
def test_facts_of_dialogs_are_stated_in_expected_notes(dialog: EvalDialog) -> None:
    """Verifies the same for dialogs, except conclusions, which no note states."""
    _check_facts(dialog.expected_notes, dialog.reference_facts)


@pytest.mark.parametrize(
    "case", [case for case in CASES if case.expected_filters], ids=lambda case: case.id
)
def test_expected_filters_keep_expected_notes(case: EvalCase) -> None:
    """Verifies a search with the expected filters can find the expected notes."""
    filters = case.expected_filters
    assert filters is not None

    for name in case.expected_notes:
        meta = _processed(name).meta
        assert meta.created is not None
        day = meta.created.date()
        assert filters.date_from is None or filters.date_from <= day
        assert filters.date_to is None or day <= filters.date_to
        assert not filters.tags or set(filters.tags) & set(meta.tags)
