import re
from collections import Counter

import pytest

from eval.dataset import load_dataset
from eval.environment import DATASET, VAULT
from eval.schemas import EvalCase
from modules.obsidian.frontmatter import parse_note
from modules.obsidian.schemas import ParsedNote
from tests.helpers import raw_filename

CASES = load_dataset(DATASET, VAULT).cases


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
    path = VAULT / "RAW" / raw_filename(_processed(name).meta)
    return path.read_text(encoding="utf-8")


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


def _kind(case: EvalCase) -> str:
    """Name the kind of question, the way the dataset groups them.

    Args:
        case: Case to classify.

    Returns:
        The expected tool, or for searches where the answer is.
    """
    if case.expected_tool != "search_notes":
        return case.expected_tool
    if not case.is_answerable:
        return "unanswerable"
    return "raw_only" if _is_raw_only(case) else "processed"


def test_dataset_has_every_kind_of_question() -> None:
    """Verifies the planned mix, which the reported numbers depend on."""
    kinds = Counter(_kind(case) for case in CASES)

    assert kinds == {
        "processed": 20,
        "raw_only": 8,
        "unanswerable": 6,
        "get_note": 3,
        "list_tags": 3,
    }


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

    found: set[str] = set()
    for name in case.expected_notes:
        text = _processed(name).body + _raw(name)
        in_note = {fact for fact in case.reference_facts if _contains(text, fact)}
        assert in_note, f"{name} states none of the facts"
        found |= in_note
    assert found == set(case.reference_facts)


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
