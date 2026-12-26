from typing import Any, get_args

import pytest
from pydantic import ValidationError

from eval.dataset.schemas import EvalCase, EvalDataset, EvalDialog, ExpectedTool
from modules.agent.runtime import AGENT_TOOLS
from tests.helpers import eval_case


def test_expected_tools_match_the_agent() -> None:
    """Verifies a renamed or new agent tool is noticed here."""
    assert set(get_args(ExpectedTool)) == {tool.name for tool in AGENT_TOOLS}


def test_dataset_rejects_repeated_ids() -> None:
    """Verifies two cases cannot share an id."""
    with pytest.raises(ValidationError, match="repeated case ids: brakes-cost"):
        EvalDataset.model_validate({"cases": [eval_case(), eval_case()]})


@pytest.mark.parametrize(
    ("changes", "kind"),
    [
        ({}, "processed"),
        ({"raw_only": True}, "raw_only"),
        ({"expected_notes": [], "reference_facts": []}, "unanswerable"),
        ({"expected_tool": "get_note"}, "get_note"),
        ({"expected_tool": "list_tags", "expected_notes": []}, "list_tags"),
    ],
)
def test_case_kinds(changes: dict[str, Any], kind: str) -> None:
    """Verifies every kind of question is accepted and classified."""
    case = EvalCase.model_validate(eval_case(**changes))

    assert case.kind == kind
    assert case.is_answerable is (kind != "unanswerable")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"expected_tool": "delete_note"}, "expected_tool"),
        ({"raw_only": True, "expected_tool": "get_note"}, "raw_only"),
        (
            {"raw_only": True, "expected_notes": [], "reference_facts": []},
            "raw_only",
        ),
        ({"id": "Brakes cost"}, "id"),
        ({"question": ""}, "question"),
        ({"expected_note": ["Brakes.md"]}, "expected_note"),
        ({"reference_facts": []}, "must be both filled"),
        ({"expected_notes": []}, "must be both filled"),
        ({"expected_notes": ["Brakes.md", "Brakes.md"]}, "same note twice"),
        ({"expected_tool": "list_tags"}, "no expected_notes"),
        (
            {"expected_tool": "get_note", "expected_notes": ["Brakes.md", "B.md"]},
            "exactly one expected note",
        ),
        (
            {"expected_tool": "get_note", "expected_filters": {"tags": ["car"]}},
            "only search_notes",
        ),
        ({"expected_filters": {}}, "expected_filters is empty"),
        ({"multi_note": True}, "at least two expected notes"),
        (
            {"expected_filters": {"date_from": "2026-06-01", "date_to": "2026-05-01"}},
            "is later than",
        ),
    ],
)
def test_case_rejects_mistakes(changes: dict[str, Any], message: str) -> None:
    """Verifies each kind of dataset mistake is reported, not ignored."""
    with pytest.raises(ValidationError, match=message):
        EvalCase.model_validate(eval_case(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"turns": ["Only one?"]},
        {"kind": "unanswerable"},
        {"reference_facts": []},
        {"expected_notes": []},
        {"expected_notes": [], "reference_facts": []},
    ],
)
def test_dialog_rejects_mistakes(changes: dict[str, Any]) -> None:
    """Verifies a dialog needs a follow-up, and facts exactly when it has an answer."""
    dialog = {
        "id": "brakes",
        "kind": "reference",
        "turns": ["How much were the brakes?", "Who did it?"],
        "standalone": "Who did the brakes?",
        "expected_notes": ["Brakes.md"],
        "reference_facts": ["Ron"],
    }
    assert EvalDialog.model_validate(dialog).question == "Who did the brakes?"

    with pytest.raises(ValidationError):
        EvalDialog.model_validate(dialog | changes)
