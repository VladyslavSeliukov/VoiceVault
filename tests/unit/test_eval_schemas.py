from typing import Any, get_args

import pytest
from pydantic import ValidationError

from eval.schemas import EvalCase, EvalDataset, ExpectedTool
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
    ("changes", "answerable"),
    [
        ({}, True),
        ({"expected_notes": [], "reference_facts": []}, False),
        ({"expected_tool": "get_note"}, True),
        ({"expected_tool": "list_tags", "expected_notes": []}, True),
    ],
)
def test_case_kinds(changes: dict[str, Any], answerable: bool) -> None:
    """Verifies every kind of question is accepted and classified."""
    assert EvalCase.model_validate(eval_case(**changes)).is_answerable is answerable


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"expected_tool": "delete_note"}, "expected_tool"),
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
