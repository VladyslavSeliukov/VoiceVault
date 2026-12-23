from datetime import date
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml
from pydantic import ValidationError

from eval.schemas import EvalCase, EvalDataset, ExpectedTool, load_dataset
from modules.agent.runtime import AGENT_TOOLS


def _case(**changes: Any) -> dict[str, Any]:
    """Build a valid search case, with some fields replaced.

    Args:
        **changes: Fields to replace or add.

    Returns:
        The case as YAML would give it.
    """
    return {
        "id": "brakes-cost",
        "question": "How much were the new brakes?",
        "expected_notes": ["Brakes.md"],
        "expected_tool": "search_notes",
        "reference_facts": ["$4,200"],
        **changes,
    }


def _write(tmp_path: Path, text: str) -> tuple[Path, Path]:
    """Write a dataset next to a vault with one note, 'Brakes.md'.

    Args:
        tmp_path: Folder to write to.
        text: YAML of the dataset.

    Returns:
        Paths of the dataset file and the vault.
    """
    processed = tmp_path / "vault" / "Processed"
    processed.mkdir(parents=True)
    (processed / "Brakes.md").write_text("Brakes, $4,200.")
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(text)
    return dataset, tmp_path / "vault"


def test_expected_tools_match_the_agent() -> None:
    """Verifies a renamed or new agent tool is noticed here."""
    assert set(get_args(ExpectedTool)) == {tool.name for tool in AGENT_TOOLS}


def test_load_dataset_reads_yaml(tmp_path: Path) -> None:
    """Verifies a complete case survives loading, dates included."""
    paths = _write(
        tmp_path,
        """
cases:
  - id: brakes-cost
    question: How much were the new brakes?
    expected_notes: [Brakes.md]
    expected_tool: search_notes
    reference_facts: ["$4,200"]
    expected_filters:
      tags: [car]
      date_from: 2026-05-01
      date_to: 2026-05-31
""",
    )

    (case,) = load_dataset(*paths).cases

    assert case.reference_facts == ["$4,200"]
    assert case.expected_filters is not None
    assert case.expected_filters.date_to == date(2026, 5, 31)


@pytest.mark.parametrize("name", ["Breaks.md", "brakes.md"])
def test_load_dataset_rejects_unknown_note(tmp_path: Path, name: str) -> None:
    """Verifies a typo is caught, even one macOS would forgive (letter case)."""
    text = yaml.safe_dump({"cases": [_case(expected_notes=[name])]})

    with pytest.raises(ValueError, match=f"brakes-cost: {name}"):
        load_dataset(*_write(tmp_path, text))


def test_load_dataset_rejects_unquoted_time(tmp_path: Path) -> None:
    """Verifies YAML turning 1:50 into the number 110 does not go unnoticed."""
    text = yaml.safe_dump({"cases": [_case(reference_facts=["FACT"])]})

    with pytest.raises(ValidationError, match="reference_facts"):
        load_dataset(*_write(tmp_path, text.replace("FACT", "1:50")))


def test_dataset_rejects_repeated_ids() -> None:
    """Verifies two cases cannot share an id."""
    with pytest.raises(ValidationError, match="repeated case ids: brakes-cost"):
        EvalDataset.model_validate({"cases": [_case(), _case()]})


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
    assert EvalCase.model_validate(_case(**changes)).is_answerable is answerable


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
        EvalCase.model_validate(_case(**changes))
