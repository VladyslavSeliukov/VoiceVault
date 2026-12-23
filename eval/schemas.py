from collections import Counter
from datetime import date
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ExpectedTool = Literal["search_notes", "get_note", "list_tags"]


class ExpectedFilters(BaseModel):
    """Search filters the agent should derive from a question.

    Field names match the arguments of the search_notes tool.

    Attributes:
        tags: Tags named in the question.
        date_from: First day the question asks about.
        date_to: Last day the question asks about, inclusive.
    """

    model_config = ConfigDict(extra="forbid")

    tags: list[str] = Field(default_factory=list)
    date_from: date | None = None
    date_to: date | None = None

    @model_validator(mode="after")
    def _check_filters(self) -> Self:
        """Reject an empty filter block and a reversed date range.

        Returns:
            The filters unchanged.

        Raises:
            ValueError: If no filter is set or the range ends before it starts.
        """
        if not self.tags and self.date_from is None and self.date_to is None:
            raise ValueError("expected_filters is empty: set a filter or remove it")
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError(
                f"date_from {self.date_from} is later than date_to {self.date_to}"
            )
        return self


class EvalCase(BaseModel):
    """One question with everything needed to judge the answer to it.

    A search question without expected notes is unanswerable: the right answer
    is to say that the notes do not contain it.

    Attributes:
        id: Stable name of the case, used in reports.
        question: What the user asks.
        expected_notes: Files from the vault's 'Processed' folder that hold the
            answer.
        expected_tool: Tool the agent should call first.
        reference_facts: Facts a correct answer must contain.
        expected_filters: Filters the first search should use, if the question
            implies any.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    question: str = Field(min_length=1)
    expected_notes: list[str]
    expected_tool: ExpectedTool
    reference_facts: list[str]
    expected_filters: ExpectedFilters | None = None

    @property
    def is_answerable(self) -> bool:
        """Whether the vault or the tag list contains the answer."""
        return bool(self.reference_facts)

    @model_validator(mode="after")
    def _check_expectations(self) -> Self:
        """Reject expectations that contradict each other.

        Returns:
            The case unchanged.

        Raises:
            ValueError: If the notes, facts, tool and filters do not fit together.
        """
        notes, facts = self.expected_notes, self.reference_facts
        if len(set(notes)) != len(notes):
            raise ValueError("expected_notes contains the same note twice")

        if self.expected_tool == "list_tags":
            if notes or not facts:
                raise ValueError("a list_tags case needs facts and no expected_notes")
        elif bool(notes) != bool(facts):
            raise ValueError(
                "expected_notes and reference_facts must be both filled, "
                "or both empty for an unanswerable question"
            )

        if self.expected_tool == "get_note" and len(notes) != 1:
            raise ValueError("a get_note case needs exactly one expected note")
        if self.expected_filters and self.expected_tool != "search_notes":
            raise ValueError("only search_notes cases can have expected_filters")
        return self


class EvalDataset(BaseModel):
    """The whole question set.

    Attributes:
        cases: Questions with unique ids.
    """

    model_config = ConfigDict(extra="forbid")

    cases: list[EvalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique_ids(self) -> Self:
        """Reject repeated ids, which would mix up results in reports.

        Returns:
            The dataset unchanged.

        Raises:
            ValueError: If two cases share an id.
        """
        counts = Counter(case.id for case in self.cases)
        repeated = sorted(case_id for case_id, count in counts.items() if count > 1)
        if repeated:
            raise ValueError(f"repeated case ids: {', '.join(repeated)}")
        return self


def load_dataset(dataset_path: Path, vault_path: Path) -> EvalDataset:
    """Load the question set and check it against the vault.

    Names are compared with the folder listing instead of `Path.exists()`: on
    macOS that ignores case, while Qdrant and CI on Linux do not.

    Args:
        dataset_path: YAML file with the questions.
        vault_path: Root folder of the vault, the one that contains 'Processed'.

    Returns:
        The validated dataset.

    Raises:
        ValueError: If the file does not match the schema or a case expects a
            note that is not in the vault.
    """
    data = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
    dataset = EvalDataset.model_validate(data)

    notes_dir = vault_path / "Processed"
    existing = {str(path.relative_to(notes_dir)) for path in notes_dir.rglob("*.md")}
    missing = [
        f"{case.id}: {note}"
        for case in dataset.cases
        for note in case.expected_notes
        if note not in existing
    ]
    if missing:
        raise ValueError("expected notes not found in the vault: " + "; ".join(missing))
    return dataset
