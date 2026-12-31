from collections import Counter
from datetime import date
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

ExpectedTool = Literal["search_notes", "get_note", "list_tags"]

CaseKind = Literal[
    "processed", "raw_only", "multi_note", "unanswerable", "get_note", "list_tags"
]

# The second group was written after the search had been tuned on the first one. The
# third holds questions that are hard for a single search on purpose, so its results are
# never averaged with the others.
CaseGroup = Literal["first", "second", "third"]

DialogKind = Literal["reference", "swap", "narrow", "about_dialog", "unanswerable"]

# What a correct answer states when the notes do not hold the answer. Judged
# like any other fact, so these questions need no metric of their own.
NO_ANSWER_FACT = "The answer says that the notes do not contain this information"


def _check_unique(ids: list[str]) -> None:
    """Reject repeated ids, which would mix up results in reports.

    Args:
        ids: Ids of all questions or dialogs of a set.

    Raises:
        ValueError: If two of them are the same.
    """
    repeated = sorted(one for one, count in Counter(ids).items() if count > 1)
    if repeated:
        raise ValueError(f"repeated case ids: {', '.join(repeated)}")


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
        raw_only: Whether the facts are only in the raw transcript, not in the
            processed note the search finds.
        multi_note: Whether the answer has to be put together from several notes.
        group: Which part of the set the case belongs to.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    question: str = Field(min_length=1)
    expected_notes: list[str]
    expected_tool: ExpectedTool
    reference_facts: list[str]
    expected_filters: ExpectedFilters | None = None
    raw_only: bool = False
    multi_note: bool = False
    group: CaseGroup = "first"

    @property
    def is_answerable(self) -> bool:
        """Whether the vault or the tag list contains the answer."""
        return bool(self.reference_facts)

    @property
    def kind(self) -> CaseKind:
        """Kind of question: the expected tool, or for searches where the answer is."""
        if self.expected_tool != "search_notes":
            return self.expected_tool
        if not self.is_answerable:
            return "unanswerable"
        if self.multi_note:
            return "multi_note"
        return "raw_only" if self.raw_only else "processed"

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
        if self.raw_only and (self.expected_tool != "search_notes" or not notes):
            raise ValueError("only a search with expected notes can be raw_only")
        if self.multi_note and len(notes) < 2:
            raise ValueError("a multi_note case needs at least two expected notes")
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
        """Check the ids of the questions.

        Returns:
            The dataset unchanged.
        """
        _check_unique([case.id for case in self.cases])
        return self

    def without_group(self, group: CaseGroup) -> "EvalDataset":
        """Leave out one group of questions.

        Args:
            group: The group.

        Returns:
            The dataset with the other groups.
        """
        return EvalDataset(cases=[case for case in self.cases if case.group != group])


class EvalDialog(BaseModel):
    """A dialog of a few turns; only the answer to the last one is judged.

    Attributes:
        id: Stable name of the dialog, used in reports.
        kind: What makes the last turn depend on the earlier ones.
        turns: What the user asks, in order.
        standalone: The last turn written so that it makes sense alone. It is for
            the judge, the systems never see it.
        expected_notes: Files from the vault's 'Processed' folder that hold the
            answer to the last turn.
        reference_facts: Facts a correct last answer must contain.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    kind: DialogKind
    turns: list[str] = Field(min_length=2, max_length=3)
    standalone: str = Field(min_length=1)
    expected_notes: list[str]
    reference_facts: list[str]

    @property
    def question(self) -> str:
        """The question the last answer is judged by."""
        return self.standalone

    @model_validator(mode="after")
    def _check_expectations(self) -> Self:
        """Reject a dialog whose kind does not match its notes and facts.

        Returns:
            The dialog unchanged.

        Raises:
            ValueError: If only an unanswerable dialog should have none of them.
        """
        answerable = self.kind != "unanswerable"
        if not (bool(self.expected_notes) == bool(self.reference_facts) == answerable):
            raise ValueError(
                "expected_notes and reference_facts must be empty for an "
                "unanswerable dialog and filled for any other"
            )
        return self


class DialogDataset(BaseModel):
    """The whole set of dialogs.

    Attributes:
        dialogs: Dialogs with unique ids.
    """

    model_config = ConfigDict(extra="forbid")

    dialogs: list[EvalDialog] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique_ids(self) -> Self:
        """Check the ids of the dialogs.

        Returns:
            The dataset unchanged.
        """
        _check_unique([dialog.id for dialog in self.dialogs])
        return self
