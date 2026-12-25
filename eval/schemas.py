from collections import Counter
from datetime import date, datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

ExpectedTool = Literal["search_notes", "get_note", "list_tags"]
System = Literal["rag", "agent"]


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


class FoundNote(BaseModel):
    """One note in the search results.

    Attributes:
        filepath: Path of the note inside 'Processed'.
        score: Cosine similarity between the question and the note.
    """

    filepath: str
    score: float


class RetrievalResult(BaseModel):
    """What the search returned for one question.

    Attributes:
        case_id: Id of the question in the dataset.
        expected_notes: Notes that hold the answer, empty if there is no answer.
        found: Found notes, best first.
    """

    case_id: str
    expected_notes: list[str]
    found: list[FoundNote]

    @property
    def retrieved_notes(self) -> list[str]:
        """Paths of the found notes, best first."""
        return [note.filepath for note in self.found]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def places(self) -> list[int | None]:
        """Place of each expected note, from 1; None if it was not found."""
        order = {name: place for place, name in enumerate(self.retrieved_notes, 1)}
        return [order.get(name) for name in self.expected_notes]


class RetrievalMetrics(BaseModel):
    """Search quality averaged over a set of questions.

    Attributes:
        questions: How many questions were measured.
        hit_at_1: Share of questions with an expected note in the first place.
        hit_at_3: Share with an expected note among the first three.
        hit_at_5: Share with an expected note among the first five.
        mrr: Mean of 1/place of the first expected note, 0 where not found.
    """

    questions: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float


class RetrievalVariant(BaseModel):
    """Metrics of one way to run the search, a row of the report table.

    Attributes:
        name: What was measured.
        score_threshold: Lowest similarity a note needed, None if any would do.
        metrics: Averages over the questions that have an answer.
        unanswerable: How many questions have no answer in the notes.
        unanswerable_empty: For how many of them nothing was found, as it should be.
    """

    name: str
    score_threshold: float | None
    metrics: RetrievalMetrics
    unanswerable: int
    unanswerable_empty: int


class RetrievalReport(BaseModel):
    """A saved run: the numbers and the settings they were measured with.

    Attributes:
        created_at: When the run finished.
        commit: Code version, ending with '-dirty' if it had uncommitted changes.
        embedding_model: Model that made the vectors.
        limit: How many notes each search returned at most.
        variants: Metrics to compare.
        results: What was found for every question, without filters.
        filtered_results: The same for the questions with expected filters.
    """

    created_at: datetime
    commit: str
    embedding_model: str
    limit: int
    variants: list[RetrievalVariant]
    results: list[RetrievalResult]
    filtered_results: list[RetrievalResult]


class FaithfulnessVerdict(BaseModel):
    """The judge's verdict on whether the notes support an answer.

    Attributes:
        score: Share of the answer's claims that the notes support.
        unsupported_claims: Claims the notes do not support.
    """

    score: float = Field(
        ge=0, le=1, description="Share of claims the notes support, from 0 to 1."
    )
    unsupported_claims: list[str] = Field(
        description="Claims from the answer that the notes do not support."
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        """Reject a score that does not match the listed claims.

        Returns:
            The verdict unchanged.

        Raises:
            ValueError: If a perfect score comes with unsupported claims, or a
                lower one without any.
        """
        if (self.score == 1) != (not self.unsupported_claims):
            raise ValueError(
                f"score {self.score} does not match "
                f"{len(self.unsupported_claims)} unsupported claims"
            )
        return self


class CorrectnessVerdict(BaseModel):
    """The judge's verdict on whether an answer contains the expected facts.

    Attributes:
        covered_facts: Expected facts the answer states.
        missing_facts: Expected facts it does not state or gets wrong.
    """

    covered_facts: list[str] = Field(description="Facts the answer states.")
    missing_facts: list[str] = Field(
        description="Facts the answer does not state or gets wrong."
    )


class Reply(BaseModel):
    """What a system replied to one question.

    Attributes:
        text: The answer, before it is formatted for Telegram.
        notes: Everything the model could see when it wrote the answer.
    """

    text: str
    notes: str


class SystemAnswer(BaseModel):
    """A reply together with how it was obtained.

    Attributes:
        run: Number of the run, from 1.
        system: Which system answered.
        case_id: Id of the question in the dataset.
        seconds: How long the user would have waited.
        text: The answer, None if the system failed.
        notes: Everything the model could see when it wrote the answer.
        error: Why there is no answer, None if there is one.
    """

    run: int
    system: System
    case_id: str
    seconds: float
    text: str | None
    notes: str
    error: str | None


class AnswersReport(BaseModel):
    """Saved answers of both systems and the settings they were given with.

    Attributes:
        created_at: When the answers were collected.
        commit: Code version, ending with '-dirty' if it had uncommitted changes.
        llm_model: Model that wrote the answers.
        embedding_model: Model that made the vectors.
        answers: Every answer of every run.
    """

    created_at: datetime
    commit: str
    llm_model: str
    embedding_model: str
    answers: list[SystemAnswer]
