from collections import Counter
from datetime import date, datetime
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

ExpectedTool = Literal["search_notes", "get_note", "list_tags"]
System = Literal["rag", "agent"]
CaseKind = Literal["processed", "raw_only", "unanswerable", "get_note", "list_tags"]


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
        raw_only: Whether the facts are only in the raw transcript, which
            neither /rag nor the agent can read.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    question: str = Field(min_length=1)
    expected_notes: list[str]
    expected_tool: ExpectedTool
    reference_facts: list[str]
    expected_filters: ExpectedFilters | None = None
    raw_only: bool = False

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


class Report(BaseModel):
    """What every saved run has in common.

    Attributes:
        created_at: When the run was made.
        commit: Code version, ending with '-dirty' if it had uncommitted changes.
    """

    created_at: datetime
    commit: str


class RetrievalReport(Report):
    """A saved run of the search and the settings it was measured with.

    Attributes:
        embedding_model: Model that made the vectors.
        limit: How many notes each search returned at most.
        variants: Metrics to compare.
        results: What was found for every question, without filters.
        filtered_results: The same for the questions with expected filters.
    """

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


class AnswersReport(Report):
    """Saved answers of both systems and the settings they were given with.

    Attributes:
        llm_model: Model that wrote the answers.
        embedding_model: Model that made the vectors.
        answers: Every answer of every run.
    """

    llm_model: str
    embedding_model: str
    answers: list[SystemAnswer]


class AnswerScore(BaseModel):
    """The judge's opinion of one answer.

    Attributes:
        run: Number of the run, from 1.
        system: Which system answered.
        case_id: Id of the question in the dataset.
        faithfulness: Whether the notes support the answer, None if the system
            failed and there is nothing to check.
        correctness: Which expected facts the answer contains.
    """

    run: int
    system: System
    case_id: str
    faithfulness: FaithfulnessVerdict | None
    correctness: CorrectnessVerdict


class AnswerMetrics(BaseModel):
    """Averages of one system over one kind of question in one run.

    Attributes:
        kind: Kind of question.
        system: Which system answered.
        run: Number of the run, from 1.
        questions: How many questions were averaged.
        failed: How many of them got an error instead of an answer.
        faithfulness: Average share of supported claims, failures left out; None
            if there were only failures.
        coverage: Average share of expected facts in the answer, 0 for a failure.
        seconds: Median time to an answer or a failure.
    """

    kind: CaseKind
    system: System
    run: int
    questions: int
    failed: int
    faithfulness: float | None
    coverage: float
    seconds: float


class TokenUsage(BaseModel):
    """Tokens a paid model used, as its provider counted them.

    Attributes:
        model: Name of the model.
        input_tokens: Tokens in the prompts.
        output_tokens: Tokens in the replies, thinking included.
    """

    model: str
    input_tokens: int
    output_tokens: int


class ScoresReport(Report):
    """Saved verdicts of the judge.

    Attributes:
        answers_file: File with the answers that were judged.
        usage: Which model judged them and how many tokens it used.
        metrics: Averages to compare.
        scores: Verdict on every answer.
    """

    answers_file: str
    usage: list[TokenUsage]
    metrics: list[AnswerMetrics]
    scores: list[AnswerScore]


class ToolChoice(BaseModel):
    """The first tool call of the agent for one question.

    Attributes:
        run: Number of the run, from 1.
        model: Model that made the choice.
        case_id: Id of the question in the dataset.
        tool: Name of the tool, None if the agent answered without one.
        arguments: What the model passed to it.
        right_tool: Whether this is the expected tool.
        right_filters: Whether the search has exactly the expected filters, None
            if the question needs no search.
    """

    run: int
    model: str
    case_id: str
    tool: str | None
    arguments: dict[str, Any]
    right_tool: bool
    right_filters: bool | None


class ToolMetrics(BaseModel):
    """Averages of one model in one run.

    Attributes:
        model: Model that made the choices.
        run: Number of the run, from 1.
        tool_accuracy: Share of questions with the expected first tool.
        filters_set: Share of questions that name a tag or a date and got exactly
            these filters.
        filters_not_invented: Share of the other search questions that got none.
    """

    model: str
    run: int
    tool_accuracy: float
    filters_set: float
    filters_not_invented: float


class ToolsReport(Report):
    """Saved first tool calls of several models.

    Attributes:
        usage: Tokens each model used.
        metrics: Averages to compare.
        choices: Every call.
    """

    usage: list[TokenUsage]
    metrics: list[ToolMetrics]
    choices: list[ToolChoice]
