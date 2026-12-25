from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from eval.dataset.schemas import CaseKind
from eval.harness.schemas import Report, TokenUsage

System = Literal["rag", "agent"]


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
        num_ctx: Context window of the model, None in reports older than this field.
        small_to_big: Whether /rag got the raw transcripts of the notes it found.
        answers: Every answer of every run.
    """

    llm_model: str
    embedding_model: str
    num_ctx: int | None = None
    small_to_big: bool = False
    answers: list[SystemAnswer]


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
