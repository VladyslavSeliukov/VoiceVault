from pydantic import BaseModel, computed_field

from eval.harness.schemas import Report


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
