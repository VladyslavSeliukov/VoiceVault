from collections.abc import Sequence

from eval.dataset.schemas import EvalCase, EvalDataset, ExpectedFilters
from eval.retrieval.metrics import summarize
from eval.retrieval.schemas import FoundNote, RetrievalMetrics, RetrievalResult
from modules.ai.tools.core import search_notes

SEARCH_LIMIT = 5


async def search_case(
    case: EvalCase, filters: ExpectedFilters | None = None
) -> RetrievalResult:
    """Ask one question the way the agent's search tool does.

    Args:
        case: Question to search for.
        filters: Tags and dates to narrow the search to; all notes by default.

    Returns:
        The found notes with their scores, in the order the search gave them.
    """
    arguments = filters.model_dump() if filters else {}
    hits = await search_notes(case.question, **arguments, limit=SEARCH_LIMIT)
    return RetrievalResult(
        case_id=case.id,
        expected_notes=case.expected_notes,
        found=[FoundNote(filepath=hit.filepath, score=hit.score) for hit in hits],
    )


async def run_retrieval(dataset: EvalDataset) -> list[RetrievalResult]:
    """Search for every question the agent should answer by searching.

    Questions about tags need no search, and those that name a file would be
    found by that name and make the search look better than it is.

    Args:
        dataset: The question set.

    Returns:
        One result per question, unanswerable ones included.
    """
    return [
        await search_case(case)
        for case in dataset.cases
        if case.expected_tool == "search_notes"
    ]


async def run_with_filters(dataset: EvalDataset) -> list[RetrievalResult]:
    """Search again for the questions that name a tag or a date, now filtered.

    The filters come from the dataset, so this is the best the agent could get;
    whether it sets them itself is not measured here.

    Args:
        dataset: The question set.

    Returns:
        One result per question with expected filters.
    """
    return [
        await search_case(case, case.expected_filters)
        for case in dataset.cases
        if case.expected_filters
    ]


def apply_threshold(
    results: Sequence[RetrievalResult], threshold: float
) -> list[RetrievalResult]:
    """Drop found notes that are not similar enough to the question.

    Results are sorted by score, so this gives what Qdrant would return with
    `score_threshold`, without searching again.

    Args:
        results: Results of a run without a threshold.
        threshold: Lowest score to keep.

    Returns:
        Copies of the results with the notes that are left.
    """
    return [
        result.model_copy(
            update={"found": [note for note in result.found if note.score >= threshold]}
        )
        for result in results
    ]


def measure(results: Sequence[RetrievalResult]) -> RetrievalMetrics:
    """Compute the metrics over the questions that have an answer.

    Args:
        results: Results of a run.

    Returns:
        The averaged metrics.
    """
    return summarize([result for result in results if result.expected_notes])
