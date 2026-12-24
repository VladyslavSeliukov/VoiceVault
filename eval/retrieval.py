from collections.abc import Sequence

from eval.metrics import summarize
from eval.schemas import (
    EvalCase,
    EvalDataset,
    FoundNote,
    RetrievalMetrics,
    RetrievalResult,
)
from modules.ai.tools.core import search_notes

SEARCH_LIMIT = 5


async def search_case(case: EvalCase) -> RetrievalResult:
    """Ask one question the way the agent's search tool does.

    Args:
        case: Question to search for.

    Returns:
        The found notes with their scores, in the order the search gave them.
    """
    hits = await search_notes(case.question, limit=SEARCH_LIMIT)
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


def measure(results: Sequence[RetrievalResult]) -> RetrievalMetrics:
    """Compute the metrics over the questions that have an answer.

    Args:
        results: Results of a run.

    Returns:
        The averaged metrics.
    """
    return summarize([result for result in results if result.expected_notes])
