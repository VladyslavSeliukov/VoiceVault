from collections.abc import Collection, Sequence
from statistics import fmean

from eval.retrieval.schemas import RetrievalMetrics, RetrievalResult


def _check_expected(expected: Collection[str]) -> None:
    """Reject a question no note can answer: it has no right place to measure.

    Args:
        expected: Notes that hold the answer.

    Raises:
        ValueError: If there are none.
    """
    if not expected:
        raise ValueError("the question has no expected notes to look for")


def hit_at_k(retrieved: Sequence[str], expected: Collection[str], k: int) -> bool:
    """Tell whether the first k results contain an expected note.

    Args:
        retrieved: Found notes, best first.
        expected: Notes that hold the answer; one of them is enough.
        k: How many of the first results to look at.

    Returns:
        True if at least one expected note is among them.

    Raises:
        ValueError: If k is below 1 or the question has no expected notes.
    """
    _check_expected(expected)
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return any(note in expected for note in retrieved[:k])


def reciprocal_rank(retrieved: Sequence[str], expected: Collection[str]) -> float:
    """Score a search by the place of the first expected note.

    Args:
        retrieved: Found notes, best first.
        expected: Notes that hold the answer; the highest one counts.

    Returns:
        1 for the first place, 1/2 for the second and so on, 0 if none was found.
    """
    _check_expected(expected)
    for place, note in enumerate(retrieved, start=1):
        if note in expected:
            return 1 / place
    return 0.0


def summarize(results: Sequence[RetrievalResult]) -> RetrievalMetrics:
    """Average the metrics over all questions of a run.

    Args:
        results: Search results of questions that have expected notes.

    Returns:
        Share of hits at 1, 3 and 5, and the mean reciprocal rank (MRR).

    Raises:
        ValueError: If there are no results.
    """
    if not results:
        raise ValueError("no results to summarize")

    def hit_rate(k: int) -> float:
        """Return the share of questions with a hit in the first k results."""
        return fmean(hit_at_k(r.retrieved_notes, r.expected_notes, k) for r in results)

    return RetrievalMetrics(
        questions=len(results),
        hit_at_1=hit_rate(1),
        hit_at_3=hit_rate(3),
        hit_at_5=hit_rate(5),
        mrr=fmean(
            reciprocal_rank(r.retrieved_notes, r.expected_notes) for r in results
        ),
    )
