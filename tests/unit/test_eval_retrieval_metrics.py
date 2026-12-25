import pytest

from eval.retrieval.metrics import hit_at_k, reciprocal_rank, summarize
from eval.retrieval.schemas import FoundNote, RetrievalResult


def _result(retrieved: list[str], expected: list[str]) -> RetrievalResult:
    """Return the search result of one question."""
    found = [FoundNote(filepath=name, score=0.5) for name in retrieved]
    return RetrievalResult(case_id="any", expected_notes=expected, found=found)


@pytest.mark.parametrize(
    ("retrieved", "expected", "k", "hit"),
    [
        pytest.param(["a", "b", "c"], ["a"], 1, True, id="first"),
        pytest.param(["a", "b", "c"], ["c"], 3, True, id="last-inside-k"),
        pytest.param(["a", "b", "c"], ["c"], 2, False, id="right-after-k"),
        pytest.param(["a", "b"], ["x"], 2, False, id="not-found"),
        pytest.param(["a"], ["a"], 5, True, id="fewer-results-than-k"),
        pytest.param([], ["a"], 5, False, id="nothing-found"),
        pytest.param(["a", "b"], ["x", "b"], 2, True, id="one-of-two-is-enough"),
    ],
)
def test_hit_at_k(retrieved: list[str], expected: list[str], k: int, hit: bool) -> None:
    """Verifies only the first k results count, and any expected note is a hit."""
    assert hit_at_k(retrieved, expected, k) is hit


@pytest.mark.parametrize(
    ("retrieved", "expected", "rank"),
    [
        pytest.param(["a", "b", "c"], ["a"], 1.0, id="first"),
        pytest.param(["a", "b", "c"], ["c"], 1 / 3, id="third"),
        pytest.param(["a", "b"], ["x"], 0.0, id="not-found"),
        pytest.param([], ["a"], 0.0, id="nothing-found"),
        pytest.param(["a", "b", "c"], ["c", "b"], 1 / 2, id="best-of-two-counts"),
    ],
)
def test_reciprocal_rank(
    retrieved: list[str], expected: list[str], rank: float
) -> None:
    """Verifies the score is one divided by the place of the first expected note."""
    assert reciprocal_rank(retrieved, expected) == pytest.approx(rank)


def test_question_without_expected_notes_is_rejected() -> None:
    """Verifies an unanswerable question cannot be scored as a miss."""
    with pytest.raises(ValueError, match="no expected notes"):
        hit_at_k(["a"], [], 1)
    with pytest.raises(ValueError, match="no expected notes"):
        reciprocal_rank(["a"], [])


def test_k_below_one_is_rejected() -> None:
    """Verifies k=0 is reported instead of making every question a miss."""
    with pytest.raises(ValueError, match="k must be at least 1"):
        hit_at_k(["a"], ["a"], 0)


def test_summarize_averages_over_questions() -> None:
    """Verifies all four numbers on places 1, 3, 5 and not found."""
    notes = ["a", "b", "c", "d", "e"]

    metrics = summarize([_result(notes, [name]) for name in ("a", "c", "e", "x")])

    assert metrics.questions == 4
    assert metrics.hit_at_1 == pytest.approx(1 / 4)
    assert metrics.hit_at_3 == pytest.approx(2 / 4)
    assert metrics.hit_at_5 == pytest.approx(3 / 4)
    assert metrics.mrr == pytest.approx((1 + 1 / 3 + 1 / 5 + 0) / 4)


def test_summarize_rejects_empty_run() -> None:
    """Verifies a run without questions is an error, not a zero score."""
    with pytest.raises(ValueError, match="no results"):
        summarize([])
