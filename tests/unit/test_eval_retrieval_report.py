import pytest

from core.config import settings
from eval.retrieval.report import build_report, format_table
from eval.retrieval.schemas import FoundNote, RetrievalReport, RetrievalResult


def _result(
    case_id: str, retrieved: dict[str, float], expected: list[str]
) -> RetrievalResult:
    """Return the search result of one question."""
    found = [FoundNote(filepath=n, score=score) for n, score in retrieved.items()]
    return RetrievalResult(case_id=case_id, expected_notes=expected, found=found)


@pytest.fixture
def report() -> RetrievalReport:
    """Report on four questions, one of them also run with filters.

    Returns:
        The report.
    """
    results = [
        _result("brakes", {"Brakes.md": 0.8, "Tires.md": 0.6}, ["Brakes.md"]),
        _result("service", {"April.md": 0.6, "September.md": 0.4}, ["September.md"]),
        _result("dog", {"Tires.md": 0.2}, []),
        _result("gift", {"Gift.md": 0.6}, []),
    ]
    filtered = [_result("service", {"September.md": 0.4}, ["September.md"])]
    return build_report(results, filtered, second_group={"service", "dog"})


def test_report_compares_filters_on_the_same_questions(report: RetrievalReport) -> None:
    """Verifies the filtered run is not compared with other questions."""
    without, with_filters = report.variants[4:6]

    assert (without.metrics.questions, without.metrics.hit_at_1) == (1, 0)
    assert (with_filters.metrics.questions, with_filters.metrics.hit_at_1) == (1, 1)


def test_report_records_what_was_measured(report: RetrievalReport) -> None:
    """Verifies the settings needed to repeat the run are stored."""
    assert report.embedding_model == settings.EMBEDDING_MODEL
    assert report.limit == 5
    assert report.commit


def test_report_shows_both_sides_of_each_threshold(report: RetrievalReport) -> None:
    """Verifies a threshold loses answers but silences unanswerable questions."""
    rows = [
        (v.score_threshold, v.metrics.hit_at_5, v.unanswerable, v.unanswerable_empty)
        for v in report.variants[:4]
    ]

    assert rows == [(None, 1, 2, 0), (0.3, 1, 2, 1), (0.5, 0.5, 2, 1), (0.7, 0.5, 2, 2)]


def test_new_questions_are_measured_the_way_rag_searches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies only their notes count, and only as many as /rag takes."""
    monkeypatch.setattr(settings, "QDRANT_SEARCH_LIMIT", 1)
    results = [
        _result("old", {"Old.md": 0.35}, ["Old.md"]),
        _result("first", {"First.md": 0.35}, ["First.md"]),
        _result("second", {"Other.md": 0.9, "Second.md": 0.8}, ["Second.md"]),
        _result("dog", {"Tires.md": 0.35}, []),
    ]

    report = build_report(results, results[:1], second_group={"first", "second", "dog"})

    assert [
        (v.name, v.metrics.questions, v.metrics.hit_at_5, v.unanswerable_empty)
        for v in report.variants[-2:]
    ] == [("new, 1 notes, 0.3", 2, 0.5, 0), ("new, 1 notes, 0.4", 2, 0, 1)]


def test_format_table(report: RetrievalReport) -> None:
    """Verifies the table lines up and shows shares as percentages."""
    assert format_table(report.variants).splitlines() == [
        "variant                     questions   hit@1   hit@3   hit@5    MRR   empty",
        "all, no threshold                   2     50%    100%    100%   0.75     0/2",
        "all, threshold 0.3                  2     50%    100%    100%   0.75     1/2",
        "all, threshold 0.5                  2     50%     50%     50%   0.50     1/2",
        "all, threshold 0.7                  2     50%     50%     50%   0.50     2/2",
        "filterable, no filters              1      0%    100%    100%   0.50       -",
        "filterable, with filters            1    100%    100%    100%   1.00       -",
        "new, 3 notes, 0.3                   1      0%    100%    100%   0.50     1/1",
        "new, 3 notes, 0.4                   1      0%    100%    100%   0.50     1/1",
    ]


def test_places_follow_expected_notes() -> None:
    """Verifies each expected note gets its own place, or none if not found."""
    result = _result("services", {"a": 0.9, "b": 0.8, "c": 0.7}, ["c", "x", "a"])

    assert result.places == [3, None, 1]
