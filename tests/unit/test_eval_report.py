import subprocess
from pathlib import Path

import pytest
from langchain_core.messages.ai import UsageMetadata

from core.config import settings
from eval.report import (
    build_report,
    current_commit,
    format_table,
    save_report,
    share_of_runs,
    total_usage,
)
from eval.schemas import FoundNote, RetrievalReport, RetrievalResult, TokenUsage


def _result(
    case_id: str, retrieved: dict[str, float], expected: list[str]
) -> RetrievalResult:
    """Return the search result of one question."""
    found = [FoundNote(filepath=n, score=score) for n, score in retrieved.items()]
    return RetrievalResult(case_id=case_id, expected_notes=expected, found=found)


def _git(repo: Path, *args: str) -> None:
    """Run git in a test repository."""
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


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
    return build_report(results, filtered)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Create a git repository with one commit.

    Returns:
        Its root folder.
    """
    _git(tmp_path, "init")
    (tmp_path / "code.py").write_text("limit = 5")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "--no-verify", "-m", "first")
    return tmp_path


def test_report_compares_filters_on_the_same_questions(report: RetrievalReport) -> None:
    """Verifies the filtered run is not compared with other questions."""
    without, with_filters = report.variants[-2:]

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
    ]


def test_save_report(report: RetrievalReport, tmp_path: Path) -> None:
    """Verifies the file is named by date and can be read back."""
    path = save_report(report, tmp_path / "results", "retrieval")

    text = path.read_text(encoding="utf-8")
    assert path.name == f"{report.created_at:%Y-%m-%d}_retrieval.json"
    assert RetrievalReport.model_validate_json(text) == report


def test_places_follow_expected_notes() -> None:
    """Verifies each expected note gets its own place, or none if not found."""
    result = _result("services", {"a": 0.9, "b": 0.8, "c": 0.7}, ["c", "x", "a"])

    assert result.places == [3, None, 1]


def test_commit_of_a_clean_repository(repo: Path) -> None:
    """Verifies saved results do not count as changed code."""
    (repo / "eval" / "results").mkdir(parents=True)
    (repo / "eval" / "results" / "old.json").write_text("{}")

    assert not current_commit(repo).endswith("-dirty")


@pytest.mark.parametrize("name", ["code.py", "new.py"])
def test_commit_with_uncommitted_code_is_marked(repo: Path, name: str) -> None:
    """Verifies both edited and new files mark the commit as not exact."""
    (repo / name).write_text("limit = 10")

    assert current_commit(repo).endswith("-dirty")


def test_total_usage() -> None:
    """Verifies token counts are kept per model."""
    counts = UsageMetadata(input_tokens=100, output_tokens=20, total_tokens=120)

    assert total_usage({"claude": counts}) == [
        TokenUsage(model="claude", input_tokens=100, output_tokens=20)
    ]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.9, 1.0], "95% (90-100)"),
        ([0.95, 0.95], "95%"),
        ([0.951, 0.954], "95%"),
        ([None, 0.5], "50%"),
        ([None, None], "-"),
    ],
)
def test_share_of_runs(values: list[float | None], expected: str) -> None:
    """Verifies the range is shown only when the runs differ."""
    assert share_of_runs(values) == expected
