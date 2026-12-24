import subprocess
from pathlib import Path

import pytest

from core.config import settings
from eval.report import build_report, current_commit, format_table, save_report
from eval.schemas import FoundNote, RetrievalReport, RetrievalResult


def _result(case_id: str, retrieved: list[str], expected: list[str]) -> RetrievalResult:
    """Return the search result of one question."""
    found = [FoundNote(filepath=name, score=0.5) for name in retrieved]
    return RetrievalResult(case_id=case_id, expected_notes=expected, found=found)


def _git(repo: Path, *args: str) -> None:
    """Run git in a test repository."""
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def report() -> RetrievalReport:
    """Report on three questions, one of them also run with filters.

    Returns:
        The report.
    """
    results = [
        _result("brakes", ["Brakes.md", "Tires.md"], ["Brakes.md"]),
        _result("service", ["April.md", "September.md"], ["September.md"]),
        _result("dog", ["Tires.md"], []),
    ]
    filtered = [_result("service", ["September.md"], ["September.md"])]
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
    everything, without, with_filters = report.variants

    assert (everything.metrics.questions, everything.metrics.hit_at_1) == (2, 0.5)
    assert (without.metrics.questions, without.metrics.hit_at_1) == (1, 0)
    assert (with_filters.metrics.questions, with_filters.metrics.hit_at_1) == (1, 1)


def test_report_records_what_was_measured(report: RetrievalReport) -> None:
    """Verifies the settings needed to repeat the run are stored."""
    assert report.embedding_model == settings.EMBEDDING_MODEL
    assert report.limit == 5
    assert report.commit
    assert [variant.score_threshold for variant in report.variants] == [None] * 3


def test_format_table(report: RetrievalReport) -> None:
    """Verifies the table lines up and shows shares as percentages."""
    assert format_table(report.variants).splitlines() == [
        "variant                     questions   hit@1   hit@3   hit@5    MRR",
        "all questions                       2     50%    100%    100%   0.75",
        "filterable, no filters              1      0%    100%    100%   0.50",
        "filterable, with filters            1    100%    100%    100%   1.00",
    ]


def test_save_report(report: RetrievalReport, tmp_path: Path) -> None:
    """Verifies the file is named by date and can be read back."""
    path = save_report(report, tmp_path / "results")

    text = path.read_text(encoding="utf-8")
    assert path.name == f"{report.created_at:%Y-%m-%d}_retrieval.json"
    assert RetrievalReport.model_validate_json(text) == report


def test_places_follow_expected_notes() -> None:
    """Verifies each expected note gets its own place, or none if not found."""
    result = _result("services", ["a", "b", "c"], ["c", "x", "a"])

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
