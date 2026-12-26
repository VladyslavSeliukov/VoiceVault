import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
from langchain_core.messages.ai import UsageMetadata

from eval.harness.report import add_usage, current_commit, save_report, share_of_runs
from eval.harness.schemas import Report, TokenUsage


def _git(repo: Path, *args: str) -> None:
    """Run git in a test repository."""
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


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


def test_save_report(tmp_path: Path) -> None:
    """Verifies the file is named by date and can be read back."""
    report = Report(created_at=datetime.now(UTC), commit="abc1234")

    path = save_report(report, tmp_path / "results", "retrieval")

    text = path.read_text(encoding="utf-8")
    assert path.name == f"{report.created_at:%Y-%m-%d}_retrieval.json"
    assert Report.model_validate_json(text) == report


def test_label_keeps_the_other_run_of_the_day(tmp_path: Path) -> None:
    """Verifies the results before and after a change can both be saved."""
    report = Report(created_at=datetime.now(UTC), commit="abc1234")

    before = save_report(report, tmp_path, "answers")
    after = save_report(report, tmp_path, "answers", "small-to-big")

    assert before.exists()
    assert after.name == f"{report.created_at:%Y-%m-%d}_answers-small-to-big.json"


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


def test_usage_is_added_per_model() -> None:
    """Verifies the tokens used before a stop are not lost or mixed up."""
    spent = [
        TokenUsage(model="qwen", input_tokens=7, output_tokens=1),
        TokenUsage(model="claude", input_tokens=5, output_tokens=2),
    ]
    counts = UsageMetadata(input_tokens=100, output_tokens=20, total_tokens=120)

    assert add_usage(spent, {"claude": counts, "haiku": counts}) == [
        TokenUsage(model="qwen", input_tokens=7, output_tokens=1),
        TokenUsage(model="claude", input_tokens=105, output_tokens=22),
        TokenUsage(model="haiku", input_tokens=100, output_tokens=20),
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
