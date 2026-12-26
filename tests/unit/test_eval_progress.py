from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from eval.answers.schemas import AnswersReport, SystemAnswer
from eval.harness.progress import resume, save_progress


def _report(**changes: Any) -> AnswersReport:
    """Build a report without answers.

    Args:
        **changes: Settings of the run to replace.

    Returns:
        The report.
    """
    settings = {"commit": "abc1234", "llm_model": "llm", "embedding_model": "emb"}
    return AnswersReport.model_validate({
        "created_at": datetime.now(UTC),
        "answers": [],
        **settings,
        **changes,
    })


@pytest.fixture
def path(tmp_path: Path) -> Path:
    """Leave an unfinished run with one answer.

    Returns:
        File it is saved in.
    """
    report = _report()
    answer = SystemAnswer(
        run=1,
        system="rag",
        case_id="brakes",
        seconds=1.5,
        text="$4,200",
        notes="",
        error=None,
    )
    report.answers.append(answer)
    path = tmp_path / "progress" / "answers.json"
    save_progress(path, report)
    return path


def test_same_run_is_continued(path: Path) -> None:
    """Verifies the saved answers come back."""
    report = resume(path, _report())

    assert [answer.text for answer in report.answers] == ["$4,200"]
    assert [file.name for file in path.parent.iterdir()] == ["answers.json"]


@pytest.mark.parametrize(
    "changes",
    [
        {"commit": "def5678"},
        {"llm_model": "new"},
        {"embedding_model": "new"},
        {"num_ctx": 4096},
        {"small_to_big": True},
        {"score_threshold": 0.4},
    ],
)
def test_changed_run_starts_over(path: Path, changes: dict[str, Any]) -> None:
    """Verifies answers of other code, models or settings are not mixed in."""
    assert resume(path, _report(**changes)).answers == []


def test_uncommitted_code_starts_over(path: Path) -> None:
    """Verifies '-dirty' runs are not continued, even with the same mark."""
    report = _report(commit="abc1234-dirty")
    save_progress(
        path, report.model_copy(update={"answers": resume(path, _report()).answers})
    )

    assert resume(path, report).answers == []


def test_nothing_to_continue(tmp_path: Path) -> None:
    """Verifies the first run starts from scratch."""
    assert resume(tmp_path / "answers.json", _report()).answers == []
