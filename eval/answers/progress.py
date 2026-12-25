from pathlib import Path

from core.logger import logger
from eval.answers.schemas import AnswersReport


def resume(path: Path, fresh: AnswersReport) -> AnswersReport:
    """Continue an interrupted run if it was made with the same code and models.

    Answers of uncommitted code are never reused: the commit does not say what
    the code was.

    Args:
        path: File the interrupted run was saved to.
        fresh: Report of a new run, without answers.

    Returns:
        The saved report, or the new one if there is nothing to continue.
    """
    if fresh.commit.endswith("-dirty") or not path.exists():
        return fresh
    saved = AnswersReport.model_validate_json(path.read_text(encoding="utf-8"))
    what_answers_depend_on = {"commit", "llm_model", "embedding_model"}
    if saved.model_dump(include=what_answers_depend_on) != fresh.model_dump(
        include=what_answers_depend_on
    ):
        return fresh
    logger.info(f"[eval] Continuing a run with {len(saved.answers)} answers")
    return saved


def save_progress(path: Path, report: AnswersReport) -> None:
    """Save an unfinished run.

    The file is replaced in one step, so a run stopped while writing leaves the
    previous version intact.

    Args:
        path: File to save to; its folder is created if missing.
        report: Report with the answers so far.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(report.model_dump_json(), encoding="utf-8")
    unfinished.replace(path)
