from pathlib import Path

from core.logger import logger
from eval.harness.environment import PROGRESS
from eval.harness.report import named
from eval.harness.schemas import Report


def progress_file(name: str, label: str = "") -> Path:
    """Name the file an unfinished run is kept in.

    Args:
        name: What is measured.
        label: What is special about this run.

    Returns:
        Path of the file; runs with different labels get different ones.
    """
    return PROGRESS / f"{named(name, label)}.json"


def resume[R: Report](path: Path, fresh: R) -> R:
    """Continue an interrupted run if its code, models and settings are the same.

    Results of uncommitted code are never reused: the commit does not say what
    the code was.

    Args:
        path: File the interrupted run was saved to.
        fresh: Report of a new run, without results.

    Returns:
        The saved report, or the new one if there is nothing to continue.
    """
    if fresh.commit.endswith("-dirty") or not path.exists():
        return fresh
    saved = type(fresh).model_validate_json(path.read_text(encoding="utf-8"))
    not_compared = {"created_at", *fresh.RESULT_FIELDS}
    if saved.model_dump(exclude=not_compared) != fresh.model_dump(exclude=not_compared):
        return fresh
    logger.info(f"[eval] Continuing the run saved in {path.name}")
    return saved


def save_progress(path: Path, report: Report) -> None:
    """Save an unfinished run.

    The file is replaced in one step, so a run stopped while writing leaves the
    previous version intact.

    Args:
        path: File to save to; its folder is created if missing.
        report: Report with the results so far.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(report.model_dump_json(), encoding="utf-8")
    unfinished.replace(path)
