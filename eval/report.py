import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from core.config import settings
from eval.environment import EVAL_DIR
from eval.retrieval import SEARCH_LIMIT, measure
from eval.schemas import RetrievalReport, RetrievalResult, RetrievalVariant


def _git(repo: Path, *args: str) -> str:
    """Run a git command.

    Args:
        repo: Folder to run it in.
        *args: The command, without 'git'.

    Returns:
        What it printed, without the final newline.
    """
    command = subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    )
    return command.stdout.strip()


def current_commit(repo: Path) -> str:
    """Name the version of the code in a repository.

    Saved results are ignored: a second run would otherwise always look changed.

    Args:
        repo: Root folder of the repository.

    Returns:
        Short commit hash, ending with '-dirty' if any other file differs from it.
    """
    commit = _git(repo, "rev-parse", "--short", "HEAD")
    changes = _git(repo, "status", "--porcelain", "--", ".", ":!eval/results")
    return f"{commit}-dirty" if changes else commit


def _variant(name: str, results: Sequence[RetrievalResult]) -> RetrievalVariant:
    """Measure results that were searched without a score threshold.

    Args:
        name: What was measured.
        results: Results to average.

    Returns:
        One row of the report.
    """
    return RetrievalVariant(name=name, score_threshold=None, metrics=measure(results))


def build_report(
    results: list[RetrievalResult], filtered_results: list[RetrievalResult]
) -> RetrievalReport:
    """Put a finished run together with its metrics and settings.

    Args:
        results: Every search question, without filters.
        filtered_results: The questions with expected filters, using them.

    Returns:
        The report. Filters are compared on the same questions with and without.
    """
    filterable = {result.case_id for result in filtered_results}
    unfiltered = [result for result in results if result.case_id in filterable]
    return RetrievalReport(
        created_at=datetime.now().astimezone(),
        commit=current_commit(EVAL_DIR.parent),
        embedding_model=settings.EMBEDDING_MODEL,
        limit=SEARCH_LIMIT,
        variants=[
            _variant("all questions", results),
            _variant("filterable, no filters", unfiltered),
            _variant("filterable, with filters", filtered_results),
        ],
        results=results,
        filtered_results=filtered_results,
    )


def format_table(variants: Sequence[RetrievalVariant]) -> str:
    """Lay the metrics out as a plain text table.

    Args:
        variants: Rows of the table.

    Returns:
        The table, one line per variant below the header.
    """
    header = f"{'variant':<26}{'questions':>11}"
    header += "".join(f"{name:>8}" for name in ("hit@1", "hit@3", "hit@5"))
    lines = [f"{header}{'MRR':>7}"]
    for variant in variants:
        metrics = variant.metrics
        shares = (metrics.hit_at_1, metrics.hit_at_3, metrics.hit_at_5)
        line = f"{variant.name:<26}{metrics.questions:>11}"
        line += "".join(f"{share:>8.0%}" for share in shares)
        lines.append(f"{line}{metrics.mrr:>7.2f}")
    return "\n".join(lines)


def save_report(report: RetrievalReport, folder: Path) -> Path:
    """Write the report as JSON, replacing an earlier one of the same day.

    Args:
        report: Report to save.
        folder: Folder for results, created if missing.

    Returns:
        Path of the written file.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{report.created_at:%Y-%m-%d}_retrieval.json"
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
