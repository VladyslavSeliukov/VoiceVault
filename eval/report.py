import subprocess
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from statistics import fmean

from langchain_core.messages.ai import UsageMetadata

from core.config import settings
from eval.environment import EVAL_DIR
from eval.retrieval import SEARCH_LIMIT, apply_threshold, measure
from eval.schemas import (
    Report,
    RetrievalReport,
    RetrievalResult,
    RetrievalVariant,
    TokenUsage,
)

THRESHOLDS = (0.3, 0.5, 0.7)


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


def _variant(
    name: str, results: Sequence[RetrievalResult], threshold: float | None = None
) -> RetrievalVariant:
    """Measure one way to run the search.

    Args:
        name: What was measured.
        results: Results found without a threshold.
        threshold: Lowest score to keep, None to keep every note.

    Returns:
        One row of the report.
    """
    if threshold is not None:
        results = apply_threshold(results, threshold)
    unanswerable = [result for result in results if not result.expected_notes]
    return RetrievalVariant(
        name=name,
        score_threshold=threshold,
        metrics=measure(results),
        unanswerable=len(unanswerable),
        unanswerable_empty=sum(not result.found for result in unanswerable),
    )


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
            _variant("all, no threshold", results),
            *(_variant(f"all, threshold {t}", results, t) for t in THRESHOLDS),
            _variant("filterable, no filters", unfiltered),
            _variant("filterable, with filters", filtered_results),
        ],
        results=results,
        filtered_results=filtered_results,
    )


def _empty_share(variant: RetrievalVariant) -> str:
    """Show for how many unanswerable questions the search found nothing.

    Args:
        variant: Row of the report.

    Returns:
        For example '4/6', or '-' if there were no such questions.
    """
    if not variant.unanswerable:
        return "-"
    return f"{variant.unanswerable_empty}/{variant.unanswerable}"


def format_table(variants: Sequence[RetrievalVariant]) -> str:
    """Lay the metrics out as a plain text table.

    Args:
        variants: Rows of the table.

    Returns:
        The table, one line per variant below the header. 'empty' counts the
        unanswerable questions for which nothing was found: the more, the better.
    """
    header = f"{'variant':<26}{'questions':>11}"
    header += "".join(f"{name:>8}" for name in ("hit@1", "hit@3", "hit@5"))
    lines = [f"{header}{'MRR':>7}{'empty':>8}"]
    for variant in variants:
        metrics = variant.metrics
        shares = (metrics.hit_at_1, metrics.hit_at_3, metrics.hit_at_5)
        line = f"{variant.name:<26}{metrics.questions:>11}"
        line += "".join(f"{share:>8.0%}" for share in shares)
        lines.append(f"{line}{metrics.mrr:>7.2f}{_empty_share(variant):>8}")
    return "\n".join(lines)


def save_report(report: Report, folder: Path, name: str) -> Path:
    """Write a report as JSON, replacing an earlier one of the same day.

    Args:
        report: Report to save.
        folder: Folder for results, created if missing.
        name: What was measured, goes into the file name.

    Returns:
        Path of the written file.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{report.created_at:%Y-%m-%d}_{name}.json"
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def total_usage(usage: dict[str, UsageMetadata]) -> list[TokenUsage]:
    """Take the token counts out of LangChain's usage callback.

    Args:
        usage: Counts by model name.

    Returns:
        One entry per model.
    """
    return [
        TokenUsage(
            model=model,
            input_tokens=counts["input_tokens"],
            output_tokens=counts["output_tokens"],
        )
        for model, counts in usage.items()
    ]


def share_of_runs(values: Iterable[float | None]) -> str:
    """Show the average of the runs and, if they differ, their range.

    Args:
        values: One value per run, None if a run has none.

    Returns:
        For example '95% (93-97)', or '-' without values.
    """
    known = [value for value in values if value is not None]
    if not known:
        return "-"
    low, high = f"{min(known):.0%}", f"{max(known):.0%}"
    if low == high:
        return low
    return f"{fmean(known):.0%} ({low.rstrip('%')}-{high.rstrip('%')})"
