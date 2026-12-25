from collections.abc import Sequence
from datetime import datetime

from core.config import settings
from eval.harness.environment import EVAL_DIR
from eval.harness.report import current_commit
from eval.retrieval.schemas import RetrievalReport, RetrievalResult, RetrievalVariant
from eval.retrieval.search import SEARCH_LIMIT, apply_threshold, measure

THRESHOLDS = (0.3, 0.5, 0.7)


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
