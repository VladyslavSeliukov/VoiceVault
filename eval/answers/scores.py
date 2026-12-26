from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, median
from typing import get_args

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.language_models import BaseChatModel

from core.logger import logger
from eval.answers.judge import judge_correctness, judge_faithfulness
from eval.answers.schemas import (
    AnswerMetrics,
    AnswerScore,
    CorrectnessVerdict,
    Question,
    ScoresReport,
    System,
    SystemAnswer,
)
from eval.dataset.schemas import CaseKind, DialogKind
from eval.harness.progress import save_progress
from eval.harness.report import add_usage, share_of_runs

# What a correct answer states when the notes do not hold the answer. Judged
# like any other fact, so these questions need no metric of their own.
NO_ANSWER_FACT = "The answer says that the notes do not contain this information"


async def _judge_answer(
    model: BaseChatModel, case: Question, answer: SystemAnswer
) -> AnswerScore:
    """Judge one answer.

    Args:
        model: The judge.
        case: The question or the dialog.
        answer: What a system replied to it.

    Returns:
        Both verdicts. A failure is not sent to the judge: it covers no facts.
    """
    facts = list(case.reference_facts) or [NO_ANSWER_FACT]
    if not answer.text:
        faithfulness = None
        correctness = CorrectnessVerdict(covered_facts=[], missing_facts=facts)
    else:
        faithfulness = await judge_faithfulness(
            model, question=case.question, answer=answer.text, notes=answer.notes
        )
        correctness = await judge_correctness(
            model, question=case.question, answer=answer.text, facts=facts
        )
    return AnswerScore(
        run=answer.run,
        system=answer.system,
        case_id=case.id,
        faithfulness=faithfulness,
        correctness=correctness,
    )


async def judge_answers(
    model: BaseChatModel,
    cases: Sequence[Question],
    answers: Sequence[SystemAnswer],
    report: ScoresReport,
    progress: Path,
) -> None:
    """Judge every answer and add the verdicts to the report.

    Answers the report already has verdicts for are skipped, and every new
    verdict is saved at once, so a stopped run can be continued.

    Args:
        model: The judge, from get_chat_model("judge").
        cases: The questions or the dialogs the answers were given to.
        answers: What the systems replied.
        report: Report to fill; its scores stay in the order of the answers.
        progress: File to keep the unfinished report in.
    """
    by_id = {case.id: case for case in cases}
    spent = report.usage
    with get_usage_metadata_callback() as usage:
        for answer in answers[len(report.scores) :]:
            score = await _judge_answer(model, by_id[answer.case_id], answer)
            report.scores.append(score)
            report.usage = add_usage(spent, usage.usage_metadata)
            save_progress(progress, report)
            logger.info(f"[eval] Judged {len(report.scores)}/{len(answers)}")


def _coverage(verdict: CorrectnessVerdict) -> float:
    """Return the share of expected facts the answer contains."""
    covered, missing = len(verdict.covered_facts), len(verdict.missing_facts)
    return covered / (covered + missing)


def measure_answers(
    cases: Sequence[Question],
    answers: Sequence[SystemAnswer],
    scores: Sequence[AnswerScore],
) -> list[AnswerMetrics]:
    """Average the scores per kind of question, system and run.

    Kinds are kept apart, because an average over all of them would mostly show
    how many questions of each kind the dataset has.

    Args:
        cases: The questions or the dialogs.
        answers: What the systems replied.
        scores: The judge's opinion of each answer, in the same order.

    Returns:
        One row per combination, in the order a table shows them.
    """
    kinds = {case.id: case.kind for case in cases}
    groups: dict[
        tuple[CaseKind | DialogKind, System, int],
        list[tuple[SystemAnswer, AnswerScore]],
    ] = defaultdict(list)
    for answer, score in zip(answers, scores, strict=True):
        groups[kinds[answer.case_id], answer.system, answer.run].append((answer, score))

    metrics = []
    for (kind, system, run), pairs in groups.items():
        supported = [s.faithfulness.score for _, s in pairs if s.faithfulness]
        metrics.append(
            AnswerMetrics(
                kind=kind,
                system=system,
                run=run,
                questions=len(pairs),
                failed=sum(score.faithfulness is None for _, score in pairs),
                faithfulness=fmean(supported) if supported else None,
                coverage=fmean(_coverage(score.correctness) for _, score in pairs),
                seconds=median(answer.seconds for answer, _ in pairs),
            )
        )
    kind_order = [*get_args(CaseKind), *get_args(DialogKind)]
    system_order = get_args(System)
    return sorted(
        metrics,
        key=lambda m: (kind_order.index(m.kind), system_order.index(m.system), m.run),
    )


def format_scores(metrics: Sequence[AnswerMetrics]) -> str:
    """Lay the metrics out as a plain text table, averaged over the runs.

    Args:
        metrics: Rows of measure_answers.

    Returns:
        The table: one line per kind of question and system. 'failed' counts the
        failures of all runs together.
    """
    rows: dict[tuple[CaseKind | DialogKind, System], list[AnswerMetrics]]
    rows = defaultdict(list)
    for row in metrics:
        rows[row.kind, row.system].append(row)

    lines = [
        f"{'questions':<18}{'system':<12}{'faithful':>14}{'facts':>14}"
        f"{'failed':>8}{'seconds':>9}"
    ]
    for (kind, system), runs in rows.items():
        name = f"{kind} ({runs[0].questions})"
        faithful = share_of_runs(run.faithfulness for run in runs)
        facts = share_of_runs(run.coverage for run in runs)
        failed = sum(run.failed for run in runs)
        seconds = fmean(run.seconds for run in runs)
        lines.append(
            f"{name:<18}{system:<12}{faithful:>14}{facts:>14}{failed:>8}{seconds:>9.0f}"
        )
    return "\n".join(lines)
