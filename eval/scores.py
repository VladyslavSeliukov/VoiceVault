from collections import defaultdict
from collections.abc import Iterable, Sequence
from statistics import fmean, median
from typing import get_args

from langchain_core.language_models import BaseChatModel
from langchain_core.messages.ai import UsageMetadata

from core.logger import logger
from eval.judge import judge_correctness, judge_faithfulness
from eval.schemas import (
    AnswerMetrics,
    AnswerScore,
    CaseKind,
    CorrectnessVerdict,
    EvalCase,
    EvalDataset,
    System,
    SystemAnswer,
    TokenUsage,
)

# What a correct answer states when the notes do not hold the answer. Judged
# like any other fact, so these questions need no metric of their own.
NO_ANSWER_FACT = "The answer says that the notes do not contain this information"


async def _judge_answer(
    model: BaseChatModel, case: EvalCase, answer: SystemAnswer
) -> AnswerScore:
    """Judge one answer.

    Args:
        model: The judge.
        case: The question.
        answer: What a system replied to it.

    Returns:
        Both verdicts. A failure is not sent to the judge: it covers no facts.
    """
    facts = case.reference_facts or [NO_ANSWER_FACT]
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
    model: BaseChatModel, dataset: EvalDataset, answers: Sequence[SystemAnswer]
) -> list[AnswerScore]:
    """Judge every answer.

    Args:
        model: The judge, from get_chat_model("judge").
        dataset: The question set the answers were given to.
        answers: What the systems replied.

    Returns:
        One score per answer, in the same order.
    """
    cases = {case.id: case for case in dataset.cases}
    scores = []
    for number, answer in enumerate(answers, start=1):
        scores.append(await _judge_answer(model, cases[answer.case_id], answer))
        logger.info(f"[eval] Judged {number}/{len(answers)}")
    return scores


def _coverage(verdict: CorrectnessVerdict) -> float:
    """Return the share of expected facts the answer contains."""
    covered, missing = len(verdict.covered_facts), len(verdict.missing_facts)
    return covered / (covered + missing)


def measure_answers(
    dataset: EvalDataset,
    answers: Sequence[SystemAnswer],
    scores: Sequence[AnswerScore],
) -> list[AnswerMetrics]:
    """Average the scores per kind of question, system and run.

    Kinds are kept apart, because an average over all of them would mostly show
    how many questions of each kind the dataset has.

    Args:
        dataset: The question set.
        answers: What the systems replied.
        scores: The judge's opinion of each answer, in the same order.

    Returns:
        One row per combination, in the order a table shows them.
    """
    kinds = {case.id: case.kind for case in dataset.cases}
    groups: dict[tuple[CaseKind, System, int], list[tuple[SystemAnswer, AnswerScore]]]
    groups = defaultdict(list)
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
    kind_order, system_order = get_args(CaseKind), get_args(System)
    return sorted(
        metrics,
        key=lambda m: (kind_order.index(m.kind), system_order.index(m.system), m.run),
    )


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


def _with_spread(values: Iterable[float | None]) -> str:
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


def format_scores(metrics: Sequence[AnswerMetrics]) -> str:
    """Lay the metrics out as a plain text table, averaged over the runs.

    Args:
        metrics: Rows of measure_answers.

    Returns:
        The table: one line per kind of question and system. 'failed' counts the
        failures of all runs together.
    """
    rows: dict[tuple[CaseKind, System], list[AnswerMetrics]] = defaultdict(list)
    for row in metrics:
        rows[row.kind, row.system].append(row)

    lines = [
        f"{'questions':<18}{'system':<8}{'faithful':>16}{'facts':>16}"
        f"{'failed':>8}{'seconds':>9}"
    ]
    for (kind, system), runs in rows.items():
        name = f"{kind} ({runs[0].questions})"
        faithful = _with_spread(run.faithfulness for run in runs)
        facts = _with_spread(run.coverage for run in runs)
        failed = sum(run.failed for run in runs)
        seconds = fmean(run.seconds for run in runs)
        lines.append(
            f"{name:<18}{system:<8}{faithful:>16}{facts:>16}{failed:>8}{seconds:>9.0f}"
        )
    return "\n".join(lines)
