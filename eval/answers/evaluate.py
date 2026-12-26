from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

from core.config import settings
from eval.answers.collect import Ask, collect_answers
from eval.answers.schemas import AnswersReport, Question, ScoresReport, System
from eval.answers.scores import judge_answers, measure_answers
from eval.harness.environment import EVAL_DIR, RESULTS
from eval.harness.progress import progress_file, resume
from eval.harness.report import current_commit, save_report
from modules.ai.providers import get_chat_model


async def _judge[Q: Question](
    cases: Sequence[Q], answers_file: Path, commit: str, prefix: str, label: str
) -> tuple[ScoresReport, Path]:
    """Judge saved answers and save the verdicts with the metrics.

    Args:
        cases: The questions or the dialogs.
        answers_file: File with the answers.
        commit: Version of the code.
        prefix: Start of the name of the file.
        label: Mark for the end of the name of the file.

    Returns:
        The verdicts with the metrics, and the file they are saved in.
    """
    saved = answers_file.read_text(encoding="utf-8")
    answers = AnswersReport.model_validate_json(saved).answers
    judged = progress_file(f"{prefix}scores", label)
    by_claude = settings.JUDGE_PROVIDER == "anthropic"
    report = resume(
        judged,
        ScoresReport(
            created_at=datetime.now().astimezone(),
            commit=commit,
            answers_file=answers_file.name,
            judge_model=settings.ANTHROPIC_MODEL if by_claude else settings.LLM_MODEL,
            usage=[],
            metrics=[],
            scores=[],
        ),
    )
    await judge_answers(get_chat_model("judge"), cases, answers, report, judged)
    report.metrics = measure_answers(cases, answers, report.scores)
    path = save_report(report, RESULTS, f"{prefix}scores", label)
    judged.unlink(missing_ok=True)
    return report, path


async def evaluate[Q: Question](
    cases: Sequence[Q],
    systems: Mapping[System, Ask[Q]],
    *,
    prefix: str = "",
    label: str = "",
    answers_file: Path | None = None,
) -> tuple[ScoresReport, Path]:
    """Collect the answers of all systems, judge them and save both.

    Everything is saved after each step, and a stopped run continues from there.
    The unfinished answers are kept until they are judged: otherwise a run
    stopped during the judging would collect them again. Runs with different
    labels do not touch each other's files, so they can go at the same time.

    Args:
        cases: The questions or the dialogs.
        systems: Every system with the way to ask it.
        prefix: Start of the names of the files.
        label: Mark for the end of the names of the files.
        answers_file: Saved answers to judge instead of collecting new ones.

    Returns:
        The verdicts with the metrics, and the file they are saved in.
    """
    commit = current_commit(EVAL_DIR.parent)
    if answers_file is None:
        on_claude = settings.AGENT_PROVIDER == "anthropic"
        collected = progress_file(f"{prefix}answers", label)
        report = resume(
            collected,
            AnswersReport(
                created_at=datetime.now().astimezone(),
                commit=commit,
                llm_model=settings.ANTHROPIC_MODEL if on_claude else settings.LLM_MODEL,
                embedding_model=settings.EMBEDDING_MODEL,
                num_ctx=settings.LLM_NUM_CTX,
                small_to_big=settings.RAG_SMALL_TO_BIG,
                score_threshold=settings.QDRANT_SCORE_THRESHOLD,
                tools_source=settings.AGENT_TOOLS_SOURCE,
                cases=[case.id for case in cases],
                answers=[],
            ),
        )
        await collect_answers(cases, systems, report, collected)
        saved_answers = save_report(report, RESULTS, f"{prefix}answers", label)
        result = await _judge(cases, saved_answers, commit, prefix, label)
        collected.unlink()
        return result
    return await _judge(cases, answers_file, commit, prefix, label)
