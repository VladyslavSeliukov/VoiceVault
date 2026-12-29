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
from modules.ai.llm.prompts import PROMPT_VERSION
from modules.ai.providers import get_chat_model


def new_answers_report(
    cases: Sequence[Question], commit: str, prompt_version: str = PROMPT_VERSION
) -> AnswersReport:
    """Describe a run by its settings, before there are any answers.

    Args:
        cases: The questions or the dialogs.
        commit: Version of the code.
        prompt_version: Version of the agent's prompts.

    Returns:
        The report without answers.
    """
    on_claude = settings.AGENT_PROVIDER == "anthropic"
    return AnswersReport(
        created_at=datetime.now().astimezone(),
        commit=commit,
        llm_model=settings.ANTHROPIC_MODEL if on_claude else settings.LLM_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
        num_ctx=settings.LLM_NUM_CTX,
        small_to_big=settings.RAG_SMALL_TO_BIG,
        score_threshold=settings.QDRANT_SCORE_THRESHOLD,
        tools_source=settings.AGENT_TOOLS_SOURCE,
        prompt_version=prompt_version,
        cases=[case.id for case in cases],
        answers=[],
    )


def new_scores_report(answers_file: Path, commit: str) -> ScoresReport:
    """Describe the judging of saved answers, before there are any verdicts.

    Args:
        answers_file: File with the answers.
        commit: Version of the code.

    Returns:
        The report without verdicts.
    """
    by_claude = settings.JUDGE_PROVIDER == "anthropic"
    return ScoresReport(
        created_at=datetime.now().astimezone(),
        commit=commit,
        answers_file=answers_file.name,
        judge_model=settings.ANTHROPIC_MODEL if by_claude else settings.LLM_MODEL,
        usage=[],
        metrics=[],
        scores=[],
    )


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
    report = resume(judged, new_scores_report(answers_file, commit))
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
    prompt_version: str = PROMPT_VERSION,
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
        prompt_version: Version of the prompt the agent was built with.

    Returns:
        The verdicts with the metrics, and the file they are saved in.
    """
    commit = current_commit(EVAL_DIR.parent)
    collected = progress_file(f"{prefix}answers", label)
    report = resume(collected, new_answers_report(cases, commit, prompt_version))
    await collect_answers(cases, systems, report, collected)
    answers_file = save_report(report, RESULTS, f"{prefix}answers", label)
    result = await _judge(cases, answers_file, commit, prefix, label)
    collected.unlink()
    return result


async def judge_saved(
    cases: Sequence[Question], answers_file: Path, *, prefix: str = "", label: str = ""
) -> tuple[ScoresReport, Path]:
    """Judge answers saved by an earlier run, without asking the systems again.

    Args:
        cases: The questions or the dialogs the answers were given to.
        answers_file: File with the answers.
        prefix: Start of the name of the file with the verdicts.
        label: Mark for the end of its name.

    Returns:
        The verdicts with the metrics, and the file they are saved in.
    """
    commit = current_commit(EVAL_DIR.parent)
    return await _judge(cases, answers_file, commit, prefix, label)
