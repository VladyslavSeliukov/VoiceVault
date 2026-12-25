from datetime import datetime
from pathlib import Path

import pytest
from langchain_core.callbacks import get_usage_metadata_callback

from core.config import settings
from eval.answers.collect import collect_answers
from eval.answers.progress import resume
from eval.answers.schemas import AnswersReport, ScoresReport
from eval.answers.scores import format_scores, judge_answers, measure_answers
from eval.dataset.loader import load_dataset
from eval.dataset.schemas import EvalDataset
from eval.harness.environment import DATASET, EVAL_DIR, PROGRESS, RESULTS, VAULT
from eval.harness.report import current_commit, save_report, total_usage
from modules.agent.runtime import AGENT_TOOLS
from modules.ai.agent.graph import build_agent_graph
from modules.ai.providers import get_chat_model

pytestmark = pytest.mark.eval


async def _collect(dataset: EvalDataset, label: str) -> Path:
    """Ask both systems every question, continuing a stopped run if there is one.

    Args:
        dataset: The question set.
        label: Mark for the name of the file.

    Returns:
        File with the answers.
    """
    fresh = AnswersReport(
        created_at=datetime.now().astimezone(),
        commit=current_commit(EVAL_DIR.parent),
        llm_model=settings.LLM_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
        num_ctx=settings.LLM_NUM_CTX,
        small_to_big=settings.RAG_SMALL_TO_BIG,
        answers=[],
    )
    report = resume(PROGRESS, fresh)
    graph = build_agent_graph(get_chat_model("agent"), AGENT_TOOLS)
    await collect_answers(dataset, graph, report, PROGRESS)
    path = save_report(report, RESULTS, "answers", label)
    PROGRESS.unlink()
    return path


async def test_answers(
    request: pytest.FixtureRequest, label: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Judges the answers of both systems, prints the metrics and saves them.

    Collecting the answers takes hours, judging them minutes. With `--answers`
    saved answers are judged again, for example after a change of the judge's
    prompt. Low metrics do not fail the test: this is a measurement.
    """
    commit = current_commit(EVAL_DIR.parent)
    dataset = load_dataset(DATASET, VAULT)
    path = request.config.getoption("--answers") or await _collect(dataset, label)
    answers = AnswersReport.model_validate_json(path.read_text("utf-8")).answers

    with get_usage_metadata_callback() as usage:
        scores = await judge_answers(get_chat_model("judge"), dataset, answers)

    report = ScoresReport(
        created_at=datetime.now().astimezone(),
        commit=commit,
        answers_file=path.name,
        usage=total_usage(usage.usage_metadata),
        metrics=measure_answers(dataset, answers, scores),
        scores=scores,
    )
    saved = save_report(report, RESULTS, "scores", label)
    with capsys.disabled():
        print(
            f"\n\n{format_scores(report.metrics)}\n\n{report.usage}\nSaved to {saved}"
        )
