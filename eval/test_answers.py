from datetime import datetime

import pytest

from core.config import settings
from eval.answers import collect_answers
from eval.dataset import load_dataset
from eval.environment import DATASET, EVAL_DIR, PROGRESS, RESULTS, VAULT
from eval.progress import resume
from eval.report import current_commit, save_report
from eval.schemas import AnswersReport
from modules.agent.runtime import AGENT_TOOLS
from modules.ai.agent.graph import build_agent_graph
from modules.ai.providers import get_chat_model

pytestmark = pytest.mark.eval


async def test_answers() -> None:
    """Asks both systems every question and saves the answers.

    A stopped run continues from the last answer when started again.
    """
    dataset = load_dataset(DATASET, VAULT)
    graph = build_agent_graph(get_chat_model("agent"), AGENT_TOOLS)

    fresh = AnswersReport(
        created_at=datetime.now().astimezone(),
        commit=current_commit(EVAL_DIR.parent),
        llm_model=settings.LLM_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
        answers=[],
    )

    report = resume(PROGRESS, fresh)
    await collect_answers(dataset, graph, report, PROGRESS)

    save_report(report, RESULTS, "answers")
    PROGRESS.unlink()
