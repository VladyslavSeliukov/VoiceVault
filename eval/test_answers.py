from datetime import datetime

import pytest

from core.config import settings
from eval.answers import collect_answers
from eval.dataset import load_dataset
from eval.environment import DATASET, EVAL_DIR, RESULTS, VAULT
from eval.report import current_commit, save_report
from eval.schemas import AnswersReport
from modules.agent.runtime import AGENT_TOOLS
from modules.ai.agent.graph import build_agent_graph
from modules.ai.providers import get_chat_model

pytestmark = pytest.mark.eval

RUNS = 2


async def test_answers() -> None:
    """Asks both systems every question and saves the answers."""
    dataset = load_dataset(DATASET, VAULT)
    graph = build_agent_graph(get_chat_model("agent"), AGENT_TOOLS)

    answers = await collect_answers(dataset, graph, RUNS)

    report = AnswersReport(
        created_at=datetime.now().astimezone(),
        commit=current_commit(EVAL_DIR.parent),
        llm_model=settings.LLM_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
        answers=answers,
    )
    save_report(report, RESULTS, "answers")
