from functools import partial

import pytest
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver

from eval.answers.collect import rag_model
from eval.answers.evaluate import evaluate, judge_saved
from eval.answers.scores import format_scores
from eval.dataset.loader import load_dialogs
from eval.dialogs.systems import ask_agent_in_dialog, ask_last_turn, ask_with_rewriting
from eval.harness.environment import DIALOGS, VAULT
from modules.ai.agent.graph import build_agent_graph
from modules.ai.providers import get_chat_model

pytestmark = pytest.mark.eval


async def test_dialogs(
    request: pytest.FixtureRequest,
    agent_tools: list[BaseTool],
    label: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Judges the last answers of the dialogs, prints the metrics and saves them.

    Shows whether the memory of the agent is worth its price: it is compared with
    /rag as it is, and with /rag after one model call that rewrites a follow-up.
    With `--answers` saved answers are judged again.
    """
    dialogs = load_dialogs(DIALOGS, VAULT).dialogs
    if answers_file := request.config.getoption("--answers"):
        report, path = await judge_saved(
            dialogs, answers_file, prefix="dialog-", label=label
        )
    else:
        model = get_chat_model("agent")
        graph = build_agent_graph(model, agent_tools, InMemorySaver())
        report, path = await evaluate(
            dialogs,
            {
                "rag": partial(ask_last_turn, rag_model()),
                "rag_rewrite": partial(ask_with_rewriting, model, rag_model()),
                "agent": partial(ask_agent_in_dialog, graph),
            },
            prefix="dialog-",
            label=label,
        )

    with capsys.disabled():
        print(f"\n\n{format_scores(report.metrics)}\n\n{report.usage}\nSaved to {path}")
