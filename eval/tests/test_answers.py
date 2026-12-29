from functools import partial

import pytest
from langchain_core.tools import BaseTool

from eval.answers.collect import ask_agent, ask_rag, rag_model
from eval.answers.evaluate import evaluate
from eval.answers.scores import format_scores
from eval.dataset.loader import load_dataset
from eval.harness.environment import DATASET, VAULT
from modules.ai.agent.graph import build_agent_graph
from modules.ai.providers import get_chat_model

pytestmark = pytest.mark.eval


async def test_answers(
    request: pytest.FixtureRequest,
    agent_tools: list[BaseTool],
    label: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Judges the answers of both systems, prints the metrics and saves them.

    Collecting the answers takes hours, judging them minutes. With `--answers`
    saved answers are judged again, for example after a change of the judge's
    prompt. Low metrics do not fail the test: this is a measurement.

    The third group is left out unless asked for with `--group third`: it is hard on
    purpose and would distort the averages.
    """
    graph = build_agent_graph(get_chat_model("agent"), agent_tools)
    answer_model = rag_model()
    dataset = load_dataset(DATASET, VAULT)
    answers_file = request.config.getoption("--answers")
    if groups := request.config.getoption("--group"):
        cases = [case for case in dataset.cases if case.group in groups]
    else:
        # Saved answers may be to any question.
        cases = (dataset if answers_file else dataset.without_group("third")).cases

    report, path = await evaluate(
        cases,
        {
            "rag": lambda case: ask_rag(case.question, answer_model),
            "agent": partial(ask_agent, graph),
        },
        label=label,
        answers_file=answers_file,
    )

    with capsys.disabled():
        print(f"\n\n{format_scores(report.metrics)}\n\n{report.usage}\nSaved to {path}")
