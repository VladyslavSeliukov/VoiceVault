import pytest

from eval.answers.collect import ask_agent, ask_rag
from eval.answers.evaluate import evaluate
from eval.answers.scores import format_scores
from eval.dataset.loader import load_dataset
from eval.harness.environment import DATASET, VAULT
from modules.agent.runtime import AGENT_TOOLS
from modules.ai.agent.graph import build_agent_graph
from modules.ai.providers import get_chat_model

pytestmark = pytest.mark.eval


async def test_answers(
    request: pytest.FixtureRequest, label: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Judges the answers of both systems, prints the metrics and saves them.

    Collecting the answers takes hours, judging them minutes. With `--answers`
    saved answers are judged again, for example after a change of the judge's
    prompt. Low metrics do not fail the test: this is a measurement.
    """
    graph = build_agent_graph(get_chat_model("agent"), AGENT_TOOLS)

    report, path = await evaluate(
        load_dataset(DATASET, VAULT).cases,
        {
            "rag": lambda case: ask_rag(case.question),
            "agent": lambda case: ask_agent(graph, case.question),
        },
        label=label,
        answers_file=request.config.getoption("--answers"),
    )

    with capsys.disabled():
        print(f"\n\n{format_scores(report.metrics)}\n\n{report.usage}\nSaved to {path}")
