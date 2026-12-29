from functools import partial

import pytest
from langchain_core.tools import BaseTool

from eval.answers.collect import Ask, ask_agent, ask_rag, rag_model
from eval.answers.evaluate import evaluate
from eval.answers.schemas import System
from eval.answers.scores import format_scores
from eval.dataset.loader import load_dataset
from eval.dataset.schemas import EvalCase
from eval.experiments.prompts import AGENT_PROMPTS
from eval.harness.environment import DATASET, VAULT
from modules.ai.agent.graph import build_agent_graph
from modules.ai.llm.prompts import PROMPT_VERSION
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
    prompt = request.config.getoption("--prompt") or PROMPT_VERSION
    graph = build_agent_graph(
        get_chat_model("agent"), agent_tools, system_prompt=AGENT_PROMPTS[prompt]
    )
    answer_model = rag_model()
    dataset = load_dataset(DATASET, VAULT)
    answers_file = request.config.getoption("--answers")
    if groups := request.config.getoption("--group"):
        cases = [case for case in dataset.cases if case.group in groups]
    else:
        # Saved answers may be to any question.
        cases = (dataset if answers_file else dataset.without_group("third")).cases

    if kinds := request.config.getoption("--kind"):
        cases = [case for case in cases if case.kind in kinds]
    systems: dict[System, Ask[EvalCase]] = {
        "rag": lambda case: ask_rag(case.question, answer_model),
        "agent": partial(ask_agent, graph, prompt_version=prompt),
    }
    if chosen := request.config.getoption("--system"):
        systems = {name: ask for name, ask in systems.items() if name in chosen}

    report, path = await evaluate(
        cases,
        systems,
        label=label,
        answers_file=answers_file,
        prompt_version=prompt,
    )

    with capsys.disabled():
        print(f"\n\n{format_scores(report.metrics)}\n\n{report.usage}\nSaved to {path}")
