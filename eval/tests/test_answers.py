from functools import partial

import pytest
from langchain_core.tools import BaseTool

from eval.answers.collect import Ask, ask_agent, ask_rag, rag_model
from eval.answers.evaluate import evaluate, judge_saved
from eval.answers.schemas import System
from eval.answers.scores import format_scores
from eval.dataset.loader import load_dataset
from eval.dataset.schemas import EvalCase, EvalDataset
from eval.experiments.prompts import AGENT_PROMPTS
from eval.harness.environment import DATASET, VAULT
from modules.ai.agent.graph import build_agent_graph
from modules.ai.llm.prompts import PROMPT_VERSION
from modules.ai.providers import get_chat_model

pytestmark = pytest.mark.eval


def _choose_cases(config: pytest.Config, dataset: EvalDataset) -> list[EvalCase]:
    """Pick the questions named on the command line.

    Args:
        config: Pytest configuration of this run.
        dataset: All the questions.

    Returns:
        The questions of the asked groups and kinds; without options all but the third
        group.
    """
    groups = config.getoption("--group") or ["first", "second"]
    kinds = config.getoption("--kind")
    return [
        case
        for case in dataset.cases
        if case.group in groups and (not kinds or case.kind in kinds)
    ]


def _choose_systems(
    config: pytest.Config, agent_tools: list[BaseTool], prompt: str
) -> dict[System, Ask[EvalCase]]:
    """Build the systems named on the command line.

    Args:
        config: Pytest configuration of this run.
        agent_tools: Tools of the agent.
        prompt: Version of the agent's prompt.

    Returns:
        Every system with the way to ask it; both without the option.
    """
    model = get_chat_model("agent")
    graph = build_agent_graph(model, agent_tools, system_prompt=AGENT_PROMPTS[prompt])
    answer_model = rag_model()
    systems: dict[System, Ask[EvalCase]] = {
        "rag": lambda case: ask_rag(case.question, answer_model),
        "agent": partial(ask_agent, graph, prompt_version=prompt),
    }
    chosen = config.getoption("--system") or systems
    return {name: ask for name, ask in systems.items() if name in chosen}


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
    dataset = load_dataset(DATASET, VAULT)
    if answers_file := request.config.getoption("--answers"):
        report, path = await judge_saved(dataset.cases, answers_file, label=label)
    else:
        report, path = await evaluate(
            _choose_cases(request.config, dataset),
            _choose_systems(request.config, agent_tools, prompt),
            label=label,
            prompt_version=prompt,
        )

    with capsys.disabled():
        print(f"\n\n{format_scores(report.metrics)}\n\n{report.usage}\nSaved to {path}")
