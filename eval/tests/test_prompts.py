import asyncio
from itertools import product

import pytest
from langchain_core.tools import BaseTool

from core.config import settings
from core.tracing import langfuse_client
from eval.dataset.loader import load_dataset
from eval.experiments.compare import format_comparison, format_differences, save_runs
from eval.experiments.prompts import AGENT_PROMPTS
from eval.experiments.run import PromptRun
from eval.experiments.sync import DATASET_NAME, sync_dataset
from eval.harness.environment import DATASET, EVAL_DIR, RESULTS, RUNS, VAULT
from eval.harness.report import current_commit
from modules.ai.agent.graph import build_agent_graph
from modules.ai.providers import chat_model_name, get_chat_model

pytestmark = pytest.mark.eval


async def test_prompts(
    request: pytest.FixtureRequest,
    agent_tools: list[BaseTool],
    label: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Compares the versions of the agent's prompt as experiments in Langfuse.

    All runs go at the same time, so an outage or a slow hour of the model hits every
    version alike. That needs a model behind an API: a local one would only queue the
    questions up. With `--prompt` only that version runs. Low metrics do not fail the
    test: this is a measurement.
    """
    if not settings.LANGFUSE_ENABLED or settings.AGENT_PROVIDER == "ollama":
        pytest.skip("needs LANGFUSE_ENABLED=true and AGENT_PROVIDER=anthropic")

    cases = load_dataset(DATASET, VAULT).cases
    client = langfuse_client()
    sync_dataset(client, cases)
    dataset = client.get_dataset(DATASET_NAME)
    only = request.config.getoption("--prompt")
    prompts = {only: AGENT_PROMPTS[only]} if only else AGENT_PROMPTS
    model, judge = get_chat_model("agent"), get_chat_model("judge")
    runs = [
        PromptRun(
            graph=build_agent_graph(model, agent_tools, system_prompt=prompt),
            judge=judge,
            cases=cases,
            version=version,
            number=number,
        )
        for number, (version, prompt) in product(range(1, RUNS + 1), prompts.items())
    ]
    commit = current_commit(EVAL_DIR.parent)
    metadata = {"commit": commit, "model": chat_model_name(settings.AGENT_PROVIDER)}
    urls = await asyncio.gather(*(run.execute(dataset, metadata) for run in runs))

    paths = save_runs(cases, runs, commit=commit, folder=RESULTS, label=label)
    with capsys.disabled():
        print(f"\n\n{format_comparison(cases, runs)}")
        print(f"\nDifferences\n{format_differences(cases, runs)}")
        print("\n" + "\n".join([*(str(path) for path in paths), *map(str, urls)]))
