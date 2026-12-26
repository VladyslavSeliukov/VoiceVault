from datetime import datetime

import pytest
from langchain_core.callbacks import get_usage_metadata_callback

from core.config import ChatProvider, settings
from eval.dataset.loader import load_dataset
from eval.harness.environment import DATASET, EVAL_DIR, RESULTS, VAULT
from eval.harness.report import current_commit, save_report, total_usage
from eval.tools.choices import choose_tools, format_tools, measure_tools
from eval.tools.schemas import ToolChoice, ToolsReport
from modules.agent.runtime import AGENT_TOOLS
from modules.ai.agent.graph import build_agent_graph
from modules.ai.providers import get_chat_model

pytestmark = pytest.mark.eval


async def test_tools(
    monkeypatch: pytest.MonkeyPatch, label: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Compares which tool Qwen and Claude call first, and with what filters.

    Only the first step of the agent runs, so no tool is executed. Low metrics do
    not fail the test: this is a measurement.
    """
    commit = current_commit(EVAL_DIR.parent)
    dataset = load_dataset(DATASET, VAULT)
    models: dict[ChatProvider, str] = {
        "ollama": settings.LLM_MODEL,
        "anthropic": settings.ANTHROPIC_MODEL,
    }

    choices: list[ToolChoice] = []
    with get_usage_metadata_callback() as usage:
        for provider, model in models.items():
            monkeypatch.setattr(settings, "AGENT_PROVIDER", provider)
            graph = build_agent_graph(get_chat_model("agent"), AGENT_TOOLS)
            choices += await choose_tools(dataset, graph, model)

    report = ToolsReport(
        created_at=datetime.now().astimezone(),
        commit=commit,
        usage=total_usage(usage.usage_metadata),
        metrics=measure_tools(dataset, choices),
        choices=choices,
    )
    path = save_report(report, RESULTS, "tools", label)
    with capsys.disabled():
        print(f"\n\n{format_tools(report.metrics)}\n\n{report.usage}\nSaved to {path}")
