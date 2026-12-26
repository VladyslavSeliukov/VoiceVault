from datetime import datetime

import pytest
from langchain_core.tools import BaseTool

from core.config import ChatProvider, settings
from eval.dataset.loader import load_dataset
from eval.harness.environment import DATASET, EVAL_DIR, RESULTS, VAULT
from eval.harness.progress import progress_file, resume
from eval.harness.report import current_commit, save_report
from eval.tools.choices import choose_tools, format_tools, measure_tools
from eval.tools.schemas import ToolsReport
from modules.ai.agent.graph import build_agent_graph
from modules.ai.providers import get_chat_model

pytestmark = pytest.mark.eval


async def test_tools(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    agent_tools: list[BaseTool],
    label: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Compares which tool Qwen and Claude call first, and with what filters.

    Only the first step of the agent runs, so no tool is executed. Low metrics do
    not fail the test: this is a measurement.
    """
    dataset = load_dataset(DATASET, VAULT).without_group("third")
    models: dict[ChatProvider, str] = {
        "ollama": settings.LLM_MODEL,
        "anthropic": settings.ANTHROPIC_MODEL,
    }
    if providers := request.config.getoption("--provider"):
        models = {name: model for name, model in models.items() if name in providers}
    progress = progress_file("tools", label)
    report = resume(
        progress,
        ToolsReport(
            created_at=datetime.now().astimezone(),
            commit=current_commit(EVAL_DIR.parent),
            models=list(models.values()),
            tools_source=settings.AGENT_TOOLS_SOURCE,
            usage=[],
            metrics=[],
            choices=[],
        ),
    )
    for provider, model in models.items():
        monkeypatch.setattr(settings, "AGENT_PROVIDER", provider)
        graph = build_agent_graph(get_chat_model("agent"), agent_tools)
        await choose_tools(dataset, graph, model, report, progress)

    report.metrics = measure_tools(dataset, report.choices)
    path = save_report(report, RESULTS, "tools", label)
    progress.unlink()
    with capsys.disabled():
        print(f"\n\n{format_tools(report.metrics)}\n\n{report.usage}\nSaved to {path}")
