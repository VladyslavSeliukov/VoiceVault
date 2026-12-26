from collections import defaultdict
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from statistics import fmean

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, ToolCall
from pydantic import ValidationError

from core.logger import logger
from eval.dataset.schemas import EvalCase, EvalDataset
from eval.harness.environment import RUNS
from eval.harness.progress import save_progress
from eval.harness.report import add_usage, share_of_runs
from eval.tools.schemas import ToolChoice, ToolMetrics, ToolsReport
from modules.ai.agent.errors import agent_errors
from modules.ai.agent.graph import AgentGraph
from modules.ai.agent.state import new_question
from modules.ai.tools.schemas import SearchNotesArgs


async def first_tool_call(graph: AgentGraph, question: str) -> ToolCall | None:
    """Let the agent make its first step without running the tool.

    Only the graph's 'agent' node runs, with the same prompt the bot uses.

    Args:
        graph: The agent graph, without a checkpointer.
        question: What the user asks.

    Returns:
        The first tool call, None if the agent answered right away.
    """
    with agent_errors():
        update = await graph.nodes["agent"].ainvoke(
            new_question(HumanMessage(question))
        )
    calls: list[ToolCall] = update["messages"][-1].tool_calls
    return calls[0] if calls else None


def _has_right_filters(case: EvalCase, call: ToolCall | None) -> bool | None:
    """Compare the filters of the first search with the expected ones.

    Args:
        case: The question; without expected filters none should be set.
        call: The agent's first tool call, if it made one.

    Returns:
        True if tags and dates are exactly as expected; False if they are not, the
        tool would reject them, or there was no search. None if the question
        needs another tool.
    """
    if case.expected_tool != "search_notes":
        return None
    if call is None or call["name"] != "search_notes":
        return False
    try:
        args = SearchNotesArgs.model_validate(call["args"])
    except ValidationError:
        return False
    found = (set(args.tags or []), args.date_from, args.date_to)
    expected = case.expected_filters
    if expected is None:
        return found == (set(), None, None)
    return found == (set(expected.tags), expected.date_from, expected.date_to)


async def choose_tools(
    dataset: EvalDataset,
    graph: AgentGraph,
    model: str,
    report: ToolsReport,
    progress: Path,
) -> None:
    """Add the first tool calls of one model for every question to the report.

    Calls the report already has are skipped, and every new one is saved at once,
    so a stopped run can be continued.

    Args:
        dataset: The question set.
        graph: The agent graph with that model.
        model: Name of the model for the report.
        report: Report to fill.
        progress: File to keep the unfinished report in.
    """
    made = {(choice.run, choice.model, choice.case_id) for choice in report.choices}
    spent = report.usage
    with get_usage_metadata_callback() as usage:
        for run, case in product(range(1, RUNS + 1), dataset.cases):
            if (run, model, case.id) in made:
                continue
            call = await first_tool_call(graph, case.question)
            tool = call["name"] if call else None
            logger.info(f"[eval] Run {run}, {model}, {case.id}: {tool}")
            report.choices.append(
                ToolChoice(
                    run=run,
                    model=model,
                    case_id=case.id,
                    tool=tool,
                    arguments=call["args"] if call else {},
                    right_tool=tool == case.expected_tool,
                    right_filters=_has_right_filters(case, call),
                )
            )
            report.usage = add_usage(spent, usage.usage_metadata)
            save_progress(progress, report)


def measure_tools(
    dataset: EvalDataset, choices: Sequence[ToolChoice]
) -> list[ToolMetrics]:
    """Average the choices per model and run.

    Args:
        dataset: The question set.
        choices: Choices of all models and runs.

    Returns:
        One row per model and run, in the order they were made.
    """
    with_filters = {case.id for case in dataset.cases if case.expected_filters}
    groups: dict[tuple[str, int], list[ToolChoice]] = defaultdict(list)
    for choice in choices:
        groups[choice.model, choice.run].append(choice)

    metrics = []
    for (model, run), group in groups.items():
        needed: list[bool] = []
        unneeded: list[bool] = []
        for choice in group:
            if choice.right_filters is None:
                continue
            verdicts = needed if choice.case_id in with_filters else unneeded
            verdicts.append(choice.right_filters)
        metrics.append(
            ToolMetrics(
                model=model,
                run=run,
                tool_accuracy=fmean(choice.right_tool for choice in group),
                filters_set=fmean(needed),
                filters_not_invented=fmean(unneeded),
            )
        )
    return metrics


def format_tools(metrics: Sequence[ToolMetrics]) -> str:
    """Lay the metrics out as a plain text table, averaged over the runs.

    Args:
        metrics: Rows of measure_tools.

    Returns:
        The table, one line per model.
    """
    rows: dict[str, list[ToolMetrics]] = defaultdict(list)
    for row in metrics:
        rows[row.model].append(row)

    lines = [f"{'model':<20}{'right tool':>16}{'filters set':>16}{'none invented':>16}"]
    for model, runs in rows.items():
        tool = share_of_runs(run.tool_accuracy for run in runs)
        filters = share_of_runs(run.filters_set for run in runs)
        invented = share_of_runs(run.filters_not_invented for run in runs)
        lines.append(f"{model:<20}{tool:>16}{filters:>16}{invented:>16}")
    return "\n".join(lines)
