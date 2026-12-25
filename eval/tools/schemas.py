from typing import Any

from pydantic import BaseModel

from eval.harness.schemas import Report, TokenUsage


class ToolChoice(BaseModel):
    """The first tool call of the agent for one question.

    Attributes:
        run: Number of the run, from 1.
        model: Model that made the choice.
        case_id: Id of the question in the dataset.
        tool: Name of the tool, None if the agent answered without one.
        arguments: What the model passed to it.
        right_tool: Whether this is the expected tool.
        right_filters: Whether the search has exactly the expected filters, None
            if the question needs no search.
    """

    run: int
    model: str
    case_id: str
    tool: str | None
    arguments: dict[str, Any]
    right_tool: bool
    right_filters: bool | None


class ToolMetrics(BaseModel):
    """Averages of one model in one run.

    Attributes:
        model: Model that made the choices.
        run: Number of the run, from 1.
        tool_accuracy: Share of questions with the expected first tool.
        filters_set: Share of questions that name a tag or a date and got exactly
            these filters.
        filters_not_invented: Share of the other search questions that got none.
    """

    model: str
    run: int
    tool_accuracy: float
    filters_set: float
    filters_not_invented: float


class ToolsReport(Report):
    """Saved first tool calls of several models.

    Attributes:
        usage: Tokens each model used.
        metrics: Averages to compare.
        choices: Every call.
    """

    usage: list[TokenUsage]
    metrics: list[ToolMetrics]
    choices: list[ToolChoice]
