from collections.abc import Awaitable, Callable, Sequence
from datetime import date
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Checkpointer, Command
from pydantic import ValidationError

from core.config import settings
from core.logger import logger
from core.metrics.definitions import AgentMetrics
from modules.ai.agent.history import current_question, fit_history, latest_searches
from modules.ai.agent.routing import route_after_grade, route_after_tools
from modules.ai.agent.schemas import GradeResult
from modules.ai.agent.state import AgentState
from modules.ai.llm.prompts import (
    AGENT_SYSTEM_PROMPT,
    GRADE_DOCUMENTS_PROMPT,
    REWRITE_HINT_PROMPT,
    REWRITE_QUERY_PROMPT,
    SEARCH_EXHAUSTED_PROMPT,
)

AgentGraph = CompiledStateGraph[AgentState, None, AgentState, AgentState]

# Errors of a grader reply that does not match GradeResult; asking again helps.
GRADE_PARSE_ERRORS = (OutputParserException, ValidationError)

# Metric label for tools the model made up. Their names are free text, and every
# new label value would create a new time series in Prometheus.
UNKNOWN_TOOL = "unknown"


def _require_grade(result: Any) -> GradeResult:
    """Turn a reply without a verdict into an error, so it is asked again.

    With tool calling a model may answer in plain text instead of calling the
    GradeResult tool; the parser then returns None instead of raising.

    Args:
        result: What the structured-output parser returned.

    Returns:
        The verdict.

    Raises:
        OutputParserException: If the reply held no verdict.
    """
    if not isinstance(result, GradeResult):
        raise OutputParserException(f"The grader returned no verdict: {result!r}")
    return result


def build_grader(model: BaseChatModel) -> Runnable[Any, GradeResult]:
    """Wrap the model into a grader that returns a GradeResult or raises.

    A reply that does not match the schema is asked again, up to
    AGENT_GRADE_ATTEMPTS calls in all. There is no pause between the calls:
    the model is not overloaded, it just answered badly.

    Args:
        model: Chat model that supports structured output.

    Returns:
        A runnable that takes the grading prompt and returns the verdict.
    """
    structured = model.with_structured_output(GradeResult) | RunnableLambda(
        _require_grade
    )
    return structured.with_retry(
        retry_if_exception_type=GRADE_PARSE_ERRORS,
        wait_exponential_jitter=False,
        stop_after_attempt=settings.AGENT_GRADE_ATTEMPTS,
    )


def _search_hint(state: AgentState) -> str | None:
    """Tell the agent what to do after a search the grader rejected.

    The fields are read with get(): a run cut off before grading existed can be
    resumed from a checkpoint that does not have them.

    Args:
        state: Graph state right before the agent's call.

    Returns:
        The hint to search with the rephrased query, or to stop searching when
        the rewrite budget is used up; None if there is nothing to add.
    """
    rewritten_query = state.get("rewritten_query")
    if rewritten_query:
        return REWRITE_HINT_PROMPT.format(query=rewritten_query)

    _, results = latest_searches(state["messages"])
    if results and not state.get("relevant", True):
        return SEARCH_EXHAUSTED_PROMPT
    return None


async def _count_tool_call(
    request: ToolCallRequest,
    execute: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
) -> ToolMessage | Command[Any]:
    """Count a tool call by tool name and run it unchanged.

    ToolNode passes every call through this wrapper, so new tools are counted
    without any code of their own. Failed calls count too.

    Args:
        request: The call the model asked for; its tool is None if the model
            made the name up.
        execute: Runs the call the way ToolNode does without a wrapper.

    Returns:
        The tool's result.
    """
    tool = request.tool.name if request.tool else UNKNOWN_TOOL
    AgentMetrics.TOOL_CALLS.labels(tool=tool).inc()
    return await execute(request)


def build_agent_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    checkpointer: Checkpointer = None,
    *,
    system_prompt: str = AGENT_SYSTEM_PROMPT,
) -> AgentGraph:
    """Build the agent loop: the model calls tools until it can answer.

    Search results are graded before the agent sees them again. If they do
    not help, the question is rephrased and searched again, at most
    AGENT_MAX_REWRITES times per question (corrective RAG).

    The model is passed in rather than created here, so tests can use a fake.
    The same model calls the tools, grades the results and rewrites queries.

    Args:
        model: Chat model that supports tool calling and structured output.
        tools: Tools the model may call.
        checkpointer: Saves the state per thread_id; None keeps no history.
        system_prompt: Instructions of the agent node, with a place for {today}. The
            eval passes other versions to compare them with the current one.

    Returns:
        The compiled graph, ready for ainvoke or astream.
    """
    bound_model = model.bind_tools(tools)
    grader = build_grader(model)

    async def agent(state: AgentState) -> dict[str, Any]:
        """Ask the model for the next step: a tool call or the final answer.

        Only the newest part of the history is sent, so a long dialog does not
        overflow the model's context window. The checkpoint keeps it all.

        After a rejected search a hint is sent as the last message of the
        prompt, where small models follow it far better than at the end of the
        system prompt: search with the rephrased query, or stop searching. It
        is not added to the history, so the checkpoint keeps the user's question
        as the last HumanMessage. The rephrased query is used once: the agent
        clears it, so a later search that also misses does not send the agent
        back to the same query.

        Args:
            state: Current graph state with the conversation so far.

        Returns:
            Partial state update with the model's reply to append.
        """
        prompt: list[BaseMessage] = [
            SystemMessage(system_prompt.format(today=date.today().isoformat())),
            *fit_history(state["messages"], settings.AGENT_HISTORY_MAX_TOKENS),
        ]
        hint = _search_hint(state)
        if hint:
            prompt.append(HumanMessage(hint))
        response = await bound_model.ainvoke(prompt)
        return {"messages": [response], "rewritten_query": None}

    async def grade_documents(state: AgentState) -> dict[str, Any]:
        """Ask the model whether the latest search found notes that help.

        The grader sees the search query besides the question, because a
        follow-up like "and when?" means nothing on its own. If it keeps
        replying off-schema, the results count as relevant and the agent goes
        on as it would without grading.

        Args:
            state: Graph state right after a search.

        Returns:
            Partial state update with the verdict and its reason.
        """
        queries, results = latest_searches(state["messages"])
        prompt = GRADE_DOCUMENTS_PROMPT.format(
            question=current_question(state["messages"]),
            query="; ".join(queries),
            results="\n\n".join(result.text for result in results),
        )
        try:
            grade = await grader.ainvoke([HumanMessage(prompt)])
        except GRADE_PARSE_ERRORS as error:
            logger.warning(
                f"[agent] Grader failed {settings.AGENT_GRADE_ATTEMPTS} times, "
                f"keeping the results: {error}"
            )
            grade = GradeResult(relevant=True, reason="The grader gave no verdict.")
        logger.info(f"[agent] Grade: relevant={grade.relevant} ({grade.reason})")
        return {"relevant": grade.relevant, "grade_reason": grade.reason}

    async def rewrite_query(state: AgentState) -> dict[str, Any]:
        """Ask the model for a new search query and count the rewrite.

        Args:
            state: Graph state after the grader rejected the results.

        Returns:
            Partial state update with the new query and the rewrite counter.
        """
        queries, _ = latest_searches(state["messages"])
        question = current_question(state["messages"])
        prompt = REWRITE_QUERY_PROMPT.format(
            question=question,
            query="; ".join(queries),
            reason=state["grade_reason"],
        )
        response = await model.ainvoke([HumanMessage(prompt)])
        rewritten = response.text.strip().strip('"') or question
        rewrites = state["rewrites"] + 1
        AgentMetrics.QUERY_REWRITES.inc()
        logger.info(
            f"[agent] Rewrite {rewrites}/{settings.AGENT_MAX_REWRITES}: {rewritten!r}"
        )
        return {"rewritten_query": rewritten, "rewrites": rewrites}

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools, awrap_tool_call=_count_tool_call))
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("rewrite_query", rewrite_query)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition, ["tools", END])
    builder.add_conditional_edges(
        "tools", route_after_tools, ["grade_documents", "agent"]
    )
    builder.add_conditional_edges(
        "grade_documents", route_after_grade, ["agent", "rewrite_query"]
    )
    builder.add_edge("rewrite_query", "agent")

    return builder.compile(checkpointer=checkpointer)
