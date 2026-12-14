from collections.abc import Sequence
from datetime import date
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Checkpointer

from modules.ai.agent.state import AgentState
from modules.ai.llm.prompts import AGENT_SYSTEM_PROMPT

AgentGraph = CompiledStateGraph[AgentState, None, AgentState, AgentState]


def build_agent_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    checkpointer: Checkpointer = None,
) -> AgentGraph:
    """Build the agent loop: the model calls tools until it can answer.

    The model is passed in rather than created here, so tests can use a fake.

    Args:
        model: Chat model that supports tool calling.
        tools: Tools the model may call.
        checkpointer: Saves the state per thread_id; None keeps no history.

    Returns:
        The compiled graph, ready for ainvoke or astream.
    """
    bound_model = model.bind_tools(tools)

    async def agent(state: AgentState) -> dict[str, Any]:
        """Ask the model for the next step: a tool call or the final answer.

        Args:
            state: Current graph state with the conversation so far.

        Returns:
            Partial state update with the model's reply to append.
        """
        prompt = AGENT_SYSTEM_PROMPT.format(today=date.today().isoformat())
        response = await bound_model.ainvoke([
            SystemMessage(prompt),
            *state["messages"],
        ])
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition, ["tools", END])
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=checkpointer)
