from fastapi import Request

from modules.ai.agent.graph import AgentGraph


async def get_agent_graph(request: Request) -> AgentGraph:
    """Give a request the agent graph compiled at startup.

    Args:
        request: The request; it knows the application that serves it.

    Returns:
        The graph every request shares.
    """
    graph: AgentGraph = request.app.state.agent_graph
    return graph
