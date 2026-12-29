import asyncio
import secrets
from typing import Annotated, Any

from fastapi import Request, Security
from fastapi.security import APIKeyHeader

from core.config import settings
from modules.ai.agent.graph import AgentGraph

# Answers 401 by itself when the header is missing, and adds the "Authorize" button
# to the documentation page.
api_key_header = APIKeyHeader(name="X-API-Key")


async def get_agent_graph(request: Request) -> AgentGraph:
    """Give a request the agent graph compiled at startup.

    Args:
        request: The request; it knows the application that serves it.

    Returns:
        The graph every request shares.
    """
    graph: AgentGraph = request.app.state.agent_graph
    return graph


async def track_request(request: Request) -> None:
    """Remember a request that has something to clean up, so the shutdown can wait.

    A stopping server cancels long requests but does not wait for them, and the
    process would end before they release their locks.

    Args:
        request: The request; it knows the application that serves it.
    """
    unfinished: set[asyncio.Task[Any]] = request.app.state.unfinished_requests
    if task := asyncio.current_task():
        unfinished.add(task)
        task.add_done_callback(unfinished.discard)


async def require_api_key(key: Annotated[str, Security(api_key_header)]) -> None:
    """Let a request through only with the right key.

    compare_digest takes the same time wherever the first difference is, so the
    key cannot be guessed character by character. It compares bytes, since it
    refuses text with characters outside ASCII.

    A wrong key gets the same answer as a missing one.

    Args:
        key: The value of the X-API-Key header.
    """
    expected = settings.API_KEY
    if expected is None or not secrets.compare_digest(
        key.encode(), expected.get_secret_value().encode()
    ):
        raise api_key_header.make_not_authenticated_error()
