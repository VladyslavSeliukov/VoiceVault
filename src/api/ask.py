from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.sse import EventSourceResponse, ServerSentEvent

from api.dependencies import get_agent_graph, require_api_key, track_request
from api.schemas import AskRequest
from core.exceptions import AgentBusyError
from modules.agent.runs import thread_lock
from modules.agent.schemas import StreamEvent
from modules.agent.stream import answer_in_background
from modules.ai.agent.graph import AgentGraph

router = APIRouter(
    prefix="/api",
    tags=["agent"],
    dependencies=[Depends(require_api_key), Depends(track_request)],
)

# The lock is released a moment after the client has read the last event. Without
# this wait its next question could be refused although nothing is running.
LOCK_WAIT_SECONDS = 1

ASK_DESCRIPTION = """
Answers with a stream of Server-Sent Events. `data` is always JSON.

| event | data | meaning |
|---|---|---|
| `tool` | `{"tool": "search_notes", "args": {"query": "..."}}` | a tool starts |
| `token` | `{"text": "..."}` | the next piece of text |
| `done` | `{"answer": "...", "sources": ["Note.md"]}` | the whole answer; the end |
| `error` | `{"error_type": "timeout"}` | no answer; the end |

`error_type` is one of `loop`, `timeout`, `model_unavailable`, `internal`, `critical`.
A line `: ping` comes every 15 seconds of silence and means nothing.
"""


def _thread_id(session_id: str) -> str:
    """Build the conversation ID of a dialog over HTTP.

    Args:
        session_id: Name of the dialog chosen by the client.

    Returns:
        An ID that no Telegram dialog can have: those start with a number.
    """
    return f"api:{session_id}"


async def open_answer(
    request: AskRequest, graph: Annotated[AgentGraph, Depends(get_agent_graph)]
) -> AsyncGenerator[AsyncIterator[StreamEvent], None]:
    """Lock the dialog, give the route its events and clean up after the response.

    This is a dependency and not a part of the route for two reasons. It runs
    before the response starts, so a busy dialog is still an ordinary 409. And when
    the client leaves, FastAPI cancels the route, where any further await fails at
    once, but not the end of its dependencies: here the agent can be stopped and
    the lock released, in this order.

    Args:
        request: The body of the request.
        graph: The agent graph.

    Yields:
        The events of the run, which has already started.

    Raises:
        HTTPException: If the previous question of the dialog is still running.
    """
    thread_id = _thread_id(request.session_id)
    try:
        async with (
            thread_lock(thread_id, wait_seconds=LOCK_WAIT_SECONDS),
            answer_in_background(graph, thread_id, request.question) as events,
        ):
            yield events
    except AgentBusyError as e:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "The previous question of this session is still being answered.",
        ) from e


@router.post(
    "/ask",
    response_class=EventSourceResponse,
    description=ASK_DESCRIPTION,
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "No key, or a wrong one"},
        status.HTTP_409_CONFLICT: {
            "description": "The previous question of the session is still running"
        },
    },
)
async def ask(
    events: Annotated[AsyncIterator[StreamEvent], Depends(open_answer)],
) -> AsyncIterable[ServerSentEvent]:
    """Send the events of the run to the client as they appear.

    Args:
        events: The events, already bound to the question.

    Yields:
        The same events in the SSE format.
    """
    async for event in events:
        yield ServerSentEvent(event=event.name, data=event)
