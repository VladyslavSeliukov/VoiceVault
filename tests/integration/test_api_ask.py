import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import pytest
import pytest_asyncio
from fastmcp.utilities.http import find_available_port
from httpx import AsyncClient, Response
from langchain_core.messages import AIMessage
from redis.asyncio.lock import Lock

from api.main import create_app
from core.config import settings
from core.redis import RedisKeys, redis_client
from tests.helpers import serve
from tests.unit.test_agent_graph import _grade, _search
from tests.unit.test_agent_stream import StreamingChatModel, search


@pytest.fixture
def model(mocker: Any) -> StreamingChatModel:
    """Script the model and the search; the server, Postgres and Redis are real.

    Returns:
        The model, for a test to fill with replies.
    """
    model = StreamingChatModel(replies=[])
    mocker.patch("modules.agent.runtime.get_chat_model", return_value=model)
    mocker.patch("modules.agent.runtime.load_agent_tools", return_value=[search])
    mocker.patch("api.main.start_metrics_server")
    return model


@pytest_asyncio.fixture
async def client(model: StreamingChatModel) -> AsyncGenerator[AsyncClient, None]:
    """Start the API on a real port, since only a real connection can break.

    Yields:
        A client that knows the key.
    """
    assert settings.API_KEY is not None
    port = find_available_port()
    async with (
        serve(create_app(), port),
        AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            headers={"X-API-Key": settings.API_KEY.get_secret_value()},
        ) as client,
    ):
        yield client


def _body(session_id: str, question: str = "Who?") -> dict[str, str]:
    """Build the body of a request.

    Args:
        session_id: Name of the dialog; each test has its own.
        question: The question.

    Returns:
        The body.
    """
    return {"session_id": session_id, "question": question}


async def _is_locked(session_id: str) -> bool:
    """Check whether a question of the dialog is running.

    Args:
        session_id: Name of the dialog.

    Returns:
        True if the lock is taken.
    """
    key = RedisKeys.agent_thread_lock(f"api:{session_id}")
    return bool(await redis_client.exists(key))


async def _wait_until_unlocked(session_id: str) -> None:
    """Wait until the server has cleaned up after a client that left.

    Args:
        session_id: Name of the dialog.
    """
    async with asyncio.timeout(5):
        while await _is_locked(session_id):
            await asyncio.sleep(0.02)


async def test_answer_arrives_as_server_sent_events(
    client: AsyncClient, model: StreamingChatModel
) -> None:
    """Verifies the exact text a client reads, and the headers a proxy needs."""
    model.replies = [_search("brakes"), _grade(relevant=True), AIMessage("It was\nRon")]

    async with client.stream("POST", "/api/ask", json=_body("format")) as response:
        text = (await response.aread()).decode()

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    assert text == (
        'event: tool\ndata: {"tool":"search_notes","args":{"query":"brakes"}}\n\n'
        'event: token\ndata: {"text":"It "}\n\n'
        'event: token\ndata: {"text":"was "}\n\n'
        'event: token\ndata: {"text":"Ron "}\n\n'
        'event: done\ndata: {"answer":"It was Ron ","sources":["Brakes.md"]}\n\n'
    )
    await _wait_until_unlocked("format")


async def test_events_arrive_before_the_answer_is_finished(
    client: AsyncClient, model: StreamingChatModel
) -> None:
    """Verifies nothing on the way collects the answer and sends it at the end."""
    model.replies, model.hang_after = [AIMessage("one two three")], 1

    async with client.stream("POST", "/api/ask", json=_body("early")) as response:
        lines = response.aiter_lines()
        assert [await anext(lines), await anext(lines)] == [
            "event: token",
            'data: {"text":"one "}',
        ]
        assert not model.stopped


async def test_next_question_right_after_the_last_event_is_accepted(
    client: AsyncClient, model: StreamingChatModel, mocker: Any
) -> None:
    """Verifies a quick client is not refused while the server is cleaning up.

    The clean-up is slowed down, so that the question always comes before its end.
    """
    release = Lock.release

    async def slow_release(lock: Any) -> None:
        """Release the lock after a pause.

        Args:
            lock: The lock.
        """
        await asyncio.sleep(0.2)
        await release(lock)

    mocker.patch.object(Lock, "release", slow_release)
    model.replies = [AIMessage("a1"), AIMessage("a2")]

    await client.post("/api/ask", json=_body("quick"))
    assert await _is_locked("quick")
    response = await client.post("/api/ask", json=_body("quick"))

    assert response.status_code == 200


@pytest.mark.parametrize(
    ("session_id", "reply"),
    [("leave-text", AIMessage("one two three")), ("leave-tool", _search("x"))],
)
async def test_client_that_leaves_stops_the_agent_and_frees_the_session(
    client: AsyncClient,
    model: StreamingChatModel,
    session_id: str,
    reply: AIMessage,
) -> None:
    """Verifies the server is ready for the next question right after a break.

    Args:
        client: Client of the running API.
        model: The scripted model.
        session_id: Name of the dialog.
        reply: What the model was saying when the client left.
    """
    model.replies, model.hang_after = [reply, AIMessage("one two three")], 1

    async with client.stream("POST", "/api/ask", json=_body(session_id)) as response:
        lines = response.aiter_lines()
        await anext(lines)
        assert await _is_locked(session_id)
    await _wait_until_unlocked(session_id)

    # LangGraph names the task of a node after the node.
    running = {task.get_name() for task in asyncio.all_tasks()}
    assert running.isdisjoint({"agent", "tools", "grade_documents"})
    model.replies, model.hang_after = [AIMessage("again")], None
    answer = await client.post("/api/ask", json=_body(session_id, "And now?"))
    assert 'event: done\ndata: {"answer":"again ","sources":[]}' in answer.text
    assert [m.text for m in model.seen[-1][1:]] == ["And now?"]


async def test_stopped_server_does_not_leave_the_session_locked(
    model: StreamingChatModel,
) -> None:
    """Verifies a restart in the middle of an answer cleans up like a break does.

    The lock is checked at once: a real process ends here and would clean up nothing
    later.
    """
    assert settings.API_KEY is not None
    model.replies, model.hang_after = [AIMessage("one two three")], 1
    headers = {"X-API-Key": settings.API_KEY.get_secret_value()}
    url = f"http://127.0.0.1:{(port := find_available_port())}/api/ask"

    async with AsyncClient(headers=headers) as client:
        async with serve(create_app(), port, grace_seconds=1):
            request = client.build_request("POST", url, json=_body("restart"))
            response = await client.send(request, stream=True)
            assert await _is_locked("restart")
        await response.aclose()

    assert not await _is_locked("restart")
    assert "agent" not in {task.get_name() for task in asyncio.all_tasks()}


async def test_second_question_of_a_busy_session_is_refused(
    client: AsyncClient, model: StreamingChatModel
) -> None:
    """Verifies a plain 409 at once, while other sessions are not affected."""
    model.replies, model.hang_after = [AIMessage("one two"), AIMessage("free")], 1

    async with client.stream("POST", "/api/ask", json=_body("busy")) as response:
        lines = response.aiter_lines()
        await anext(lines)
        refused = await client.post("/api/ask", json=_body("busy"))
        other = await client.post("/api/ask", json=_body("other"))

    assert refused.status_code == 409
    assert "still being answered" in refused.json()["detail"]
    assert '"answer":"free "' in other.text


async def test_dialog_continues_only_inside_its_session(
    client: AsyncClient, model: StreamingChatModel
) -> None:
    """Verifies the memory follows session_id and is kept apart from Telegram."""
    model.replies = [AIMessage("a1"), AIMessage("a2"), AIMessage("a3")]

    for session, question in [("one", "q1"), ("one", "q2"), ("two", "q3")]:
        await client.post("/api/ask", json=_body(session, question))

    assert [[m.text for m in prompt[1:]] for prompt in model.seen] == [
        ["q1"],
        ["q1", "a1 ", "q2"],
        ["q3"],
    ]


@pytest.mark.parametrize(
    ("body", "headers", "code"),
    [
        (_body("ok"), {"X-API-Key": "wrong"}, 401),
        ({}, {"X-API-Key": "wrong"}, 401),
        ({"question": "no session"}, {}, 422),
        (_body("ok", ""), {}, 422),
        (_body("ok", "x" * 2001), {}, 422),
        (_body("7:0"), {}, 422),
        (_body("x" * 65), {}, 422),
    ],
)
async def test_bad_request_gets_an_ordinary_error(
    client: AsyncClient,
    model: StreamingChatModel,
    body: dict[str, str],
    headers: dict[str, str],
    code: int,
) -> None:
    """Verifies nothing starts for a wrong key or a wrong body.

    Args:
        client: Client of the running API.
        model: The scripted model; it must not be asked.
        body: Body of the request.
        headers: Headers on top of the right key.
        code: Expected HTTP status.
    """
    response: Response = await client.post("/api/ask", json=body, headers=headers)

    assert response.status_code == code
    assert model.seen == []
