import httpx
import pytest
from langchain_core.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
)
from langchain_ollama import ChatOllama
from langgraph.errors import GraphRecursionError
from ollama import ResponseError

from core.exceptions import (
    AgentError,
    AgentLoopError,
    AgentModelUnavailableError,
    AgentTimeoutError,
    VectorStorageError,
)
from modules.ai.agent.errors import agent_errors


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (GraphRecursionError("limit"), AgentLoopError),
        (httpx.ReadTimeout("slow"), AgentTimeoutError),
        (httpx.ConnectTimeout("slow"), AgentTimeoutError),
        (ModelTimeoutError("slow"), AgentTimeoutError),
        (httpx.ConnectError("refused"), AgentModelUnavailableError),
        (httpx.RemoteProtocolError("cut off"), AgentModelUnavailableError),
        (ResponseError("model not found", 404), AgentModelUnavailableError),
        (ResponseError("crashed", 500), AgentModelUnavailableError),
        (ModelConnectionError("refused"), AgentModelUnavailableError),
        (ModelAPIError("overloaded"), AgentModelUnavailableError),
        (ModelRateLimitError("slow down"), AgentModelUnavailableError),
        (ModelNotFoundError("no model"), AgentModelUnavailableError),
        (ModelAuthenticationError("bad key"), AgentModelUnavailableError),
        (ModelPermissionDeniedError("no access"), AgentModelUnavailableError),
    ],
)
def test_known_failure_becomes_domain_error(
    error: Exception, expected: type[AgentError]
) -> None:
    """Verifies both providers' failures get one name and keep the cause.

    Args:
        error: What LangGraph or the model client raised.
        expected: The domain error it should turn into.
    """
    with pytest.raises(expected) as caught, agent_errors():
        raise error

    assert caught.value.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [
        ResponseError("does not support tools", 400),
        ModelInvalidRequestError("bad schema"),
        VectorStorageError("qdrant is down"),
        KeyError("bug"),
    ],
)
def test_other_errors_pass_through_unchanged(error: Exception) -> None:
    """Verifies our own bugs are not reported as a model outage.

    Args:
        error: An error that is not an outage, a timeout or a loop.
    """
    with pytest.raises(type(error)) as caught, agent_errors():
        raise error

    assert caught.value is error


async def test_stopped_ollama_is_reported_as_unavailable() -> None:
    """Verifies the error the real Ollama client raises is the one we catch.

    Nothing listens on port 1, so the connection is refused at once.
    """
    model = ChatOllama(model="any", base_url="http://127.0.0.1:1")

    with pytest.raises(AgentModelUnavailableError), agent_errors():
        await model.ainvoke("hi")
