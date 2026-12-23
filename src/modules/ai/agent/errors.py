from collections.abc import Iterator
from contextlib import contextmanager
from http import HTTPStatus

import httpx
from langchain_core.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
)
from langgraph.errors import GraphRecursionError
from ollama import ResponseError

from core.exceptions import (
    AgentLoopError,
    AgentModelUnavailableError,
    AgentTimeoutError,
)

# ChatAnthropic raises LangChain's Model* errors; ChatOllama lets the errors of
# httpx and of the ollama client through as they are.
TIMEOUT_ERRORS = (ModelTimeoutError, httpx.TimeoutException)
UNAVAILABLE_ERRORS = (
    ModelConnectionError,
    ModelAPIError,
    ModelRateLimitError,
    ModelNotFoundError,
    ModelAuthenticationError,
    ModelPermissionDeniedError,
    httpx.TransportError,
)


@contextmanager
def agent_errors() -> Iterator[None]:
    """Turn the known failures of an agent run into AgentError subclasses.

    The original error is kept as the cause, so the log shows both. A request
    the model rejects as invalid (HTTP 400) is a bug on our side rather than an
    outage, so it passes through unchanged, like any other unexpected error.

    The tools raise domain errors of their own, so an httpx error here can only
    come from the chat model.

    Yields:
        Nothing; run the graph inside the block.

    Raises:
        AgentLoopError: If the run used up AGENT_RECURSION_LIMIT.
        AgentTimeoutError: If the model did not reply in time.
        AgentModelUnavailableError: If the model could not be reached or used.
        ResponseError: If Ollama rejected the request as invalid.
    """
    try:
        yield
    except GraphRecursionError as e:
        raise AgentLoopError("The agent ran out of steps without an answer.") from e
    # Before the transport errors: httpx.TimeoutException is one of them.
    except TIMEOUT_ERRORS as e:
        raise AgentTimeoutError("The chat model did not reply in time.") from e
    except UNAVAILABLE_ERRORS as e:
        raise AgentModelUnavailableError("The chat model is unavailable.") from e
    except ResponseError as e:
        if e.status_code == HTTPStatus.BAD_REQUEST:
            raise
        raise AgentModelUnavailableError("Ollama returned an error.") from e
