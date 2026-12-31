from collections.abc import AsyncGenerator
from typing import Any

import pytest
import pytest_asyncio
from azure.core.credentials import AccessToken
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import SecretStr

from core.config import settings
from core.exceptions import (
    AgentModelUnavailableError,
    VectorStorageError,
)
from modules.ai import azure
from modules.ai.agent.errors import agent_errors
from modules.ai.azure import azure_embeddings, close_azure
from modules.ai.embeddings import embedding_model_name, generate_embedding
from modules.ai.providers import get_chat_model
from tests.helpers import metric_value, serve

pytestmark = pytest.mark.asyncio

PORT = 8791


class FakeAzure:
    """An Azure OpenAI resource that answers on this machine.

    Attributes:
        requests: Path, headers and body of every request.
        status: Status of the next answers.
    """

    def __init__(self) -> None:
        """Start without requests; every request gets an answer."""
        self.requests: list[tuple[Request, dict[str, Any]]] = []
        self.status = 200
        self.app = FastAPI()
        self.app.add_api_route("/{path:path}", self._answer, methods=["POST"])

    async def _answer(self, request: Request) -> Response:
        """Return what the API would, with as little as the client accepts."""
        self.requests.append((request, await request.json()))
        if self.status != 200:
            return JSONResponse({"error": {"message": "no"}}, self.status)
        if request.url.path.endswith("/embeddings"):
            data = [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}]
            return JSONResponse({"object": "list", "model": "m", "data": data})
        message = {"role": "assistant", "content": "Hi"}
        choices = [{"index": 0, "finish_reason": "stop", "message": message}]
        return JSONResponse({
            "id": "1",
            "object": "chat.completion",
            "model": "m",
            "choices": choices,
        })


class FakeCredential:
    """An Azure identity that needs no Azure."""

    def __init__(self) -> None:
        """Start as an identity nobody has used."""
        self.scopes: list[str] = []
        self.closed = False

    async def get_token(self, *scopes: str, **_: Any) -> AccessToken:
        """Return a token that is valid for a long time."""
        self.scopes += scopes
        return AccessToken("identity-token", 4_102_444_800)

    async def close(self) -> None:
        """Remember that it was closed."""
        self.closed = True


@pytest_asyncio.fixture
async def resource(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[FakeAzure, None]:
    """Run a fake Azure OpenAI and choose it for the agent and the vectors.

    Yields:
        The resource, with the requests it got.
    """
    for name, value in {
        "AGENT_PROVIDER": "azure",
        "EMBEDDING_PROVIDER": "azure",
        "AZURE_OPENAI_ENDPOINT": f"http://127.0.0.1:{PORT}",
        "AZURE_OPENAI_API_VERSION": "2026-01-01",
        "AZURE_OPENAI_API_KEY": SecretStr("resource-key"),
        "AZURE_OPENAI_DEPLOYMENT": "my-chat",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "my-vectors",
    }.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(azure, "_MAX_RETRIES", 0)
    azure_embeddings.cache_clear()
    fake = FakeAzure()
    async with serve(fake.app, PORT):
        yield fake
    azure_embeddings.cache_clear()


@pytest.fixture
def identity(resource: FakeAzure, monkeypatch: pytest.MonkeyPatch) -> FakeCredential:
    """Take the key away, so the clients have to sign in as the service.

    Returns:
        The identity the clients get.
    """
    credential = FakeCredential()
    monkeypatch.setattr(settings, "AZURE_OPENAI_API_KEY", None)
    monkeypatch.setattr(azure, "DefaultAzureCredential", lambda: credential)
    azure._credential.cache_clear()
    return credential


async def test_chat_calls_the_deployment_with_the_key(resource: FakeAzure) -> None:
    """Verifies the address is made of the deployment and the version of the API."""
    answer = await get_chat_model("agent").ainvoke("Hello")

    request, body = resource.requests[0]
    assert answer.content == "Hi"
    assert request.url.path == "/openai/deployments/my-chat/chat/completions"
    assert request.query_params["api-version"] == "2026-01-01"
    assert request.headers["api-key"] == "resource-key"
    assert body["messages"] == [{"role": "user", "content": "Hello"}]


async def test_vector_has_the_size_of_the_collection(resource: FakeAzure) -> None:
    """Verifies the text is sent as it is and the size of the vector is asked for."""
    vector = await generate_embedding("Winter tires")

    request, body = resource.requests[0]
    assert vector == [0.5, 0.25]
    assert request.url.path == "/openai/deployments/my-vectors/embeddings"
    assert body["input"] == ["Winter tires"]
    assert body["dimensions"] == settings.QDRANT_VECTOR_SIZE


async def test_without_a_key_the_service_signs_in_as_itself(
    resource: FakeAzure, identity: FakeCredential
) -> None:
    """Verifies both clients send the token of the identity and no key."""
    await get_chat_model("agent").ainvoke("Hello")
    await generate_embedding("Winter tires")
    await close_azure()

    for request, _ in resource.requests:
        assert request.headers["authorization"] == "Bearer identity-token"
        assert "resource-key" not in request.headers.values()
    assert set(identity.scopes) == {"https://cognitiveservices.azure.com/.default"}
    assert identity.closed


async def test_nothing_is_closed_when_azure_is_not_used(
    identity: FakeCredential,
) -> None:
    """Verifies the shutdown does not create an identity only to close it."""
    await close_azure()

    assert not identity.closed


@pytest.mark.parametrize("status", [401, 404, 429, 500])
async def test_refused_vector_is_a_domain_error(
    resource: FakeAzure, status: int
) -> None:
    """Verifies the error is counted for Azure and not for Ollama."""
    resource.status = status
    labels = {
        "operation": "embedding",
        "provider": "azure",
        "error_type": "http_error",
    }
    before = metric_value("ai_operation_errors_total", **labels)

    with pytest.raises(VectorStorageError, match="azure returned an error status"):
        await generate_embedding("Winter tires")

    assert metric_value("ai_operation_errors_total", **labels) == before + 1


@pytest.mark.usefixtures("resource")
async def test_unreachable_resource_is_a_network_issue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies the errors of the OpenAI client are told apart like those of httpx."""
    monkeypatch.setattr(settings, "AZURE_OPENAI_ENDPOINT", "http://127.0.0.1:9")

    with pytest.raises(VectorStorageError, match="Network issue"):
        await generate_embedding("Winter tires")


@pytest.mark.parametrize("status", [401, 404, 429, 500])
async def test_refused_answer_is_an_unavailable_model(
    resource: FakeAzure, status: int
) -> None:
    """Verifies the user is told the same as when Claude or Ollama is down."""
    resource.status = status

    with pytest.raises(AgentModelUnavailableError), agent_errors():
        await get_chat_model("agent").ainvoke("Hello")


@pytest.mark.usefixtures("resource")
async def test_model_name_tells_the_providers_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies reports do not name the local model for vectors made in Azure."""
    assert embedding_model_name() == "azure/my-vectors"

    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "ollama")
    assert embedding_model_name() == settings.EMBEDDING_MODEL
