from collections.abc import AsyncGenerator
from typing import Any

import pytest
import pytest_asyncio
from fastapi import APIRouter, Depends
from httpx import AsyncClient
from pydantic import SecretStr

from api.dependencies import require_api_key
from api.main import create_app
from core.config import settings
from tests.helpers import api_client

KEY = "right-key-" + "x" * 32


@pytest_asyncio.fixture
async def client(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[AsyncClient, None]:
    """Connect to the application with one more route, which needs the key.

    Yields:
        A client that sends no key by itself.
    """
    monkeypatch.setattr(settings, "API_KEY", SecretStr(KEY))
    router = APIRouter(dependencies=[Depends(require_api_key)])

    @router.get("/probe")
    async def probe() -> str:
        """Stand for a route that shows the notes.

        Returns:
            Something only the owner of the key may see.
        """
        return "secret note"

    app = create_app()
    app.include_router(router)
    async with api_client(app) as client:
        yield client


async def test_right_key_is_let_in(client: AsyncClient) -> None:
    """Verifies the key from the settings opens the route."""
    response = await client.get("/probe", headers={"X-API-Key": KEY})

    assert (response.status_code, response.json()) == (200, "secret note")


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-API-Key": ""},
        {"X-API-Key": "wrong"},
        {"X-API-Key": KEY[:-1]},
        {"X-API-Key": KEY + "x"},
        {"X-API-Key": KEY.upper()},
        {"X-API-Key": "clé".encode()},
        {"Authorization": f"Bearer {KEY}"},
    ],
    ids=["none", "empty", "other", "short", "long", "case", "not-ascii", "bearer"],
)
async def test_anything_else_is_refused(
    client: AsyncClient, headers: dict[str, Any]
) -> None:
    """Verifies every other request gets the same 401 and none of the data.

    Args:
        client: Client of the application with the protected route.
        headers: Headers that must not be enough.
    """
    response = await client.get("/probe", headers=headers)

    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}
    assert response.headers["WWW-Authenticate"] == "APIKey"


async def test_nobody_is_let_in_when_the_key_disappears(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies a missing setting closes the API instead of opening it."""
    monkeypatch.setattr(settings, "API_KEY", None)

    response = await client.get("/probe", headers={"X-API-Key": "None"})

    assert response.status_code == 401


async def test_health_and_documentation_are_open(
    client: AsyncClient, mocker: Any
) -> None:
    """Verifies Docker needs no key, and a reader can open the API's description."""
    mocker.patch("api.health._check", return_value="ok")

    codes = [
        (await client.get(path)).status_code
        for path in ("/health", "/docs", "/openapi.json")
    ]

    assert codes == [200, 200, 200]


async def test_documentation_asks_for_the_key(client: AsyncClient) -> None:
    """Verifies Swagger shows the lock on a protected route and not on /health."""
    schema = (await client.get("/openapi.json")).json()

    assert schema["components"]["securitySchemes"] == {
        "APIKeyHeader": {"type": "apiKey", "in": "header", "name": "X-API-Key"}
    }
    assert schema["paths"]["/probe"]["get"]["security"] == [{"APIKeyHeader": []}]
    assert "security" not in schema["paths"]["/health"]["get"]
