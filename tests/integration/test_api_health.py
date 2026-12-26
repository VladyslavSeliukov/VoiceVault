import pytest
from qdrant_client import AsyncQdrantClient

from api import health
from api.main import create_app
from core.config import settings
from tests.helpers import api_client

# Nothing listens on port 1, so a connection is refused at once.
CLOSED_PORT = 1


async def test_running_services_are_healthy() -> None:
    """Verifies the requests to real Postgres and Qdrant are valid."""
    async with api_client(create_app()) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"postgres": "ok", "qdrant": "ok"}


async def test_unreachable_postgres_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies a stopped Postgres is named, while Qdrant stays ok."""
    monkeypatch.setattr(settings, "POSTGRES_PORT", CLOSED_PORT)

    async with api_client(create_app()) as client:
        response = await client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"postgres": "down", "qdrant": "ok"}


async def test_unreachable_qdrant_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies a stopped Qdrant is named, while Postgres stays ok."""
    stopped = AsyncQdrantClient(
        host="localhost", port=CLOSED_PORT, check_compatibility=False
    )
    monkeypatch.setattr(health, "qdrant_client", stopped)

    async with api_client(create_app()) as client:
        response = await client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"postgres": "ok", "qdrant": "down"}
