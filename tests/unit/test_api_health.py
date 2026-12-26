import asyncio
from typing import Any

import pytest

from api import health
from api.main import create_app
from tests.helpers import api_client


async def _answers() -> None:
    """Stand for a service that works."""


async def _refuses() -> None:
    """Stand for a service that is not running.

    Raises:
        ConnectionError: Always, with an address that must stay in the log.
    """
    raise ConnectionError("db.internal:5432 refused")


async def _hangs() -> None:
    """Stand for a service that takes the request and never answers."""
    await asyncio.Event().wait()


@pytest.mark.parametrize(
    ("ping_postgres", "ping_qdrant", "code", "report"),
    [
        (_answers, _answers, 200, {"postgres": "ok", "qdrant": "ok"}),
        (_refuses, _answers, 503, {"postgres": "down", "qdrant": "ok"}),
        (_answers, _refuses, 503, {"postgres": "ok", "qdrant": "down"}),
        (_hangs, _hangs, 503, {"postgres": "down", "qdrant": "down"}),
    ],
)
async def test_health_names_the_broken_service(
    monkeypatch: pytest.MonkeyPatch,
    ping_postgres: Any,
    ping_qdrant: Any,
    code: int,
    report: dict[str, str],
) -> None:
    """Verifies the code, the report, and that error details do not leak.

    Args:
        ping_postgres: How Postgres behaves.
        ping_qdrant: How Qdrant behaves.
        code: Expected HTTP status.
        report: Expected body, compared whole.
    """
    monkeypatch.setattr(health, "_ping_postgres", ping_postgres)
    monkeypatch.setattr(health, "_ping_qdrant", ping_qdrant)
    monkeypatch.setattr(health, "CHECK_TIMEOUT_SECONDS", 0.05)

    async with api_client(create_app()) as client:
        response = await client.get("/health")

    assert (response.status_code, response.json()) == (code, report)


async def test_services_are_checked_at_the_same_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies two frozen services do not double the waiting time.

    Each check waits for the other one to begin, so one after the other they
    would both time out.
    """
    both_started = asyncio.Barrier(2)

    async def meet() -> None:
        await both_started.wait()

    monkeypatch.setattr(health, "_ping_postgres", meet)
    monkeypatch.setattr(health, "_ping_qdrant", meet)
    monkeypatch.setattr(health, "CHECK_TIMEOUT_SECONDS", 1)

    async with api_client(create_app()) as client:
        response = await client.get("/health")

    assert response.json() == {"postgres": "ok", "qdrant": "ok"}
