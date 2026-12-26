import asyncio
from typing import Any

import pytest

from api import health
from api.main import create_app
from tests.helpers import api_client

SERVICES = ("postgres", "qdrant", "redis")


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
    ("pings", "code", "states"),
    [
        ((_answers, _answers, _answers), 200, ("ok", "ok", "ok")),
        ((_refuses, _answers, _answers), 503, ("down", "ok", "ok")),
        ((_answers, _refuses, _answers), 503, ("ok", "down", "ok")),
        ((_answers, _answers, _refuses), 503, ("ok", "ok", "down")),
        ((_hangs, _hangs, _hangs), 503, ("down", "down", "down")),
    ],
)
async def test_health_names_the_broken_service(
    monkeypatch: pytest.MonkeyPatch,
    pings: tuple[Any, ...],
    code: int,
    states: tuple[str, ...],
) -> None:
    """Verifies the code, the report, and that error details do not leak.

    Args:
        pings: How Postgres, Qdrant and Redis behave.
        code: Expected HTTP status.
        states: Expected states, in the same order; the body is compared whole.
    """
    for name, ping in zip(SERVICES, pings, strict=True):
        monkeypatch.setattr(health, f"_ping_{name}", ping)
    monkeypatch.setattr(health, "CHECK_TIMEOUT_SECONDS", 0.05)

    async with api_client(create_app()) as client:
        response = await client.get("/health")

    report = dict(zip(SERVICES, states, strict=True))
    assert (response.status_code, response.json()) == (code, report)


async def test_services_are_checked_at_the_same_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies several frozen services do not add up to a longer wait.

    Each check waits for the others to begin, so one after the other they would
    all time out.
    """
    all_started = asyncio.Barrier(len(SERVICES))

    async def meet() -> None:
        """Answer once every check has begun."""
        await all_started.wait()

    for name in SERVICES:
        monkeypatch.setattr(health, f"_ping_{name}", meet)
    monkeypatch.setattr(health, "CHECK_TIMEOUT_SECONDS", 1)

    async with api_client(create_app()) as client:
        response = await client.get("/health")

    assert response.json() == dict.fromkeys(SERVICES, "ok")
