import asyncio
from collections.abc import Awaitable, Callable

from fastapi import APIRouter, Response, status
from psycopg import AsyncConnection

from api.schemas import HealthReport, ServiceStatus
from core.config import settings
from core.logger import logger
from core.redis import redis_client
from modules.vector.qdrant import qdrant_client

# Shorter than the timeout of the Docker health check, so a frozen service is
# reported by name instead of the whole check being cut off.
CHECK_TIMEOUT_SECONDS = 2

router = APIRouter(tags=["health"])


async def _ping_postgres() -> None:
    """Ask Postgres for anything over a new connection.

    Not over the shared pool: when Postgres is frozen, a pooled connection does
    not let go even after the timeout, and this check would freeze as well.
    """
    async with await AsyncConnection.connect(settings.POSTGRES_DSN) as conn:
        await conn.execute("SELECT 1")


async def _ping_qdrant() -> None:
    """Ask Qdrant for its version."""
    await qdrant_client.info()


async def _ping_redis() -> None:
    """Send Redis its own command for this."""
    await redis_client.ping()


async def _check(name: str, ping: Callable[[], Awaitable[None]]) -> ServiceStatus:
    """Find out whether a service answers in time.

    The reason of a failure goes only to the log: it may contain addresses, and
    the route is open without a key.

    Args:
        name: Name of the service for the log.
        ping: Sends the service the simplest request it can answer.

    Returns:
        "ok", or "down" if the request failed or took too long.
    """
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_SECONDS):
            await ping()
    except Exception as e:
        logger.warning(f"[api] {name} is down: {type(e).__name__}: {e}")
        return "down"
    return "ok"


@router.get(
    "/health",
    description="Whether the API can answer questions, and what is broken if not.",
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": HealthReport,
            "description": "At least one service is down",
        }
    },
)
async def health(response: Response) -> HealthReport:
    """Check every service the API needs, all at the same time.

    Open without a key: Docker calls it, and it says nothing about the notes.

    Args:
        response: The response FastAPI will send; only its status is changed.

    Returns:
        The state of each service, with status 503 if one of them is down.
    """
    postgres, qdrant, redis = await asyncio.gather(
        _check("Postgres", _ping_postgres),
        _check("Qdrant", _ping_qdrant),
        _check("Redis", _ping_redis),
    )
    if "down" in {postgres, qdrant, redis}:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthReport(postgres=postgres, qdrant=qdrant, redis=redis)
