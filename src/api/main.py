import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api import ask, health
from core.config import settings
from core.exceptions import ApiConfigurationError
from core.logger import logger
from core.metrics.server import start_metrics_server
from core.tracing import stop_tracing
from modules.agent.runtime import (
    create_agent_graph,
    init_agent_metrics,
    open_checkpoint_pool,
)
from modules.ai.azure import close_azure

# Enough to stop the model and to release a lock in Redis.
CLEANUP_TIMEOUT_SECONDS = 5


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Prepare the agent before the first request and clean up after the last one.

    The pool is closed even if the graph cannot be built, for example because the
    MCP server does not answer. Requests that the server has cancelled finish their
    clean-up before that, see track_request. The traces go last: a cancelled run
    completes its trace during that clean-up.

    Args:
        app: The application; its state keeps the graph for the requests, and the
            requests themselves.

    Yields:
        Nothing; the application serves requests during the pause.
    """
    start_metrics_server(settings.METRICS_PORT_API, "api")
    init_agent_metrics()

    logger.info("[api] Preparing the agent...")
    pool = await open_checkpoint_pool()
    try:
        app.state.agent_graph = await create_agent_graph(pool)
        app.state.unfinished_requests = set()
        logger.info("[api] Ready")
        yield
        if app.state.unfinished_requests:
            await asyncio.wait(
                app.state.unfinished_requests, timeout=CLEANUP_TIMEOUT_SECONDS
            )
    finally:
        logger.info("[api] Closing the agent checkpoint pool...")
        await pool.close()
        await close_azure()
        await stop_tracing()


def create_app() -> FastAPI:
    """Build the HTTP API.

    A function instead of a global object: importing this module starts nothing,
    and every test gets an application of its own.

    Returns:
        The application; its lifespan runs when a server starts it.

    Raises:
        ApiConfigurationError: If API_KEY is not set.
    """
    if settings.API_KEY is None:
        raise ApiConfigurationError("API_KEY is not set, the HTTP API needs one.")

    app = FastAPI(
        title="VoiceVault API",
        summary="Ask an agent about your voice notes.",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    app.include_router(ask.router)
    return app
