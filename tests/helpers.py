import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from opentelemetry.sdk.trace import ReadableSpan
from prometheus_client import REGISTRY
from starlette.types import ASGIApp

# What the "traces" fixture gives: every step sent to Langfuse so far.
Traces = Callable[[], list[ReadableSpan]]


def metric_value(name: str, **labels: str) -> float:
    """Read a metric the way Prometheus would see it.

    Metrics are global and live for the whole test session, so tests compare the
    value before and after instead of expecting an exact number.

    Args:
        name: Sample name, with its suffix (_total, _count).
        **labels: Labels of the time series.

    Returns:
        The current value, or 0 if the series does not exist yet.
    """
    return REGISTRY.get_sample_value(name, labels) or 0.0


def trace_attribute(step: ReadableSpan, name: str) -> Any:
    """Read what Langfuse would show about a step.

    Args:
        step: The step.
        name: Name of the attribute.

    Returns:
        Its value, or None if the step does not have it.
    """
    return (step.attributes or {}).get(name)


def api_client(app: FastAPI) -> AsyncClient:
    """Create a client that calls the application directly, without a network.

    The lifespan does not run, so the application has no agent.

    Args:
        app: The application under test.

    Returns:
        A client to use in "async with".
    """
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@asynccontextmanager
async def serve(
    app: ASGIApp, port: int, *, grace_seconds: int | None = None
) -> AsyncGenerator[None, None]:
    """Run an application on a real port and stop it the way Docker does.

    Args:
        app: The application.
        port: Port to listen on.
        grace_seconds: How long a stopping server waits for unfinished responses;
            None for as long as they take.

    Yields:
        Nothing, once the server accepts connections.
    """
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            port=port,
            log_level="error",
            timeout_graceful_shutdown=grace_seconds,
        )
    )
    serving = asyncio.create_task(server.serve())
    async with asyncio.timeout(5):
        while not server.started:
            await asyncio.sleep(0.01)
    try:
        yield
    finally:
        server.should_exit = True
        await serving


def eval_case(**changes: Any) -> dict[str, Any]:
    """Build a valid search case of the eval dataset, with some fields replaced.

    Args:
        **changes: Fields to replace or add.

    Returns:
        The case as YAML would give it.
    """
    return {
        "id": "brakes-cost",
        "question": "How much were the new brakes?",
        "expected_notes": ["Brakes.md"],
        "expected_tool": "search_notes",
        "reference_facts": ["$4,200"],
        **changes,
    }


def run_with_env(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Run Python code in a fresh process with extra environment variables.

    Module-level objects like the engine or the root logger are set up once at
    import, so only a new process shows what a changed .env would do.

    Args:
        code: Python source to run.
        **env: Variables to set on top of the current environment.

    Returns:
        The finished process with what the code printed to stdout and stderr.
    """
    return subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": "src", **env},
        capture_output=True,
        text=True,
        check=True,
    )
