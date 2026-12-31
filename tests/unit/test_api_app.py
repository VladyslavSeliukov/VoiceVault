import asyncio
from typing import Annotated, Any
from unittest.mock import AsyncMock

import pytest
from fastapi import Depends, FastAPI

from api import main
from api.dependencies import get_agent_graph
from core.config import settings
from core.exceptions import ApiConfigurationError
from tests.helpers import api_client, run_with_env


@pytest.fixture
def pool(mocker: Any) -> AsyncMock:
    """Replace the checkpoint pool that the application opens.

    Returns:
        The pool, to check when it is closed.
    """
    pool: AsyncMock = mocker.AsyncMock()
    mocker.patch.object(main, "open_checkpoint_pool", return_value=pool)
    mocker.patch.object(main, "start_metrics_server")
    return pool


async def test_agent_lives_from_startup_to_shutdown(
    pool: AsyncMock, mocker: Any
) -> None:
    """Verifies the graph is built on the pool, which closes only at the end."""
    graph = object()
    create = mocker.patch.object(main, "create_agent_graph", return_value=graph)
    app = main.create_app()

    async with app.router.lifespan_context(app):
        create.assert_awaited_once_with(pool)
        assert app.state.agent_graph is graph
        pool.close.assert_not_awaited()

    pool.close.assert_awaited_once()


@pytest.mark.usefixtures("pool")
async def test_metrics_of_the_agent_are_exported(mocker: Any) -> None:
    """Verifies questions over HTTP are visible in Grafana, on a port of their own."""
    mocker.patch.object(main, "create_agent_graph")
    zeros = mocker.patch.object(main, "init_agent_metrics")
    app = main.create_app()

    async with app.router.lifespan_context(app):
        main.start_metrics_server.assert_called_once_with(  # type: ignore[attr-defined]
            settings.METRICS_PORT_API, "api"
        )
        zeros.assert_called_once_with()


async def test_pool_is_closed_when_the_agent_cannot_be_built(
    pool: AsyncMock, mocker: Any
) -> None:
    """Verifies a failed start leaves no open connections and is not hidden."""
    mocker.patch.object(main, "create_agent_graph", side_effect=ConnectionError("mcp"))
    app = main.create_app()

    with pytest.raises(ConnectionError, match="mcp"):
        async with app.router.lifespan_context(app):
            pytest.fail("The application must not start serving")

    pool.close.assert_awaited_once()


@pytest.mark.usefixtures("pool")
async def test_clients_are_closed_after_the_cancelled_requests(mocker: Any) -> None:
    """Verifies an answer cut off by the shutdown can still end and be traced."""
    order: list[str] = []
    mocker.patch.object(main, "create_agent_graph")
    mocker.patch.object(main, "close_azure", side_effect=lambda: order.append("azure"))
    mocker.patch.object(
        main, "stop_tracing", side_effect=lambda: order.append("traces")
    )
    app = main.create_app()

    async def clean_up() -> None:
        """Stand for a request that is still stopping its run."""
        await asyncio.sleep(0.05)
        order.append("request")

    async with app.router.lifespan_context(app):
        app.state.unfinished_requests.add(asyncio.create_task(clean_up()))

    assert order == ["request", "azure", "traces"]


async def test_requests_get_the_graph_from_startup() -> None:
    """Verifies a route receives the shared graph through the dependency."""
    app = FastAPI()
    app.state.agent_graph = "the graph"

    @app.get("/probe")
    async def probe(graph: Annotated[Any, Depends(get_agent_graph)]) -> str:
        """Show the graph the request got.

        Args:
            graph: The graph.

        Returns:
            Its text form.
        """
        return str(graph)

    async with api_client(app) as client:
        response = await client.get("/probe")

    assert response.json() == "the graph"


def test_api_does_not_start_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies a forgotten key stops the start instead of opening the API."""
    monkeypatch.setattr(settings, "API_KEY", None)

    with pytest.raises(ApiConfigurationError, match="API_KEY"):
        main.create_app()


def test_every_call_builds_a_separate_app() -> None:
    """Verifies tests cannot affect each other through a shared application."""
    first, second = main.create_app(), main.create_app()

    first.dependency_overrides[get_agent_graph] = object

    assert second.dependency_overrides == {}


def test_importing_the_module_starts_nothing() -> None:
    """Verifies the module can be imported while no database is running."""
    result = run_with_env(
        "import api.main as m; from fastapi import FastAPI; "
        "print([n for n, v in vars(m).items() if isinstance(v, FastAPI)])",
        POSTGRES_HOST="no-such-host",
    )

    assert result.stdout.strip() == "[]"
