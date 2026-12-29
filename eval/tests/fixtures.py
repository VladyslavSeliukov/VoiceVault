import subprocess
import sys
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from fastmcp.utilities.tests import run_server_async
from langchain_core.tools import BaseTool

from core.config import settings
from core.tracing import stop_tracing
from eval.harness.environment import EVAL_DIR
from eval.harness.index import prepare_eval_data
from mcp_server.server import mcp
from modules.agent.runtime import load_agent_tools


@pytest_asyncio.fixture(scope="session", autouse=True)
async def eval_index() -> None:
    """Fill the throwaway database and make sure the vault is indexed."""
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        check=True,
        cwd=EVAL_DIR.parent,
    )
    await prepare_eval_data()


@pytest_asyncio.fixture(scope="session", autouse=True)
async def last_traces() -> AsyncGenerator[None, None]:
    """Send the last traces before the process ends, if tracing is on."""
    yield
    await stop_tracing()


@pytest_asyncio.fixture(scope="session")
async def agent_tools() -> AsyncGenerator[list[BaseTool], None]:
    """Get the agent's tools from the source in the settings.

    For "mcp" the server runs here, on a port of this machine: the one in Docker
    reads the real notes, and this one the eval vault.

    Yields:
        The tools to build the agent graph with.
    """
    if settings.AGENT_TOOLS_SOURCE == "local":
        yield await load_agent_tools()
        return
    async with run_server_async(mcp) as url:
        settings.MCP_SERVER_URL = url
        yield await load_agent_tools()


@pytest.fixture
def label(request: pytest.FixtureRequest) -> str:
    """Read what the files of this run should be marked with.

    Returns:
        Value of `--label`, empty if it was not given.
    """
    value: str = request.config.getoption("--label")
    return value
