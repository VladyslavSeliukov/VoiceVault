import subprocess

import pytest_asyncio

from eval.environment import EVAL_DIR
from eval.index import ensure_index, prepare_database


@pytest_asyncio.fixture(scope="session", autouse=True)
async def eval_index() -> None:
    """Fill the throwaway database and make sure the vault is indexed."""
    subprocess.run(["alembic", "upgrade", "head"], check=True, cwd=EVAL_DIR.parent)
    await prepare_database()
    await ensure_index()
