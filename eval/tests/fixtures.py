import subprocess
import sys

import pytest
import pytest_asyncio

from eval.harness.environment import EVAL_DIR
from eval.harness.index import prepare_eval_data


@pytest_asyncio.fixture(scope="session", autouse=True)
async def eval_index() -> None:
    """Fill the throwaway database and make sure the vault is indexed."""
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        check=True,
        cwd=EVAL_DIR.parent,
    )
    await prepare_eval_data()


@pytest.fixture
def label(request: pytest.FixtureRequest) -> str:
    """Read what the files of this run should be marked with.

    Returns:
        Value of `--label`, empty if it was not given.
    """
    value: str = request.config.getoption("--label")
    return value
