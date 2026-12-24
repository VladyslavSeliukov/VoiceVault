import subprocess
from pathlib import Path

import pytest
import pytest_asyncio
from testcontainers.community.postgres import PostgresContainer

from eval.environment import EVAL_DATABASE, EVAL_DIR, use_eval_environment


def _runs_alone(config: pytest.Config) -> bool:
    """Tell whether pytest was asked for the eval suite and nothing else.

    Args:
        config: Pytest configuration of this run.

    Returns:
        True if every path on the command line is inside the eval folder.
    """
    start = config.invocation_params.dir
    paths = [(start / arg.split("::")[0]).resolve() for arg in config.args]
    return all(path.is_relative_to(EVAL_DIR) for path in paths)


def pytest_configure(config: pytest.Config) -> None:
    """Switch to the eval environment before test modules import the application.

    Args:
        config: Pytest configuration of this run.
    """
    if _runs_alone(config):
        postgres = PostgresContainer("postgres:16-alpine", dbname=EVAL_DATABASE)
        config.add_cleanup(postgres.stop)
        use_eval_environment(postgres.start())


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Skip the eval folder when it is collected together with other tests.

    Settings are read once per process, so in a mixed run the integration tests
    could clear real services instead of their containers.

    Args:
        collection_path: Path pytest is about to collect.
        config: Pytest configuration of this run.

    Returns:
        True to skip the path, None to leave the decision to pytest.
    """
    return None if _runs_alone(config) else True


@pytest_asyncio.fixture(scope="session", autouse=True)
async def eval_index() -> None:
    """Fill the throwaway database and make sure the vault is indexed."""
    # Imported here: it reads the settings, which pytest_configure must set first.
    from eval.index import ensure_index, prepare_database

    subprocess.run(["alembic", "upgrade", "head"], check=True, cwd=EVAL_DIR.parent)
    await prepare_database()
    await ensure_index()
