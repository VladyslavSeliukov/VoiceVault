import pytest

from tests.helpers import run_with_env

LOG_SQL = "from core.db import engine; engine.sync_engine.logger.info('SELECT 1')"


@pytest.mark.parametrize("environment", ["dev", "prod"])
def test_logs_go_to_stderr(environment: str) -> None:
    """Verifies stdout stays empty: the MCP server uses it for its protocol."""
    result = run_with_env(
        "from core.logger import logger; logger.error('hello')",
        ENVIRONMENT=environment,
    )

    assert result.stdout == ""
    assert "hello" in result.stderr


def test_sql_is_logged_once_to_stderr_in_dev() -> None:
    """Verifies SQLAlchemy does not add its own handler, which prints to stdout."""
    result = run_with_env(LOG_SQL, ENVIRONMENT="dev", LOG_LEVEL="INFO")

    assert result.stdout == ""
    assert result.stderr.count("SELECT 1") == 1


def test_sql_is_not_logged_outside_dev() -> None:
    """Verifies SQL statements stay out of the logs of a real deployment."""
    result = run_with_env(LOG_SQL, ENVIRONMENT="prod", LOG_LEVEL="INFO")

    assert "SELECT 1" not in result.stdout + result.stderr
