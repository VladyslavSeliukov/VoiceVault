from pathlib import Path

import pytest
from testcontainers.community.postgres import PostgresContainer

from eval.harness.environment import EVAL_DATABASE, EVAL_DIR, use_eval_environment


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


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the options of the eval suite.

    Args:
        parser: Parser of the pytest command line.
    """
    parser.addoption(
        "--answers",
        type=Path,
        help="judge the answers saved in this file instead of collecting new ones",
    )
    parser.addoption(
        "--group",
        action="append",
        choices=["first", "second", "third"],
        help="ask only the questions of this group; can be repeated",
    )
    parser.addoption(
        "--kind",
        action="append",
        help="ask only the questions of this kind, e.g. raw_only; can be repeated",
    )
    parser.addoption(
        "--system",
        action="append",
        choices=["rag", "agent"],
        help="ask only this system; can be repeated",
    )
    parser.addoption(
        "--prompt",
        help="run the agent only with this version of its prompt",
    )
    parser.addoption(
        "--provider",
        action="append",
        choices=["ollama", "anthropic", "azure"],
        help="let only this provider choose the tools; can be repeated. Azure takes "
        "part only if it is named",
    )
    parser.addoption(
        "--label",
        default="",
        help="add this to the names of the saved files, e.g. small-to-big",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Switch to the eval environment, then load the fixtures.

    The order matters: the fixtures import the application, and it reads its
    settings once, on import.

    Args:
        config: Pytest configuration of this run.
    """
    if _runs_alone(config):
        postgres = PostgresContainer("postgres:16-alpine", dbname=EVAL_DATABASE)
        config.add_cleanup(postgres.stop)
        use_eval_environment(postgres.start())
        config.pluginmanager.import_plugin("eval.tests.fixtures")


def pytest_ignore_collect(config: pytest.Config) -> bool | None:
    """Skip the eval folder when it is collected together with other tests.

    Settings are read once per process, so in a mixed run the integration tests
    could clear real services instead of their containers.

    Args:
        config: Pytest configuration of this run.

    Returns:
        True to skip the folder, None to leave the decision to pytest.
    """
    return None if _runs_alone(config) else True
