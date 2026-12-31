from hashlib import sha256

import pytest

from core.config import settings
from eval.experiments.prompts import AGENT_PROMPTS
from modules.agent.runs import run_config
from modules.ai.llm import prompts

# Put the new hash here together with a new PROMPT_VERSION.
PROMPTS_OF_VERSION = {"v2": "68c3646405ee"}


def test_config_without_tracing_has_nothing_extra() -> None:
    """Verifies a run with tracing off is the same as before there was tracing."""
    assert run_config("42:0", source="telegram", user_id=42) == {
        "configurable": {"thread_id": "42:0"},
        "recursion_limit": settings.AGENT_RECURSION_LIMIT,
    }


@pytest.mark.usefixtures("traces")
def test_config_with_tracing_describes_the_run() -> None:
    """Verifies a trace can be found by the dialog, the user, the source and prompts."""
    config = run_config("42:0", source="telegram", user_id=42)

    assert config["configurable"] == {"thread_id": "42:0"}
    assert config["recursion_limit"] == settings.AGENT_RECURSION_LIMIT
    assert len(config["callbacks"]) == 1  # type: ignore[arg-type]
    assert config["metadata"] == {
        "langfuse_session_id": "42:0",
        "langfuse_user_id": "42",
        "langfuse_tags": ["telegram", f"prompt:{prompts.PROMPT_VERSION}"],
    }


@pytest.mark.usefixtures("traces")
def test_config_names_the_prompts_of_an_experiment() -> None:
    """Verifies runs with a candidate prompt are not mixed up with the bot's."""
    config = run_config("eval:1", source="eval", prompt_version="v9")

    assert config["metadata"]["langfuse_tags"] == ["eval", "prompt:v9"]


def test_changed_prompts_get_a_new_version() -> None:
    """Verifies traces of different prompts are never marked with one version."""
    text = "\n".join([
        prompts.AGENT_SYSTEM_PROMPT,
        prompts.GRADE_DOCUMENTS_PROMPT,
        prompts.REWRITE_QUERY_PROMPT,
        prompts.REWRITE_HINT_PROMPT,
        prompts.SEARCH_EXHAUSTED_PROMPT,
    ])

    digest = sha256(text.encode()).hexdigest()[:12]
    assert digest == PROMPTS_OF_VERSION[prompts.PROMPT_VERSION], (
        "The agent's prompts have changed: raise PROMPT_VERSION."
    )


def test_bot_runs_on_a_measured_prompt() -> None:
    """Verifies the eval compares other versions with the one the bot really uses."""
    assert AGENT_PROMPTS[prompts.PROMPT_VERSION] == prompts.AGENT_SYSTEM_PROMPT
    assert len(set(AGENT_PROMPTS.values())) == len(AGENT_PROMPTS)
