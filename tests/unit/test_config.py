from typing import Any
from zoneinfo import ZoneInfo

import pytest
from psycopg.conninfo import conninfo_to_dict
from pydantic import SecretStr, ValidationError

from core.config import (
    AGENT_BASE_STEPS,
    AGENT_STEPS_PER_REWRITE,
    Settings,
    settings,
)


def _postgres_settings() -> Settings:
    """Build settings with known PostgreSQL credentials.

    Returns:
        A copy of the app settings with fixed connection fields.
    """
    return settings.model_copy(
        update={
            "POSTGRES_USER": "user",
            "POSTGRES_PASSWORD": "secret",
            "POSTGRES_HOST": "db",
            "POSTGRES_PORT": 5433,
            "POSTGRES_DB": "vault",
        }
    )


def test_postgres_dsn_is_plain_libpq_string() -> None:
    """Verifies the DSN has no SQLAlchemy driver prefix psycopg would reject."""
    assert _postgres_settings().POSTGRES_DSN == "postgresql://user:secret@db:5433/vault"


def test_postgres_url_adds_psycopg_driver_for_sqlalchemy() -> None:
    """Verifies SQLAlchemy gets the same address with the psycopg driver."""
    assert (
        _postgres_settings().POSTGRES_URL
        == "postgresql+psycopg://user:secret@db:5433/vault"
    )


def test_postgres_dsn_escapes_special_characters_in_password() -> None:
    """Verifies an '@' in the password does not end up in the host."""
    custom = settings.model_copy(
        update={"POSTGRES_PASSWORD": "p@ss/word", "POSTGRES_HOST": "db"}
    )

    parsed = conninfo_to_dict(custom.POSTGRES_DSN)

    assert parsed["password"] == "p@ss/word"
    assert parsed["host"] == "db"


def test_default_recursion_limit_fits_default_rewrites() -> None:
    """Verifies the shipped defaults pass the recursion limit check."""
    needed = AGENT_BASE_STEPS + AGENT_STEPS_PER_REWRITE * settings.AGENT_MAX_REWRITES
    assert settings.AGENT_RECURSION_LIMIT >= needed


def test_more_rewrites_without_higher_limit_fail_at_startup() -> None:
    """Verifies raising AGENT_MAX_REWRITES alone is caught before the first run."""
    with pytest.raises(ValidationError, match="set it to at least 29"):
        Settings(AGENT_MAX_REWRITES=5, AGENT_RECURSION_LIMIT=20)


def test_limit_exactly_at_needed_steps_is_accepted() -> None:
    """Verifies the check allows the minimum limit, not only higher ones."""
    custom = Settings(AGENT_MAX_REWRITES=5, AGENT_RECURSION_LIMIT=29)

    assert custom.AGENT_RECURSION_LIMIT == 29


@pytest.mark.parametrize(
    ("field", "value"), [("AGENT_MAX_REWRITES", -1), ("AGENT_GRADE_ATTEMPTS", 0)]
)
def test_rewrite_settings_reject_impossible_values(field: str, value: int) -> None:
    """Verifies negative rewrites and zero grading attempts are rejected.

    Args:
        field: Name of the setting under test.
        value: A value that makes no sense for it.
    """
    overrides: dict[str, Any] = {field: value}

    with pytest.raises(ValidationError, match=field):
        Settings(**overrides)


def test_mcp_over_http_needs_a_token() -> None:
    """Verifies a server open to the whole network does not start."""
    with pytest.raises(ValidationError, match="need MCP_AUTH_TOKEN"):
        Settings(MCP_TRANSPORT="http", MCP_AUTH_TOKEN=None)


def test_agent_tools_from_mcp_need_a_token() -> None:
    """Verifies the worker does not start only to be refused by the server."""
    with pytest.raises(ValidationError, match="need MCP_AUTH_TOKEN"):
        Settings(AGENT_TOOLS_SOURCE="mcp", MCP_AUTH_TOKEN=None)


def test_mcp_over_stdio_needs_no_token() -> None:
    """Verifies Claude Desktop does not have to know a token."""
    assert Settings(MCP_TRANSPORT="stdio", MCP_AUTH_TOKEN=None).MCP_AUTH_TOKEN is None


@pytest.mark.parametrize("field", ["MCP_AUTH_TOKEN", "API_KEY"])
def test_short_shared_secret_is_rejected(field: str) -> None:
    """Verifies a secret that is easy to guess fails at startup.

    Args:
        field: Name of the setting under test.
    """
    overrides: dict[str, Any] = {field: SecretStr("secret")}

    with pytest.raises(ValidationError, match="at least 32"):
        Settings(**overrides)


def test_services_other_than_the_api_start_without_its_key() -> None:
    """Verifies the bot and the worker do not need a key they never use."""
    assert Settings(API_KEY=None).API_KEY is None


def test_api_key_does_not_show_up_in_printed_settings() -> None:
    """Verifies a log line with the settings would not give the key away."""
    key = "k" * 32

    assert key not in repr(Settings(API_KEY=SecretStr(key)))


def test_tracing_is_off_unless_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies notes stay on the machine when nobody has decided otherwise."""
    monkeypatch.delenv("LANGFUSE_ENABLED", raising=False)

    assert Settings().LANGFUSE_ENABLED is False


@pytest.mark.parametrize(
    ("public", "secret"), [(None, "sk"), ("pk", None), ("", "sk"), ("pk", "")]
)
def test_tracing_needs_both_keys(public: str | None, secret: str | None) -> None:
    """Verifies a missing key stops the start instead of silently losing traces.

    Args:
        public: The public key.
        secret: The secret key.
    """
    with pytest.raises(ValidationError, match="needs LANGFUSE_PUBLIC_KEY"):
        Settings(
            LANGFUSE_ENABLED=True,
            LANGFUSE_PUBLIC_KEY=public,
            LANGFUSE_SECRET_KEY=None if secret is None else SecretStr(secret),
        )


def test_langfuse_secret_is_not_printed() -> None:
    """Verifies the settings can be logged without giving the key away."""
    custom = Settings(
        LANGFUSE_ENABLED=True,
        LANGFUSE_PUBLIC_KEY="pk-lf-1",
        LANGFUSE_SECRET_KEY=SecretStr("sk-lf-hidden"),
    )

    assert "sk-lf-hidden" not in repr(custom)


def test_time_zone_is_read_by_its_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies the name from the environment becomes a real time zone."""
    monkeypatch.setenv("TIMEZONE", "Europe/Warsaw")

    assert Settings().TIMEZONE == ZoneInfo("Europe/Warsaw")


def test_unknown_time_zone_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies a typo is found at startup and not by the first /stats."""
    monkeypatch.setenv("TIMEZONE", "Europe/Warszawa")

    with pytest.raises(ValidationError, match="TIMEZONE"):
        Settings()


AZURE_SETTINGS: dict[str, Any] = {
    "AZURE_OPENAI_ENDPOINT": "https://vault.openai.azure.com/",
    "AZURE_OPENAI_API_VERSION": "2026-01-01",
    "AZURE_OPENAI_DEPLOYMENT": "my-chat",
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "my-vectors",
}


@pytest.mark.parametrize(
    ("role", "missing"),
    [
        ("AGENT_PROVIDER", "AZURE_OPENAI_ENDPOINT"),
        ("AGENT_PROVIDER", "AZURE_OPENAI_DEPLOYMENT"),
        ("JUDGE_PROVIDER", "AZURE_OPENAI_DEPLOYMENT"),
        ("EMBEDDING_PROVIDER", "AZURE_OPENAI_API_VERSION"),
        ("EMBEDDING_PROVIDER", "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
    ],
)
def test_azure_needs_its_settings(role: str, missing: str) -> None:
    """Verifies the error names what is missing, also if it is set but empty."""
    values = AZURE_SETTINGS | {role: "azure", missing: ""}

    with pytest.raises(ValidationError, match=f"needs {missing}"):
        Settings(**values)


@pytest.mark.parametrize(
    ("role", "not_needed"),
    [
        ("AGENT_PROVIDER", "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
        ("EMBEDDING_PROVIDER", "AZURE_OPENAI_DEPLOYMENT"),
    ],
)
def test_azure_needs_no_key_and_only_the_model_in_use(
    role: str, not_needed: str
) -> None:
    """Verifies a service can sign in with its identity and use one model."""
    values = AZURE_SETTINGS | {role: "azure", not_needed: None}

    assert Settings(**values).AZURE_OPENAI_API_KEY is None
