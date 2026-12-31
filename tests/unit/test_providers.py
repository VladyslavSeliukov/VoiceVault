from typing import get_args

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI
from pydantic import SecretStr

from core.config import ChatProvider, settings
from core.exceptions import LLMConfigurationError
from modules.ai.providers import _BUILDERS, ModelRole, chat_model_name, get_chat_model


@pytest.mark.parametrize(
    ("role", "setting_name"),
    [("agent", "AGENT_PROVIDER"), ("judge", "JUDGE_PROVIDER")],
)
@pytest.mark.parametrize(
    ("provider", "expected_class"),
    [
        ("ollama", ChatOllama),
        ("anthropic", ChatAnthropic),
        ("azure", AzureChatOpenAI),
    ],
)
def test_get_chat_model_returns_provider_class_for_role(
    monkeypatch: pytest.MonkeyPatch,
    role: ModelRole,
    setting_name: str,
    provider: ChatProvider,
    expected_class: type[BaseChatModel],
) -> None:
    monkeypatch.setattr(settings, setting_name, provider)
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr(settings, "AZURE_OPENAI_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr(settings, "AZURE_OPENAI_ENDPOINT", "https://azure.test")
    monkeypatch.setattr(settings, "AZURE_OPENAI_API_VERSION", "2026-01-01")

    model = get_chat_model(role)

    assert isinstance(model, expected_class)


def test_ollama_model_uses_root_url_and_disables_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "AGENT_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "OLLAMA_API_BASE", "http://ollama:11434/api")

    model = get_chat_model("agent")

    assert isinstance(model, ChatOllama)
    assert model.base_url == "http://ollama:11434"
    assert model.reasoning is False


def test_anthropic_model_uses_configured_model_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "JUDGE_PROVIDER", "anthropic")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", SecretStr("test-key"))

    model = get_chat_model("judge")

    assert isinstance(model, ChatAnthropic)
    assert model.model == settings.ANTHROPIC_MODEL
    assert model.anthropic_api_key.get_secret_value() == "test-key"


@pytest.mark.parametrize(
    ("role", "setting_name", "thinking"),
    [
        ("agent", "AGENT_PROVIDER", {"type": "disabled"}),
        ("judge", "JUDGE_PROVIDER", None),
    ],
)
def test_only_the_judge_thinks_on_claude(
    monkeypatch: pytest.MonkeyPatch,
    role: ModelRole,
    setting_name: str,
    thinking: dict[str, str] | None,
) -> None:
    """The agent edits its history, which Claude rejects once it holds reasoning."""
    monkeypatch.setattr(settings, setting_name, "anthropic")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", SecretStr("test-key"))

    model = get_chat_model(role)

    assert isinstance(model, ChatAnthropic)
    assert model.thinking == thinking


def test_anthropic_without_api_key_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "JUDGE_PROVIDER", "anthropic")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", None)

    with pytest.raises(LLMConfigurationError, match="ANTHROPIC_API_KEY"):
        get_chat_model("judge")


def test_every_provider_has_a_builder() -> None:
    assert set(_BUILDERS) == set(get_args(ChatProvider))


def test_every_provider_has_a_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies the reports of two providers cannot be mixed up."""
    monkeypatch.setattr(settings, "AZURE_OPENAI_DEPLOYMENT", "my-chat")

    names = {chat_model_name(provider) for provider in get_args(ChatProvider)}

    assert names == {settings.LLM_MODEL, settings.ANTHROPIC_MODEL, "azure/my-chat"}
