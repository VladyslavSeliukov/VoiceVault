from typing import get_args

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from pydantic import SecretStr

from core.config import ChatProvider, settings
from core.exceptions import LLMConfigurationError
from modules.ai.providers import _BUILDERS, ModelRole, get_chat_model


@pytest.mark.parametrize(
    ("role", "setting_name"),
    [("agent", "AGENT_PROVIDER"), ("judge", "JUDGE_PROVIDER")],
)
@pytest.mark.parametrize(
    ("provider", "expected_class"),
    [("ollama", ChatOllama), ("anthropic", ChatAnthropic)],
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


def test_anthropic_without_api_key_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "JUDGE_PROVIDER", "anthropic")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", None)

    with pytest.raises(LLMConfigurationError, match="ANTHROPIC_API_KEY"):
        get_chat_model("judge")


def test_every_provider_has_a_builder() -> None:
    assert set(_BUILDERS) == set(get_args(ChatProvider))
