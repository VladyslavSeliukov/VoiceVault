from collections.abc import Callable
from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from core.config import ChatProvider, settings
from core.exceptions import LLMConfigurationError
from modules.ai.azure import build_azure_chat

ModelRole = Literal["agent", "judge"]


def _build_ollama() -> ChatOllama:
    """Build the local chat model from settings.

    Returns:
        A configured Ollama chat model that answers without reasoning first.
    """
    return ChatOllama(
        model=settings.LLM_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        reasoning=False,
        num_ctx=settings.LLM_NUM_CTX,
        keep_alive=settings.OLLAMA_KEEP_ALIVE,
        client_kwargs={"timeout": settings.OLLAMA_TIMEOUT_LLM},
    )


def _build_anthropic(*, think: bool) -> ChatAnthropic:
    """Build a Claude chat model from settings.

    Args:
        think: Whether the model may reason before it answers.

    Returns:
        A configured Anthropic chat model.

    Raises:
        LLMConfigurationError: If ANTHROPIC_API_KEY is not set.
    """
    if settings.ANTHROPIC_API_KEY is None:
        raise LLMConfigurationError(
            "ANTHROPIC_API_KEY is not set, but a role uses the 'anthropic' provider."
        )
    return ChatAnthropic(
        model=settings.ANTHROPIC_MODEL,
        anthropic_api_key=settings.ANTHROPIC_API_KEY,
        default_request_timeout=settings.OLLAMA_TIMEOUT_LLM,
        max_retries=2,
        thinking=None if think else {"type": "disabled"},
    )


_BUILDERS: dict[ChatProvider, Callable[[ModelRole], BaseChatModel]] = {
    "ollama": lambda role: _build_ollama(),
    # The agent must not think: Claude ties its reasoning to the exact messages before
    # it and may reject the request once they change. The agent changes them on purpose:
    # it adds a hint for one call, drops old turns and puts today's date in the prompt.
    "anthropic": lambda role: _build_anthropic(think=role != "agent"),
    "azure": lambda role: build_azure_chat(),
}


def chat_model_name(provider: ChatProvider) -> str:
    """Name the model behind a provider, for reports.

    Args:
        provider: One of the providers from the settings.

    Returns:
        The name of the model, or of its deployment in Azure.
    """
    names: dict[ChatProvider, str] = {
        "ollama": settings.LLM_MODEL,
        "anthropic": settings.ANTHROPIC_MODEL,
        "azure": f"azure/{settings.AZURE_OPENAI_DEPLOYMENT}",
    }
    return names[provider]


def get_chat_model(role: ModelRole) -> BaseChatModel:
    """Build the chat model configured for the given role.

    Fails with LLMConfigurationError if the selected provider is not configured.

    Args:
        role: Which consumer needs the model: the agent or the eval judge.

    Returns:
        A provider-specific chat model behind the common LangChain interface.
    """
    providers: dict[ModelRole, ChatProvider] = {
        "agent": settings.AGENT_PROVIDER,
        "judge": settings.JUDGE_PROVIDER,
    }
    return _BUILDERS[providers[role]](role)
