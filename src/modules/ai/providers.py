from collections.abc import Callable
from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from core.config import ChatProvider, settings
from core.exceptions import LLMConfigurationError

ModelRole = Literal["agent", "judge"]


def _build_ollama() -> ChatOllama:
    return ChatOllama(
        model=settings.LLM_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        reasoning=False,
        num_ctx=settings.LLM_NUM_CTX,
        keep_alive=settings.OLLAMA_KEEP_ALIVE,
        client_kwargs={"timeout": settings.OLLAMA_TIMEOUT_LLM},
    )


def _build_anthropic() -> ChatAnthropic:
    """Build a Claude chat model from settings.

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
    )


_BUILDERS: dict[ChatProvider, Callable[[], BaseChatModel]] = {
    "ollama": _build_ollama,
    "anthropic": _build_anthropic,
}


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
    return _BUILDERS[providers[role]]()
