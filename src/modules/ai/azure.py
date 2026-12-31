from collections.abc import Awaitable, Callable
from functools import cache

from azure.identity.aio import DefaultAzureCredential, get_bearer_token_provider
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from core.config import settings

# What the token is for: any Azure AI resource the identity has a role on.
_TOKEN_SCOPE = "https://cognitiveservices.azure.com/.default"
_MAX_RETRIES = 2


@cache
def _credential() -> DefaultAzureCredential:
    """Find out who this process is in Azure, once for all clients.

    Inside Azure it is the managed identity of the service, on a developer's machine
    the account of "az login".

    Returns:
        The credential; it asks for a token only when one is needed.
    """
    return DefaultAzureCredential()


def _token_provider() -> Callable[[], Awaitable[str]] | None:
    """Choose how the clients sign in.

    Returns:
        A function that gives a fresh token for every request, or None if there is a
        key, which then is used instead.
    """
    if settings.AZURE_OPENAI_API_KEY:
        return None
    return get_bearer_token_provider(_credential(), _TOKEN_SCOPE)


def build_azure_chat() -> AzureChatOpenAI:
    """Build the chat model deployed in Azure OpenAI.

    Returns:
        A configured chat model. It can only be used asynchronously without a key.
    """
    return AzureChatOpenAI(
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        openai_api_version=settings.AZURE_OPENAI_API_VERSION,
        deployment_name=settings.AZURE_OPENAI_DEPLOYMENT,
        openai_api_key=settings.AZURE_OPENAI_API_KEY,
        azure_ad_async_token_provider=_token_provider(),
        request_timeout=settings.OLLAMA_TIMEOUT_LLM,
        max_retries=_MAX_RETRIES,
    )


@cache
def azure_embeddings() -> AzureOpenAIEmbeddings:
    """Build the embedding model deployed in Azure OpenAI.

    The client is kept, so notes that are indexed one after another share a connection.

    Returns:
        A model whose vectors have the size of the Qdrant collection.
    """
    return AzureOpenAIEmbeddings(
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        openai_api_version=settings.AZURE_OPENAI_API_VERSION,
        deployment=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        openai_api_key=settings.AZURE_OPENAI_API_KEY,
        azure_ad_async_token_provider=_token_provider(),
        dimensions=settings.QDRANT_VECTOR_SIZE,
        request_timeout=settings.OLLAMA_TIMEOUT_EMBEDDING,
        max_retries=_MAX_RETRIES,
        # Otherwise the text is cut into tokens here, with a vocabulary that is
        # downloaded from the internet at the first request.
        check_embedding_ctx_length=False,
    )


async def close_azure() -> None:
    """Close the connection that tokens are fetched over, if there is one."""
    if _credential.cache_info().currsize:
        await _credential().close()
        _credential.cache_clear()
