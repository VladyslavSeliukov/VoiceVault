import time
from collections.abc import Awaitable, Callable
from typing import cast

import httpx
import openai

from core.config import EmbeddingProvider, settings
from core.exceptions import VectorStorageError
from core.logger import logger
from core.metrics.definitions import AIMetrics
from modules.ai.azure import azure_embeddings


async def _embed_with_ollama(text: str) -> list[float]:
    """Return the vector the local model makes of a text."""
    payload = {
        "model": settings.EMBEDDING_MODEL,
        "prompt": text,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
    }
    async with httpx.AsyncClient(timeout=settings.OLLAMA_TIMEOUT_EMBEDDING) as client:
        response = await client.post(
            f"{settings.OLLAMA_API_BASE}/embeddings", json=payload
        )
        response.raise_for_status()
    return cast(list[float], response.json()["embedding"])


async def _embed_with_azure(text: str) -> list[float]:
    """Return the vector the model in Azure OpenAI makes of a text."""
    return await azure_embeddings().aembed_query(text)


_EMBEDDERS: dict[EmbeddingProvider, Callable[[str], Awaitable[list[float]]]] = {
    "ollama": _embed_with_ollama,
    "azure": _embed_with_azure,
}


def embedding_model_name() -> str:
    """Name the model that makes the vectors now, for reports and fingerprints.

    Returns:
        The local model, or the deployment in Azure.
    """
    if settings.EMBEDDING_PROVIDER == "azure":
        return f"azure/{settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT}"
    return settings.EMBEDDING_MODEL


def _count_error(provider: str, error_type: str) -> None:
    """Count a text that did not get its vector.

    Args:
        provider: Who was asked.
        error_type: Label of the error in the metric.
    """
    AIMetrics.OPERATION_ERRORS.labels(
        operation="embedding", provider=provider, error_type=error_type
    ).inc()


async def generate_embedding(text: str) -> list[float]:
    """Turn a text into a vector with the provider from the settings.

    Args:
        text: The markdown content or the question to vectorize.

    Returns:
        A list of floats representing the embedding vector.

    Raises:
        VectorStorageError: If the provider answers with an error, cannot be reached
            or anything else goes wrong.
    """
    provider = settings.EMBEDDING_PROVIDER
    try:
        start_time = time.perf_counter()
        vector = await _EMBEDDERS[provider](text)
        elapsed_time = time.perf_counter() - start_time
    except (httpx.HTTPStatusError, openai.APIStatusError) as e:
        _count_error(provider, "http_error")
        logger.exception(f"[{provider}] Embedding request got an error status code.")
        raise VectorStorageError(
            f"{provider} returned an error status code for embedding."
        ) from e
    except (httpx.RequestError, openai.APIConnectionError) as e:
        _count_error(provider, "network_error")
        logger.exception(f"[{provider}] Embedding request failed or timed out.")
        raise VectorStorageError(
            f"Network issue communicating with {provider} for embedding."
        ) from e
    except Exception as e:
        _count_error(provider, "unknown")
        logger.exception(f"[{provider}] Unexpected error during embedding generation.")
        raise VectorStorageError("Unexpected error during embedding generation.") from e

    AIMetrics.OPERATION_DURATION.labels(
        operation="embedding", provider=provider
    ).observe(elapsed_time)
    logger.info(f"[{provider}] Vector embedding generated in {elapsed_time:.2f}s.")
    return vector
