import asyncio
from functools import cache
from typing import Any

from langchain_core.runnables import RunnableConfig
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langfuse.span_filter import is_langfuse_span

from core.config import settings
from core.logger import logger


@cache
def langfuse_client() -> Langfuse:
    """Start the client that sends the traces in the background.

    It starts with the first traced run, so a process that traces nothing has no
    client, and nobody has to remember to start one. The handlers find it by the
    public key.

    Only the steps of our runs are sent. By default Langfuse also takes those of
    other libraries, and FastMCP adds one for every tool call it serves.

    Returns:
        The client every run of this process shares.
    """
    logger.warning(
        f"[tracing] Questions, notes and answers are sent to {settings.LANGFUSE_HOST}"
    )
    secret = settings.LANGFUSE_SECRET_KEY
    return Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=secret.get_secret_value() if secret else None,
        base_url=settings.LANGFUSE_HOST,
        environment=settings.ENVIRONMENT,
        should_export_span=is_langfuse_span,
    )


def trace_config(
    session_id: str, *, user_id: str | None, tags: list[str]
) -> RunnableConfig:
    """Build the part of a run's config that sends the run to Langfuse.

    The handler is a new one for every run: it keeps the state of the run it
    follows, and a shared one would mix up runs that go at the same time.

    Args:
        session_id: What Langfuse groups the runs of one conversation by.
        user_id: Who asked, or None if that is not known.
        tags: Labels to filter the runs by.

    Returns:
        The handler with its metadata, or an empty config if tracing is off.
    """
    if not settings.LANGFUSE_ENABLED:
        return {}

    langfuse_client()
    metadata: dict[str, Any] = {
        "langfuse_session_id": session_id,
        "langfuse_tags": tags,
    }
    if user_id is not None:
        metadata["langfuse_user_id"] = user_id
    return {
        "callbacks": [CallbackHandler(public_key=settings.LANGFUSE_PUBLIC_KEY)],
        "metadata": metadata,
    }


async def stop_tracing() -> None:
    """Send what is still in memory and stop the client, if there is one.

    Steps are sent in batches, so without this the last runs of a process could be
    lost. The client waits for the network, hence the thread. If Langfuse does not
    answer, it gives up after 5 seconds per batch.
    """
    if langfuse_client.cache_info().currsize:
        await asyncio.to_thread(langfuse_client().shutdown)
