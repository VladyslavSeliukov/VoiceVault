from collections.abc import Callable, Generator
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from dotenv import load_dotenv
from langfuse import Langfuse
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

load_dotenv(".env.test", override=True)

pytest_plugins = ("pytest_asyncio",)


@pytest.fixture(autouse=True)
def isolate_filesystem(tmp_path: Path, monkeypatch: Any) -> Path:
    from core.config import settings

    obsidian_dir: Path = tmp_path / "obsidian"
    voices_dir: Path = tmp_path / "voices"

    for folder in [
        obsidian_dir,
        voices_dir,
        obsidian_dir / "Processed",
        obsidian_dir / "RAW",
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "OBSIDIAN_DIR", str(obsidian_dir))
    monkeypatch.setattr(settings, "VOICES_DIR", str(voices_dir))

    return tmp_path


@pytest.fixture
def traces(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[Callable[[], list[ReadableSpan]], None, None]:
    """Turn tracing on, with the real Langfuse client but without its server.

    The client gets a key and a provider of its own, since Langfuse keeps the clients
    of a process by their keys and shares the provider between them.

    Yields:
        Function that returns every step Langfuse would have got so far.
    """
    from core import tracing
    from core.config import settings

    exporter = InMemorySpanExporter()
    client = partial(Langfuse, span_exporter=exporter, tracer_provider=TracerProvider())
    monkeypatch.setattr(tracing, "Langfuse", client)
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", f"pk-{uuid4()}")
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", SecretStr("sk"))
    # Nothing listens there: scores do not go through the exporter.
    monkeypatch.setattr(settings, "LANGFUSE_HOST", "http://127.0.0.1:9")
    tracing.langfuse_client.cache_clear()

    def sent() -> list[ReadableSpan]:
        """Return the steps sent so far."""
        tracing.langfuse_client().flush()
        return list(exporter.get_finished_spans())

    yield sent
    tracing.langfuse_client().shutdown()
    tracing.langfuse_client.cache_clear()
