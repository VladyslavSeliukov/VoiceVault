from core.config import settings
from modules.ai.budget import estimate_tokens
from modules.ai.embeddings import generate_embedding
from modules.obsidian.service import read_note_content
from modules.rag.schemas import RagContext
from modules.rag.transcripts import add_transcripts
from modules.vector.qdrant import search_vectors


def _room_for_transcripts(notes: list[str]) -> int:
    """Count the tokens of the context window that the notes leave free.

    Args:
        notes: Full texts of the notes that go into the prompt.

    Returns:
        The estimate; negative if the notes alone take too much.
    """
    taken = sum(estimate_tokens(note) for note in notes)
    return settings.LLM_NUM_CTX - settings.RAG_RESERVED_TOKENS - taken


async def find_context(question: str) -> RagContext:
    """Find the notes closest to a question and read them for the prompt.

    A note that is indexed but missing or empty on disk is skipped, so `found`
    without `sources` means that the files are gone.

    With RAG_SMALL_TO_BIG the search still compares the question with the short
    processed notes, but the prompt also gets the transcripts they were made from.

    Args:
        question: What the user asks.

    Returns:
        The found notes and their text; empty if nothing is similar enough.
    """
    vector = await generate_embedding(question)
    found = await search_vectors(vector)

    sources: list[str] = []
    notes: list[str] = []
    for filepath in found:
        content = await read_note_content(filepath)
        if content:
            sources.append(filepath)
            notes.append(content)

    if settings.RAG_SMALL_TO_BIG:
        notes = await add_transcripts(notes, _room_for_transcripts(notes))

    text = "\n\n".join(
        f"--- Note: {filepath} ---\n{note}"
        for filepath, note in zip(sources, notes, strict=True)
    )
    return RagContext(found=found, sources=sources, text=text)
