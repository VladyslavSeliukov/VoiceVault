from modules.ai.embeddings import generate_embedding
from modules.obsidian.service import read_note_content
from modules.rag.schemas import RagContext
from modules.vector.qdrant import search_vectors


async def find_context(question: str) -> RagContext:
    """Find the notes closest to a question and read them for the prompt.

    A note that is indexed but missing or empty on disk is skipped, so `found`
    without `sources` means that the files are gone.

    Args:
        question: What the user asks.

    Returns:
        The found notes and their text; empty if nothing is similar enough.
    """
    vector = await generate_embedding(question)
    found = await search_vectors(vector)

    sources: list[str] = []
    parts: list[str] = []
    for filepath in found:
        content = await read_note_content(filepath)
        if content:
            sources.append(filepath)
            parts.append(f"--- Note: {filepath} ---\n{content}")

    return RagContext(found=found, sources=sources, text="\n\n".join(parts))
