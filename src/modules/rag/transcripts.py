from core.logger import logger
from modules.ai.budget import fit_texts
from modules.obsidian.service import read_raw_transcript


async def add_transcripts(notes: list[str], max_tokens: int) -> list[str]:
    """Put the raw transcript of each note below the note.

    The notes are never cut: they hold the date, the tags and the main points,
    which transcripts do not have.

    Args:
        notes: Full texts of the notes.
        max_tokens: Most tokens all the transcripts may take together.

    Returns:
        The notes in the same order. A note without a transcript, or without
        room for it, stays as it was.
    """
    transcripts = [await read_raw_transcript(note) or "" for note in notes]
    fitted = fit_texts(transcripts, max_tokens)

    cut = sum(
        before != after for before, after in zip(transcripts, fitted, strict=True)
    )
    logger.info(f"[rag] Transcripts: {sum(map(bool, fitted))} added, {cut} cut")
    return [
        f"{note.rstrip()}\n\nFull transcript:\n{transcript}" if transcript else note
        for note, transcript in zip(notes, fitted, strict=True)
    ]
