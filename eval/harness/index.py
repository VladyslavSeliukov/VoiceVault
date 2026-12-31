import hashlib
import inspect

from sqlalchemy import delete, func, select

from core.config import settings
from core.db import AsyncSessionLocal
from core.logger import logger
from eval.harness.environment import EVAL_COLLECTION, EVAL_DATABASE, NOTES_COUNT, VAULT
from models.note_index import NoteIndex
from models.tag import Tag
from modules.ai import embeddings
from modules.obsidian import frontmatter
from modules.vector import qdrant, sync
from modules.vector.qdrant import qdrant_client

FINGERPRINT_KEY = "eval_fingerprint"
NOTES = VAULT / "Processed"


def index_fingerprint() -> str:
    """Hash everything the stored vectors and payloads depend on.

    Returns:
        A hash that changes with the notes, the embedding settings or the code
        that indexes notes.
    """
    parts = [
        embeddings.embedding_model_name(),
        str(settings.QDRANT_VECTOR_SIZE),
        str(settings.NOTE_SNIPPET_MAX_CHARS),
        *(inspect.getsource(m) for m in (sync, qdrant, embeddings, frontmatter)),
    ]
    for path in sorted(NOTES.glob("*.md")):
        parts += [path.name, path.read_text(encoding="utf-8")]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


async def _stored_fingerprint() -> str | None:
    """Read the fingerprint the collection was built with.

    Returns:
        The fingerprint, or None if the collection is missing or was not finished.
    """
    if not await qdrant_client.collection_exists(EVAL_COLLECTION):
        return None
    info = await qdrant_client.get_collection(EVAL_COLLECTION)
    return (info.config.metadata or {}).get(FINGERPRINT_KEY)


async def _is_index_ready(fingerprint: str) -> bool:
    """Tell whether the stored vectors can be measured as they are.

    Args:
        fingerprint: Hash the collection must have been built with.

    Returns:
        True if nothing has changed since indexing and no note is missing.
    """
    if await _stored_fingerprint() != fingerprint:
        return False
    return await _count_notes() == NOTES_COUNT


async def _count_notes() -> int:
    """Count the notes in the eval collection.

    Returns:
        Exact number of points.
    """
    return (await qdrant_client.count(EVAL_COLLECTION, exact=True)).count


def _used_tags() -> set[str]:
    """Collect the tags of all notes in the eval vault.

    Returns:
        Tag names, each once.
    """
    return {
        tag
        for path in NOTES.glob("*.md")
        for tag in frontmatter.parse_note(path.read_text(encoding="utf-8")).meta.tags
    }


async def _reset_database() -> None:
    """Drop all sync records and leave only the tags the notes use.

    Raises:
        RuntimeError: If the connected database is not the eval one.
    """
    async with AsyncSessionLocal() as session:
        database = await session.scalar(select(func.current_database()))
        if database != EVAL_DATABASE:
            raise RuntimeError(
                f"Refusing to clear '{database}': the eval suite may only touch "
                f"'{EVAL_DATABASE}'"
            )
        await session.execute(delete(NoteIndex))
        await session.execute(delete(Tag))
        session.add_all(Tag(name=tag) for tag in sorted(_used_tags()))
        await session.commit()


async def _rebuild_collection(fingerprint: str) -> None:
    """Index all notes into a new collection.

    The fingerprint is saved last, so an interrupted run is repeated from scratch.

    Args:
        fingerprint: Hash to store with the collection.

    Raises:
        RuntimeError: If some notes were not indexed. `sync_vault` only logs
            failures of single files, and a missing note would quietly lower
            every metric.
    """
    await qdrant_client.delete_collection(EVAL_COLLECTION)
    await sync.sync_vault(VAULT, EVAL_COLLECTION)

    indexed = await _count_notes()
    if indexed != NOTES_COUNT:
        raise RuntimeError(
            f"Indexed {indexed} of {NOTES_COUNT} eval notes, see the log"
        )
    await qdrant_client.update_collection(
        EVAL_COLLECTION, metadata={FINGERPRINT_KEY: fingerprint}
    )


async def prepare_eval_data() -> bool:
    """Reset the eval database and index the vault if the stored index is not usable.

    Embedding all notes takes about a minute, so vectors are kept until something
    changes or a note is missing.

    Returns:
        True if the notes were indexed, False if the stored vectors were reused.
    """
    await _reset_database()

    fingerprint = index_fingerprint()
    if await _is_index_ready(fingerprint):
        logger.info("[eval] The index is up to date")
        return False

    await _rebuild_collection(fingerprint)
    return True
