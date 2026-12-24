import hashlib
import inspect

from sqlalchemy import delete, func, select

from core.config import settings
from core.db import AsyncSessionLocal
from core.logger import logger
from eval.environment import EVAL_COLLECTION, EVAL_DATABASE, VAULT
from models.note_index import NoteIndex
from models.tag import Tag
from modules.ai import embeddings
from modules.obsidian import frontmatter
from modules.vector import qdrant, sync

FINGERPRINT_KEY = "eval_fingerprint"
NOTES = VAULT / "Processed"


def index_fingerprint() -> str:
    """Hash everything the stored vectors and payloads depend on.

    Returns:
        A hash that changes with the notes, the embedding settings or the code
        that indexes notes.
    """
    parts = [
        settings.EMBEDDING_MODEL,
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
    if not await qdrant.qdrant_client.collection_exists(EVAL_COLLECTION):
        return None
    info = await qdrant.qdrant_client.get_collection(EVAL_COLLECTION)
    return (info.config.metadata or {}).get(FINGERPRINT_KEY)


async def prepare_database() -> None:
    """Reset the eval database: no sync records, only the tags the notes use.

    Raises:
        RuntimeError: If the connected database is not the eval one.
    """
    tags = {
        tag
        for path in NOTES.glob("*.md")
        for tag in frontmatter.parse_note(path.read_text(encoding="utf-8")).meta.tags
    }
    async with AsyncSessionLocal() as session:
        database = await session.scalar(select(func.current_database()))
        if database != EVAL_DATABASE:
            raise RuntimeError(
                f"Refusing to clear '{database}': the eval suite may only touch "
                f"'{EVAL_DATABASE}'"
            )
        await session.execute(delete(NoteIndex))
        await session.execute(delete(Tag))
        session.add_all(Tag(name=tag) for tag in sorted(tags))
        await session.commit()


async def ensure_index() -> bool:
    """Index the eval vault, unless the collection is already up to date.

    Embedding all notes takes about a minute, so vectors are kept between runs.
    The fingerprint is saved last: an interrupted run is repeated from scratch.
    Call `prepare_database` first, or `sync_vault` will skip notes it has seen.

    Returns:
        True if the notes were indexed, False if the stored vectors were reused.

    Raises:
        RuntimeError: If some notes were not indexed. `sync_vault` only logs
            failures of single files, and a missing note would quietly lower
            every metric.
    """
    fingerprint = index_fingerprint()
    if await _stored_fingerprint() == fingerprint:
        logger.info("[eval] The index is up to date")
        return False

    client = qdrant.qdrant_client
    await client.delete_collection(EVAL_COLLECTION)
    await sync.sync_vault(VAULT, EVAL_COLLECTION)

    indexed = (await client.count(EVAL_COLLECTION, exact=True)).count
    expected = len(list(NOTES.glob("*.md")))
    if indexed != expected:
        raise RuntimeError(f"Indexed {indexed} of {expected} eval notes, see the log")
    await client.update_collection(
        EVAL_COLLECTION, metadata={FINGERPRINT_KEY: fingerprint}
    )
    return True
