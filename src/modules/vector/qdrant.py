import uuid
from datetime import datetime

from qdrant_client import AsyncQdrantClient, models

from core.config import settings
from core.exceptions import VectorStorageError
from core.logger import logger
from modules.vector.schemas import NoteHit, NoteVector

qdrant_client = AsyncQdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)


async def init_qdrant(collection_name: str) -> None:
    """Initialize a Qdrant vector database collection.

    Checks if the given collection exists on the Qdrant server. If not,
    creates a new collection using the vector dimensions and distance metric
    (Cosine) defined in the application environment settings. Then ensures the
    payload indexes used by filtered search exist ('tags' as keyword,
    'created_at' as datetime); this is idempotent, so existing collections
    created before the indexes were introduced get them too.

    Args:
        collection_name: Collection to create or bring up to date.

    Raises:
        VectorStorageError: If initializing the collection or its indexes fails.
    """
    try:
        exists = await qdrant_client.collection_exists(collection_name)

        if not exists:
            await qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=settings.QDRANT_VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )
            logger.info(f"[qdrant] Created collection '{collection_name}'")

        await qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name="tags",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        await qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name="created_at",
            field_schema=models.PayloadSchemaType.DATETIME,
        )
    except Exception as e:
        logger.exception("[qdrant] Failed to initialize Qdrant collection.")
        raise VectorStorageError("Failed to initialize Qdrant collection.") from e


async def is_collection_empty(collection_name: str) -> bool:
    """Tell whether a collection holds no notes at all.

    Args:
        collection_name: An existing collection.

    Returns:
        True if there is nothing to find in it.

    Raises:
        VectorStorageError: If Qdrant does not answer.
    """
    try:
        return (await qdrant_client.count(collection_name, exact=True)).count == 0
    except Exception as e:
        logger.exception("[qdrant] Failed to count the notes of a collection.")
        raise VectorStorageError("Failed to count the notes of a collection.") from e


async def upsert_note_vector(collection_name: str, note: NoteVector) -> None:
    """Insert or update a vectorized note in the Qdrant database.

    Generates a deterministic UUID based on the file path (using UUID5).
    This ensures that subsequent modifications to the same file overwrite
    its existing vector rather than creating duplicates. The file path and
    note metadata are stored in the payload, so search results map back to
    the original file and can be filtered by tags and creation date.

    Args:
        collection_name: The collection to write the vector to.
        note: The note's vector and the metadata to store with it.

    Raises:
        VectorStorageError: If the operation to insert or update the vector in the
        Qdrant database fails.
    """
    point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, note.filepath))

    try:
        await qdrant_client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=note.vector,
                    payload={
                        "filepath": note.filepath,
                        "tags": note.tags,
                        "created_at": note.created_at.isoformat(),
                        "note_type": note.note_type,
                        "snippet": note.snippet,
                    },
                )
            ],
        )
    except Exception as e:
        logger.exception(f"[qdrant] Failed to upsert vector for '{note.filepath}'.")
        raise VectorStorageError(
            f"Failed to upsert vector for '{note.filepath}'."
        ) from e


async def search_vectors(
    query_vector: list[float],
    limit: int | None = None,
    score_threshold: float | None = None,
) -> list[str]:
    """Executes a semantic vector search against the Qdrant database.

    Queries the configured collection for points that are semantically closest
    to the provided query vector using cosine similarity. Dynamically applies
    search limits and minimum score thresholds, falling back to the global
    environment settings if specific overrides are not provided. Extracts and
    returns the 'filepath' from the payload of the matching points.

    Args:
        query_vector (list[float]): The numerical embedding array representing
            the user's search query.
        limit (int | None, optional): The maximum number of results to retrieve.
            Defaults to None (uses settings.QDRANT_SEARCH_LIMIT).
        score_threshold (float | None, optional): The minimum similarity score
            required for a match to be considered relevant. Defaults to None
            (uses settings.QDRANT_SCORE_THRESHOLD).

    Returns:
        list[str]: A list of relative file paths corresponding to the notes
            that semantically match the query.

    Raises:
        VectorStorageError: If the semantic vector search fails due to a database or
        network error.
    """
    actual_limit = limit if limit is not None else settings.QDRANT_SEARCH_LIMIT
    actual_threshold = (
        score_threshold
        if score_threshold is not None
        else settings.QDRANT_SCORE_THRESHOLD
    )

    try:
        response = await qdrant_client.query_points(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            query=query_vector,
            limit=actual_limit,
            score_threshold=actual_threshold,
            with_payload=True,
        )

        filepaths: list[str] = []
        for point in response.points:
            if point.payload and "filepath" in point.payload:
                filepaths.append(str(point.payload["filepath"]))

        return filepaths
    except Exception as e:
        logger.exception("[qdrant] Failed to execute vector search.")
        raise VectorStorageError("Failed to execute vector search.") from e


async def search_notes(
    query_vector: list[float],
    tags: list[str] | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    limit: int = 5,
) -> list[NoteHit]:
    """Run a semantic search restricted by note tags and creation date.

    Filters are applied by Qdrant before ranking, so `limit` counts only notes
    that match them. Unlike `search_vectors`, no score threshold is applied:
    the caller (the agent) decides what is relevant.

    Args:
        query_vector: Embedding of the user's query.
        tags: Keep notes that have at least one of these tags. None or empty
            disables the tag filter.
        date_from: Inclusive lower bound for the note creation time.
        date_to: Exclusive upper bound for the note creation time.
        limit: Maximum number of hits to return.

    Returns:
        Matching notes ordered by similarity, best first.

    Raises:
        VectorStorageError: If the search request to Qdrant fails.
    """
    conditions: list[models.Condition] = []
    if tags:
        conditions.append(
            models.FieldCondition(key="tags", match=models.MatchAny(any=tags))
        )
    if date_from or date_to:
        conditions.append(
            models.FieldCondition(
                key="created_at",
                range=models.DatetimeRange(gte=date_from, lt=date_to),
            )
        )

    try:
        response = await qdrant_client.query_points(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            query=query_vector,
            query_filter=models.Filter(must=conditions) if conditions else None,
            limit=limit,
            with_payload=True,
        )
    except Exception as e:
        logger.exception("[qdrant] Failed to execute filtered note search.")
        raise VectorStorageError("Failed to execute filtered note search.") from e

    return [
        NoteHit.model_validate({**(point.payload or {}), "score": point.score})
        for point in response.points
    ]
