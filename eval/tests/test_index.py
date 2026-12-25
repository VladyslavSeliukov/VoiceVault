import pytest
from qdrant_client.models import VectorParams

from core.config import settings
from eval.dataset.loader import load_dataset
from eval.harness.environment import DATASET, EVAL_COLLECTION, NOTES_COUNT, VAULT
from modules.ai.tools.core import search_notes
from modules.vector.qdrant import qdrant_client

pytestmark = pytest.mark.eval


async def test_collection_holds_every_note() -> None:
    """Verifies the run starts from all notes with vectors of the configured size."""
    info = await qdrant_client.get_collection(EVAL_COLLECTION)

    vectors = info.config.params.vectors
    assert info.points_count == NOTES_COUNT
    assert isinstance(vectors, VectorParams)
    assert vectors.size == settings.QDRANT_VECTOR_SIZE


async def test_search_reads_the_eval_collection() -> None:
    """Verifies the application's own search is pointed at the eval notes."""
    dataset = load_dataset(DATASET, VAULT)
    names = {path.name for path in (VAULT / "Processed").glob("*.md")}

    hits = await search_notes(dataset.cases[0].question)

    assert hits
    assert {hit.filepath for hit in hits} <= names
