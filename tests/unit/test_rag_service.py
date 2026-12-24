from unittest.mock import AsyncMock

import pytest
from pytest_mock import MockerFixture

from modules.rag.schemas import RagContext
from modules.rag.service import find_context


@pytest.fixture
def embed(mocker: MockerFixture) -> AsyncMock:
    """Replace the embedding model.

    Returns:
        Mock that turns any text into the same vector.
    """
    return mocker.patch("modules.rag.service.generate_embedding", return_value=[0.1])


@pytest.fixture
def search(mocker: MockerFixture) -> AsyncMock:
    """Replace the vector search.

    Returns:
        Mock that finds three notes.
    """
    return mocker.patch(
        "modules.rag.service.search_vectors",
        return_value=["Gym.md", "Gone.md", "Diet.md"],
    )


@pytest.fixture
def notes(mocker: MockerFixture) -> dict[str, str]:
    """Replace the vault folder.

    Returns:
        Text of the notes by path; a path that is not there reads as missing.
    """
    texts = {"Gym.md": "Leg day", "Diet.md": "No sugar"}
    mocker.patch("modules.rag.service.read_note_content", side_effect=texts.get)
    return texts


async def test_searches_with_the_question(
    embed: AsyncMock, search: AsyncMock, notes: dict[str, str]
) -> None:
    """The vector of the question itself is what the search gets."""
    await find_context("What did I train?")

    embed.assert_awaited_once_with("What did I train?")
    search.assert_awaited_once_with([0.1])


@pytest.mark.usefixtures("embed", "search")
async def test_missing_note_is_skipped(notes: dict[str, str]) -> None:
    """Readable notes keep the search order; a missing one is only in `found`."""
    context = await find_context("question")

    assert context == RagContext(
        found=["Gym.md", "Gone.md", "Diet.md"],
        sources=["Gym.md", "Diet.md"],
        text="--- Note: Gym.md ---\nLeg day\n\n--- Note: Diet.md ---\nNo sugar",
    )


@pytest.mark.usefixtures("embed", "search")
async def test_empty_note_is_skipped(notes: dict[str, str]) -> None:
    """An empty file gives the model nothing, so it is not a source."""
    notes["Gym.md"] = ""

    context = await find_context("question")

    assert context.sources == ["Diet.md"]


@pytest.mark.usefixtures("embed", "search")
async def test_all_files_missing(notes: dict[str, str]) -> None:
    """Found notes without files differ from a search that found nothing."""
    notes.clear()

    context = await find_context("question")

    assert context.found
    assert not context.sources
    assert context.text == ""


@pytest.mark.usefixtures("embed", "notes")
async def test_nothing_found(search: AsyncMock) -> None:
    """A search without results gives an empty context."""
    search.return_value = []

    assert await find_context("question") == RagContext(found=[], sources=[], text="")
