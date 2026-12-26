from unittest.mock import AsyncMock

import pytest
from pytest_mock import MockerFixture

from core.config import settings
from modules.ai.budget import CUT_MARK, estimate_tokens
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


@pytest.fixture
def transcripts(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, notes: dict[str, str]
) -> dict[str, str]:
    """Turn small-to-big on and replace the raw transcripts.

    Returns:
        Text of the transcripts by note text; a missing one reads as None.
    """
    monkeypatch.setattr(settings, "RAG_SMALL_TO_BIG", True)
    texts = {notes["Gym.md"]: "Squats with Anna", notes["Diet.md"]: "No cake"}
    mocker.patch("modules.rag.transcripts.read_raw_transcript", side_effect=texts.get)
    return texts


@pytest.mark.usefixtures("notes")
async def test_searches_with_the_question(embed: AsyncMock, search: AsyncMock) -> None:
    """The vector of the question itself is what the search gets."""
    await find_context("What did I train?")

    embed.assert_awaited_once_with("What did I train?")
    search.assert_awaited_once_with([0.1])


@pytest.mark.usefixtures("embed", "search", "notes")
async def test_missing_note_is_skipped(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Readable notes keep the search order; a missing one is only in `found`.

    With small-to-big off the prompt is the notes alone, transcripts are not read.
    """
    monkeypatch.setattr(settings, "RAG_SMALL_TO_BIG", False)
    read = mocker.patch("modules.rag.transcripts.read_raw_transcript")

    context = await find_context("question")

    assert context == RagContext(
        found=["Gym.md", "Gone.md", "Diet.md"],
        sources=["Gym.md", "Diet.md"],
        text="--- Note: Gym.md ---\nLeg day\n\n--- Note: Diet.md ---\nNo sugar",
    )
    read.assert_not_called()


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


@pytest.mark.usefixtures("embed", "search", "transcripts")
async def test_transcripts_follow_their_notes() -> None:
    """Each transcript stands under its own note; the sources stay the notes."""
    context = await find_context("question")

    assert context.sources == ["Gym.md", "Diet.md"]
    assert context.text == (
        "--- Note: Gym.md ---\nLeg day\n\nFull transcript:\nSquats with Anna\n\n"
        "--- Note: Diet.md ---\nNo sugar\n\nFull transcript:\nNo cake"
    )


@pytest.mark.usefixtures("embed", "search")
async def test_note_without_transcript_is_used_alone(
    transcripts: dict[str, str],
) -> None:
    """An old note still answers, and the other one keeps its transcript."""
    del transcripts["Leg day"]

    context = await find_context("question")

    assert context.text == (
        "--- Note: Gym.md ---\nLeg day\n\n"
        "--- Note: Diet.md ---\nNo sugar\n\nFull transcript:\nNo cake"
    )


@pytest.mark.usefixtures("embed", "search")
async def test_long_transcripts_leave_the_reserve_free(
    transcripts: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The transcript is cut, the notes are not, and the answer has its room."""
    monkeypatch.setattr(settings, "LLM_NUM_CTX", 1000)
    monkeypatch.setattr(settings, "RAG_RESERVED_TOKENS", 400)
    transcripts["Leg day"] = "squats " * 2000

    text = (await find_context("question")).text

    assert "Leg day" in text
    assert "No sugar\n\nFull transcript:\nNo cake" in text
    assert text.count(CUT_MARK) == 1
    # Headings are not in the budget, the reserve covers them.
    assert 550 < estimate_tokens(text) < 650


@pytest.mark.usefixtures("embed", "search", "transcripts")
async def test_no_room_leaves_only_the_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A window smaller than the reserve gives the prompt without transcripts."""
    monkeypatch.setattr(settings, "LLM_NUM_CTX", 500)
    monkeypatch.setattr(settings, "RAG_RESERVED_TOKENS", 1000)

    text = (await find_context("question")).text

    assert text == "--- Note: Gym.md ---\nLeg day\n\n--- Note: Diet.md ---\nNo sugar"
