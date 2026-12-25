from datetime import date
from typing import Any

import pytest

from eval.dataset.schemas import EvalDataset
from eval.retrieval.schemas import FoundNote, RetrievalResult
from eval.retrieval.search import (
    SEARCH_LIMIT,
    apply_threshold,
    measure,
    run_retrieval,
    run_with_filters,
    search_case,
)
from modules.ai.tools.schemas import SearchNotesArgs
from modules.vector.schemas import NoteHit
from tests.helpers import eval_case

UNANSWERABLE = eval_case(id="none-dog", expected_notes=[], reference_facts=[])


@pytest.fixture
def search(mocker: Any) -> Any:
    """Replace the bot's search with two fixed hits.

    Returns:
        The mock, to look at the calls.
    """
    hits = [
        NoteHit(filepath="Tires.md", score=0.8),
        NoteHit(filepath="B.md", score=0.6),
    ]
    return mocker.patch("eval.retrieval.search.search_notes", return_value=hits)


def test_limit_matches_the_agent() -> None:
    """Verifies a new default of the agent's search tool is noticed here."""
    assert SearchNotesArgs.model_fields["limit"].default == SEARCH_LIMIT


async def test_search_case_keeps_order_and_scores(search: Any) -> None:
    """Verifies the question goes to the bot's search and nothing is reordered."""
    (case,) = EvalDataset.model_validate({"cases": [eval_case()]}).cases

    result = await search_case(case)

    search.assert_awaited_once_with(case.question, limit=SEARCH_LIMIT)
    assert result.case_id == case.id
    assert result.expected_notes == case.expected_notes
    assert result.retrieved_notes == ["Tires.md", "B.md"]
    assert [note.score for note in result.found] == [0.8, 0.6]


@pytest.mark.usefixtures("search")
async def test_only_search_questions_are_run() -> None:
    """Verifies questions for other tools are skipped and unanswerable ones kept."""
    cases = [
        eval_case(),
        UNANSWERABLE,
        eval_case(id="open-note", expected_tool="get_note"),
        eval_case(id="tags", expected_tool="list_tags", expected_notes=[]),
    ]

    results = await run_retrieval(EvalDataset.model_validate({"cases": cases}))

    assert [result.case_id for result in results] == ["brakes-cost", "none-dog"]


@pytest.mark.usefixtures("search")
async def test_metrics_leave_out_unanswerable_questions() -> None:
    """Verifies a question without an answer does not lower the scores."""
    cases = [eval_case(expected_notes=["Tires.md"]), UNANSWERABLE]
    results = await run_retrieval(EvalDataset.model_validate({"cases": cases}))

    metrics = measure(results)

    assert metrics.questions == 1
    assert metrics.hit_at_1 == 1


async def test_filtered_run_passes_expected_filters(search: Any) -> None:
    """Verifies only questions with filters are run, and the filters are used."""
    filters = {"tags": ["car"], "date_from": "2026-09-01", "date_to": "2026-09-30"}
    cases = [eval_case(), eval_case(id="service", expected_filters=filters)]
    dataset = EvalDataset.model_validate({"cases": cases})

    results = await run_with_filters(dataset)

    assert [result.case_id for result in results] == ["service"]
    search.assert_awaited_once_with(
        dataset.cases[1].question,
        tags=["car"],
        date_from=date(2026, 9, 1),
        date_to=date(2026, 9, 30),
        limit=SEARCH_LIMIT,
    )


def test_threshold_drops_only_lower_scores() -> None:
    """Verifies the cut keeps the order, the threshold itself and the original."""
    scores = {"a": 0.7, "b": 0.5, "c": 0.49}
    found = [FoundNote(filepath=name, score=score) for name, score in scores.items()]
    result = RetrievalResult(case_id="any", expected_notes=["c"], found=found)

    (cut,) = apply_threshold([result], 0.5)

    assert cut.retrieved_notes == ["a", "b"]
    assert cut.places == [None]
    assert result.places == [3]
