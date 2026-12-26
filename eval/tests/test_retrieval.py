import pytest

from eval.dataset.loader import load_dataset
from eval.harness.environment import DATASET, RESULTS, VAULT
from eval.harness.report import save_report
from eval.retrieval.report import build_report, format_table
from eval.retrieval.search import SEARCH_LIMIT, measure, run_retrieval, run_with_filters

pytestmark = pytest.mark.eval


async def test_retrieval(label: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Measures the search, prints the metrics and saves them.

    Low metrics do not fail the test: this is a measurement. Only a broken run
    does, such as a search that finds nothing or returns other note names, and
    then nothing is saved. With filters fewer notes are fine: a month may hold
    only a few.
    """
    dataset = load_dataset(DATASET, VAULT).without_group("third")

    results = await run_retrieval(dataset)
    filtered_results = await run_with_filters(dataset)

    assert all(len(result.found) == SEARCH_LIMIT for result in results)
    assert all(result.found for result in filtered_results)
    assert measure(results).hit_at_5 > 0
    assert measure(filtered_results).hit_at_5 > 0

    second_group = {case.id for case in dataset.cases if case.group == "second"}
    report = build_report(results, filtered_results, second_group)
    path = save_report(report, RESULTS, "retrieval", label)
    with capsys.disabled():
        print(f"\n\n{format_table(report.variants)}\n\nSaved to {path}")
