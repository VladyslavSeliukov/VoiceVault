import pytest

from eval.dataset import load_dataset
from eval.environment import DATASET, VAULT
from eval.retrieval import SEARCH_LIMIT, measure, run_retrieval

pytestmark = pytest.mark.eval


async def test_retrieval() -> None:
    """Runs every search question and checks that the numbers can be trusted.

    Low metrics do not fail the test: this is a measurement. Only a broken run
    does, such as a search that finds nothing or returns other note names.
    """
    results = await run_retrieval(load_dataset(DATASET, VAULT))

    assert all(len(result.found) == SEARCH_LIMIT for result in results)
    assert measure(results).hit_at_5 > 0
