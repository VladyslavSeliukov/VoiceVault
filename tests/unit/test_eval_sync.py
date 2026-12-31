from types import SimpleNamespace
from typing import Any

import pytest
from langfuse.api import DatasetStatus

from eval.dataset.schemas import NO_ANSWER_FACT, EvalCase
from eval.experiments.sync import SyncResult, item_id, sync_dataset
from tests.helpers import eval_case


class FakeLangfuse:
    """Keeps a dataset the way Langfuse does: an item with a known ID is replaced.

    Attributes:
        items: Items by ID, the archived ones included.
        writes: How many items were written.
    """

    def __init__(self) -> None:
        """Start with an empty dataset."""
        self.items: dict[str, dict[str, Any]] = {}
        self.writes = 0

    def create_dataset(self, **_: Any) -> None:
        """Do nothing: the dataset is always there."""

    def create_dataset_item(self, *, dataset_name: str, id: str, **item: Any) -> None:
        """Add or replace an item.

        Args:
            dataset_name: Ignored.
            id: ID of the item.
            **item: Its fields.
        """
        self.writes += 1
        self.items[id] = item

    def get_dataset(self, name: str) -> SimpleNamespace:
        """Return the active items, like Langfuse.

        Args:
            name: Ignored.

        Returns:
            Object with the items.
        """
        active = [
            SimpleNamespace(id=key, **item)
            for key, item in self.items.items()
            if item["status"] == DatasetStatus.ACTIVE
        ]
        return SimpleNamespace(items=active)


@pytest.fixture
def langfuse() -> Any:
    """Empty Langfuse project.

    Returns:
        The fake client.
    """
    return FakeLangfuse()


def _cases(*ids: str, **changes: Any) -> list[EvalCase]:
    """Build questions that differ only in their IDs.

    Args:
        *ids: IDs of the questions.
        **changes: Fields to replace in all of them.

    Returns:
        The questions.
    """
    return [EvalCase.model_validate(eval_case(id=one, **changes)) for one in ids]


def test_first_upload_adds_every_question(langfuse: Any) -> None:
    """The judge's facts and the fields to filter by are in the item."""
    assert sync_dataset(langfuse, _cases("brakes", "tires")) == SyncResult(2, 0, 0, 0)

    item = langfuse.items[item_id("brakes")]
    assert item["input"] == "How much were the new brakes?"
    assert item["expected_output"] == ["$4,200"]
    assert item["metadata"] == {
        "case_id": "brakes",
        "kind": "processed",
        "group": "first",
        "expected_notes": ["Brakes.md"],
    }


def test_second_upload_changes_nothing(langfuse: Any) -> None:
    """There are no duplicates and no new version of the dataset."""
    sync_dataset(langfuse, _cases("brakes", "tires"))

    assert sync_dataset(langfuse, _cases("brakes", "tires")) == SyncResult(0, 0, 0, 2)
    assert (len(langfuse.items), langfuse.writes) == (2, 2)


def test_only_a_changed_question_is_sent_again(langfuse: Any) -> None:
    """The item keeps its ID, so its earlier results stay with it."""
    sync_dataset(langfuse, _cases("brakes", "tires"))
    changed = [*_cases("brakes", question="What did the brakes cost?")]

    result = sync_dataset(langfuse, [*changed, *_cases("tires")])

    assert result == SyncResult(0, 1, 0, 1)
    assert langfuse.items[item_id("brakes")]["input"] == "What did the brakes cost?"


def test_removed_question_is_archived_and_can_come_back(langfuse: Any) -> None:
    """An experiment must not ask what is no longer in the repository."""
    sync_dataset(langfuse, _cases("brakes", "tires"))

    assert sync_dataset(langfuse, _cases("tires")) == SyncResult(0, 0, 1, 1)
    assert [item.id for item in langfuse.get_dataset("").items] == [item_id("tires")]
    assert langfuse.items[item_id("brakes")]["input"]

    assert sync_dataset(langfuse, _cases("brakes", "tires")) == SyncResult(1, 0, 0, 1)
    assert len(langfuse.get_dataset("").items) == 2


def test_question_without_an_answer_expects_a_refusal(langfuse: Any) -> None:
    """The interface shows what the judge looks for, not an empty list."""
    sync_dataset(langfuse, _cases("dog", expected_notes=[], reference_facts=[]))

    assert langfuse.items[item_id("dog")]["expected_output"] == [NO_ANSWER_FACT]
