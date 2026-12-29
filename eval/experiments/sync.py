"""Uploads the questions to a Langfuse dataset: python -m eval.experiments.sync."""

from collections.abc import Sequence
from typing import Any, NamedTuple

from dotenv import load_dotenv
from langfuse import Langfuse
from langfuse.api import DatasetStatus

from eval.dataset.loader import load_dataset
from eval.dataset.schemas import NO_ANSWER_FACT, EvalCase
from eval.harness.environment import DATASET, EVAL_DIR, VAULT

DATASET_NAME = "voicevault-questions"

# Made by a call, because mypy takes the members of this generated enum for text.
ACTIVE = DatasetStatus("ACTIVE")
ARCHIVED = DatasetStatus("ARCHIVED")


class SyncResult(NamedTuple):
    """How many questions of each kind an upload had."""

    added: int
    updated: int
    archived: int
    unchanged: int


def item_id(case_id: str) -> str:
    """Name the dataset item of a question.

    The name of the dataset is a part of it, because Langfuse does not let two datasets
    share an ID.

    Args:
        case_id: ID of the question.

    Returns:
        The same ID every time, so a repeated upload replaces the item.
    """
    return f"{DATASET_NAME}:{case_id}"


def _to_item(case: EvalCase) -> dict[str, Any]:
    """Describe a question the way Langfuse keeps it.

    Args:
        case: The question.

    Returns:
        The fields of the item; the metadata is for filters in the interface.
    """
    return {
        "input": case.question,
        "expected_output": case.reference_facts or [NO_ANSWER_FACT],
        "metadata": {
            "case_id": case.id,
            "kind": case.kind,
            "group": case.group,
            "expected_notes": case.expected_notes,
        },
    }


def sync_dataset(client: Langfuse, cases: Sequence[EvalCase]) -> SyncResult:
    """Make the dataset in Langfuse the same as the questions in the repository.

    The YAML file is the only source: a question that is no longer in it is archived,
    and an edit made in Langfuse is undone. An unchanged question is not sent again,
    since every write makes a new version of the dataset.

    Args:
        client: The Langfuse client.
        cases: All the questions.

    Returns:
        What had to be done.
    """
    client.create_dataset(
        name=DATASET_NAME,
        description="Questions about the test notes, uploaded from eval/dataset",
    )
    uploaded = {
        item.id: {
            "input": item.input,
            "expected_output": item.expected_output,
            "metadata": item.metadata,
        }
        for item in client.get_dataset(DATASET_NAME).items
    }
    wanted = {item_id(case.id): _to_item(case) for case in cases}

    changed = {key: item for key, item in wanted.items() if uploaded.get(key) != item}
    for key, item in changed.items():
        # An archived question that has come back would otherwise stay archived.
        client.create_dataset_item(
            dataset_name=DATASET_NAME, id=key, status=ACTIVE, **item
        )
    removed = uploaded.keys() - wanted.keys()
    for key in removed:
        client.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=key,
            status=ARCHIVED,
            **uploaded[key],
        )

    added = len(changed.keys() - uploaded.keys())
    return SyncResult(
        added=added,
        updated=len(changed) - added,
        archived=len(removed),
        unchanged=len(wanted) - len(changed),
    )


def main() -> None:
    """Upload the questions with the keys from .env.

    Raises:
        SystemExit: If Langfuse does not accept the keys.
    """
    load_dotenv(EVAL_DIR.parent / ".env")
    client = Langfuse()
    if not client.auth_check():
        raise SystemExit("Langfuse needs LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY.")
    result = sync_dataset(client, load_dataset(DATASET, VAULT).cases)
    print(
        f"{DATASET_NAME}: {result.added} added, {result.updated} updated, "
        f"{result.archived} archived, {result.unchanged} unchanged"
    )


if __name__ == "__main__":
    main()
