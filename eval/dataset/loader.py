from collections.abc import Sequence
from pathlib import Path

import yaml

from eval.dataset.schemas import DialogDataset, EvalCase, EvalDataset, EvalDialog


def _check_notes(cases: Sequence[EvalCase | EvalDialog], vault_path: Path) -> None:
    """Check that every expected note is in the vault.

    Names are compared with the folder listing instead of `Path.exists()`: on
    macOS that ignores case, while Qdrant and CI on Linux do not.

    Args:
        cases: Questions or dialogs.
        vault_path: Root folder of the vault, the one that contains 'Processed'.

    Raises:
        ValueError: If a note is missing.
    """
    notes_dir = vault_path / "Processed"
    existing = {str(path.relative_to(notes_dir)) for path in notes_dir.rglob("*.md")}
    missing = [
        f"{case.id}: {note}"
        for case in cases
        for note in case.expected_notes
        if note not in existing
    ]
    if missing:
        raise ValueError("expected notes not found in the vault: " + "; ".join(missing))


def load_dataset(dataset_path: Path, vault_path: Path) -> EvalDataset:
    """Load the question set and check it against the schema and the vault.

    Args:
        dataset_path: YAML file with the questions.
        vault_path: Root folder of the vault, the one that contains 'Processed'.

    Returns:
        The validated dataset.
    """
    data = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
    dataset = EvalDataset.model_validate(data)
    _check_notes(dataset.cases, vault_path)
    return dataset


def load_dialogs(dialogs_path: Path, vault_path: Path) -> DialogDataset:
    """Load the dialogs and check them against the schema and the vault.

    Args:
        dialogs_path: YAML file with the dialogs.
        vault_path: Root folder of the vault, the one that contains 'Processed'.

    Returns:
        The validated dialogs.
    """
    data = yaml.safe_load(dialogs_path.read_text(encoding="utf-8"))
    dataset = DialogDataset.model_validate(data)
    _check_notes(dataset.dialogs, vault_path)
    return dataset
