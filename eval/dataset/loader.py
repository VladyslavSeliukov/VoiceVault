from pathlib import Path

import yaml

from eval.dataset.schemas import EvalDataset


def load_dataset(dataset_path: Path, vault_path: Path) -> EvalDataset:
    """Load the question set and check it against the vault.

    Names are compared with the folder listing instead of `Path.exists()`: on
    macOS that ignores case, while Qdrant and CI on Linux do not.

    Args:
        dataset_path: YAML file with the questions.
        vault_path: Root folder of the vault, the one that contains 'Processed'.

    Returns:
        The validated dataset.

    Raises:
        ValueError: If the file does not match the schema or a case expects a
            note that is not in the vault.
    """
    data = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
    dataset = EvalDataset.model_validate(data)

    notes_dir = vault_path / "Processed"
    existing = {str(path.relative_to(notes_dir)) for path in notes_dir.rglob("*.md")}
    missing = [
        f"{case.id}: {note}"
        for case in dataset.cases
        for note in case.expected_notes
        if note not in existing
    ]
    if missing:
        raise ValueError("expected notes not found in the vault: " + "; ".join(missing))
    return dataset
