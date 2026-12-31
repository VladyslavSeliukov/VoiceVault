import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import fmean

from langchain_core.messages.ai import UsageMetadata

from eval.harness.schemas import Report, TokenUsage


def _git(repo: Path, *args: str) -> str:
    """Run a git command.

    Args:
        repo: Folder to run it in.
        *args: The command, without 'git'.

    Returns:
        What it printed, without the final newline.
    """
    command = subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    )
    return command.stdout.strip()


def current_commit(repo: Path) -> str:
    """Name the version of the code in a repository.

    Saved results are ignored: a second run would otherwise always look changed.

    Args:
        repo: Root folder of the repository.

    Returns:
        Short commit hash, ending with '-dirty' if any other file differs from it.
    """
    commit = _git(repo, "rev-parse", "--short", "HEAD")
    changes = _git(repo, "status", "--porcelain", "--", ".", ":!eval/results")
    return f"{commit}-dirty" if changes else commit


def named(name: str, label: str) -> str:
    """Add the label of a run to the name of its file.

    Args:
        name: What is measured.
        label: What is special about this run, may be empty.

    Returns:
        For example 'answers' or 'answers-haiku'.
    """
    return f"{name}-{label}" if label else name


def save_report(report: Report, folder: Path, name: str, label: str = "") -> Path:
    """Write a report as JSON, replacing one of the same day, name and label.

    Args:
        report: Report to save.
        folder: Folder for results, created if missing.
        name: What was measured, goes into the file name.
        label: What is special about this run, goes after the name.

    Returns:
        Path of the written file.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{report.created_at:%Y-%m-%d}_{named(name, label)}.json"
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def total_usage(parts: Iterable[TokenUsage]) -> list[TokenUsage]:
    """Add up token counts.

    Args:
        parts: Counts of any runs and models.

    Returns:
        One entry per model.
    """
    total: dict[str, TokenUsage] = {}
    for part in parts:
        before = total.get(part.model)
        total[part.model] = TokenUsage(
            model=part.model,
            input_tokens=part.input_tokens + (before.input_tokens if before else 0),
            output_tokens=part.output_tokens + (before.output_tokens if before else 0),
        )
    return list(total.values())


def add_usage(
    spent: Sequence[TokenUsage], usage: dict[str, UsageMetadata]
) -> list[TokenUsage]:
    """Add the token counts of LangChain's usage callback to earlier ones.

    Args:
        spent: What the run used before it was stopped, empty for a new one.
        usage: Counts since then, by model name.

    Returns:
        One entry per model.
    """
    new = [
        TokenUsage(
            model=model,
            input_tokens=counts["input_tokens"],
            output_tokens=counts["output_tokens"],
        )
        for model, counts in usage.items()
    ]
    return total_usage([*spent, *new])


def share_of_runs(values: Iterable[float | None]) -> str:
    """Show the average of the runs and, if they differ, their range.

    Args:
        values: One value per run, None if a run has none.

    Returns:
        For example '95% (93-97)', or '-' without values.
    """
    known = [value for value in values if value is not None]
    if not known:
        return "-"
    low, high = f"{min(known) * 100:.0f}", f"{max(known) * 100:.0f}"
    if low == high:
        return f"{low}%"
    return f"{fmean(known):.0%} ({low}-{high})"
