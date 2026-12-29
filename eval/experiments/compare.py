from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import fmean, median

from eval.answers.evaluate import new_answers_report, new_scores_report
from eval.answers.scores import coverage, measure_answers
from eval.dataset.schemas import EvalCase
from eval.experiments.run import PromptRun
from eval.harness.report import add_usage, save_report, share_of_runs

# Rows of the table. The third group is hard on purpose and never averaged with the
# others, so the kinds of question are those of the first two.
_ROWS: dict[str, Callable[[EvalCase], bool]] = {
    "first group": lambda case: case.group == "first",
    "second group": lambda case: case.group == "second",
    **{
        f"  {kind}": lambda case, kind=kind: case.kind == kind  # type: ignore[misc]
        for kind in ("processed", "raw_only", "unanswerable", "get_note", "list_tags")
    },
    "several notes": lambda case: case.group == "third",
}


def _by_version(runs: Sequence[PromptRun]) -> dict[str, list[PromptRun]]:
    """Put the runs of every version together.

    Args:
        runs: Runs of all versions.

    Returns:
        The runs by version, in the order they were given.
    """
    versions: dict[str, list[PromptRun]] = defaultdict(list)
    for run in runs:
        versions[run.version].append(run)
    return versions


def _facts(run: PromptRun, cases: Sequence[EvalCase]) -> float:
    """Average the share of expected facts in the answers of a run.

    Args:
        run: The run.
        cases: The questions to average over.

    Returns:
        The average, from 0 to 1.
    """
    return fmean(coverage(run.scores[case.id].correctness) for case in cases)


def _faithful(run: PromptRun, cases: Sequence[EvalCase]) -> float | None:
    """Average the share of supported claims, failed questions left out.

    Args:
        run: The run.
        cases: The questions to average over.

    Returns:
        The average, from 0 to 1, or None if all of them failed.
    """
    verdicts = [run.scores[case.id].faithfulness for case in cases]
    known = [verdict.score for verdict in verdicts if verdict]
    return fmean(known) if known else None


def _seconds(run: PromptRun, cases: Sequence[EvalCase]) -> float:
    """Find the median time of an answer.

    Args:
        run: The run.
        cases: The questions to look at.

    Returns:
        The time in seconds.
    """
    return median(run.answers[case.id].seconds for case in cases)


def format_comparison(cases: Sequence[EvalCase], runs: Sequence[PromptRun]) -> str:
    """Lay the versions out side by side, averaged over their runs.

    Args:
        cases: The questions every run was asked.
        runs: Finished runs of all versions.

    Returns:
        Table with a line per part of the dataset and version.
    """
    lines = [
        f"{'questions':<20}{'prompt':<8}{'facts':>16}{'faithful':>16}{'seconds':>9}"
    ]
    for name, belongs in _ROWS.items():
        part = [case for case in cases if belongs(case)]
        if not part:
            continue
        for version, group in _by_version(runs).items():
            facts = share_of_runs(_facts(run, part) for run in group)
            faithful = share_of_runs(_faithful(run, part) for run in group)
            seconds = fmean(_seconds(run, part) for run in group)
            lines.append(
                f"{f'{name} ({len(part)})':<20}{version:<8}{facts:>16}{faithful:>16}"
                f"{seconds:>9.1f}"
            )
    return "\n".join(lines)


def format_differences(cases: Sequence[EvalCase], runs: Sequence[PromptRun]) -> str:
    """List the questions on which the versions state a different share of the facts.

    Args:
        cases: The questions every run was asked.
        runs: Finished runs of all versions.

    Returns:
        A line per question with the share in every run of every version.
    """
    lines = []
    for case in cases:
        shares: Mapping[str, list[float]] = {
            version: [_facts(run, [case]) for run in group]
            for version, group in _by_version(runs).items()
        }
        if len({fmean(values) for values in shares.values()}) > 1:
            shown = "   ".join(
                f"{version}: {' '.join(f'{value:.0%}' for value in values)}"
                for version, values in shares.items()
            )
            lines.append(f"{case.id:<34}{shown}")
    return "\n".join(lines) or "No question was answered differently."


def save_runs(
    cases: Sequence[EvalCase],
    runs: Sequence[PromptRun],
    *,
    commit: str,
    folder: Path,
    label: str = "",
) -> list[Path]:
    """Save the answers and the verdicts of every version like those of any eval.

    Args:
        cases: The questions every run was asked.
        runs: Finished runs of all versions.
        commit: Version of the code.
        folder: Folder for results.
        label: What is special about this experiment, goes into the file names.

    Returns:
        The files with the verdicts.
    """
    paths = []
    for version, group in _by_version(runs).items():
        name = "-".join(part for part in (label, "prompt", version) if part)
        answers = new_answers_report(cases, commit, version)
        answers.answers = [run.answers[case.id] for run in group for case in cases]
        answers_file = save_report(answers, folder, "answers", name)

        scores = new_scores_report(answers_file, commit)
        scores.scores = [run.scores[case.id] for run in group for case in cases]
        scores.metrics = measure_answers(cases, answers.answers, scores.scores)
        for run in group:
            scores.usage = add_usage(
                scores.usage,
                {
                    one.model: {
                        "input_tokens": one.input_tokens,
                        "output_tokens": one.output_tokens,
                        "total_tokens": one.input_tokens + one.output_tokens,
                    }
                    for one in run.usage
                },
            )
        paths.append(save_report(scores, folder, "scores", name))
    return paths
