from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from eval.answers import evaluate as module
from eval.answers.collect import Ask
from eval.answers.evaluate import evaluate
from eval.answers.schemas import (
    AnswerScore,
    CorrectnessVerdict,
    FaithfulnessVerdict,
    Reply,
    System,
)
from eval.dataset.schemas import EvalCase
from tests.helpers import eval_case

CASES = [EvalCase.model_validate(eval_case(id=one)) for one in ("brakes", "tires")]
SCORE = AnswerScore(
    run=1,
    system="rag",
    case_id="brakes",
    faithfulness=FaithfulnessVerdict(score=1, unsupported_claims=[]),
    correctness=CorrectnessVerdict(covered_facts=["fact"], missing_facts=[]),
)


@pytest.fixture
def asked(tmp_path: Path, mocker: MockerFixture) -> list[str]:
    """Keep all files in a temporary folder and note which questions are asked.

    Returns:
        Ids of the asked questions, filled during the test.
    """
    mocker.patch("eval.harness.progress.PROGRESS", tmp_path / "progress")
    mocker.patch.object(module, "RESULTS", tmp_path / "results")
    mocker.patch.object(module, "current_commit", return_value="abc1234")
    mocker.patch.object(module, "get_chat_model")
    return []


def _systems(asked: list[str]) -> dict[System, Ask[EvalCase]]:
    """Return one system that notes what it is asked."""

    async def ask(case: EvalCase) -> Reply:
        """Return an answer to any question."""
        asked.append(case.id)
        return Reply(text="$4,200", notes="")

    return {"rag": ask}


async def test_answers_and_scores_are_saved(
    asked: list[str], tmp_path: Path, mocker: MockerFixture
) -> None:
    """Both files get the prefix and the label, and nothing unfinished is left."""
    mocker.patch("eval.answers.scores._judge_answer", return_value=SCORE)

    report, path = await evaluate(CASES, _systems(asked), prefix="dialog-", label="new")

    names = sorted(file.name[11:] for file in (tmp_path / "results").iterdir())
    assert names == ["dialog-answers-new.json", "dialog-scores-new.json"]
    assert path.name.endswith("dialog-scores-new.json")
    assert report.answers_file.endswith("dialog-answers-new.json")
    assert len(report.scores) == 4
    assert report.metrics
    assert list((tmp_path / "progress").iterdir()) == []


async def test_stop_during_the_judging_keeps_the_answers(
    asked: list[str], mocker: MockerFixture
) -> None:
    """Hours of answers are not collected again because of the last minutes."""
    judge = mocker.patch(
        "eval.answers.scores._judge_answer", side_effect=[SCORE, KeyboardInterrupt]
    )
    with pytest.raises(KeyboardInterrupt):
        await evaluate(CASES, _systems(asked))
    assert asked == ["brakes", "tires"] * 2

    judge.side_effect = [SCORE] * 3
    report, _ = await evaluate(CASES, _systems(asked))

    assert asked == ["brakes", "tires"] * 2
    assert len(report.scores) == 4


async def test_saved_answers_are_only_judged(
    asked: list[str], tmp_path: Path, mocker: MockerFixture
) -> None:
    """Judging a file again asks no system."""
    mocker.patch("eval.answers.scores._judge_answer", return_value=SCORE)
    await evaluate(CASES, _systems(asked))
    asked.clear()
    [answers] = (tmp_path / "results").glob("*_answers.json")

    report, _ = await evaluate(
        CASES, _systems(asked), label="again", answers_file=answers
    )

    assert asked == []
    assert report.answers_file == answers.name


async def test_runs_with_different_labels_do_not_mix(
    asked: list[str], tmp_path: Path, mocker: MockerFixture
) -> None:
    """A run started while another one is unfinished leaves its files alone."""
    judge = mocker.patch(
        "eval.answers.scores._judge_answer", side_effect=KeyboardInterrupt
    )
    with pytest.raises(KeyboardInterrupt):
        await evaluate(CASES, _systems(asked), label="qwen")
    unfinished = tmp_path / "progress" / "answers-qwen.json"
    before = unfinished.read_text()

    judge.side_effect = [SCORE] * 4
    await evaluate(CASES, _systems(asked), label="haiku")

    assert unfinished.read_text() == before
    assert len(asked) == 8
