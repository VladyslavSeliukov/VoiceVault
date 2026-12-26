from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from eval.answers.schemas import (
    AnswerMetrics,
    AnswerScore,
    CorrectnessVerdict,
    FaithfulnessVerdict,
    ScoresReport,
    System,
    SystemAnswer,
)
from eval.answers.scores import (
    NO_ANSWER_FACT,
    format_scores,
    judge_answers,
    measure_answers,
)
from eval.dataset.schemas import EvalCase
from eval.harness.progress import resume
from eval.harness.schemas import TokenUsage
from tests.helpers import eval_case


@pytest.fixture
def cases() -> list[EvalCase]:
    """One question with two facts and one without an answer.

    Returns:
        The questions.
    """
    return [
        EvalCase.model_validate(case)
        for case in (
            eval_case(id="services", reference_facts=["$980", "$1,340"]),
            eval_case(id="dog", expected_notes=[], reference_facts=[]),
        )
    ]


@pytest.fixture
def report() -> ScoresReport:
    """Report of a judging that has just started.

    Returns:
        The report without verdicts.
    """
    return ScoresReport(
        created_at=datetime.now(UTC),
        commit="abc1234",
        answers_file="answers.json",
        usage=[],
        metrics=[],
        scores=[],
    )


def _answer(
    case_id: str, text: str | None, system: System = "rag", run: int = 1
) -> SystemAnswer:
    """Return an answer that took 10 seconds per run number."""
    return SystemAnswer(
        run=run,
        system=system,
        case_id=case_id,
        seconds=10 * run,
        text=text,
        notes=f"notes of {case_id}",
        error=None if text else "AgentLoopError: too many steps",
    )


def _score(
    answer: SystemAnswer, faithful: float | None, covered: int, missing: int
) -> AnswerScore:
    """Return the judge's opinion of an answer, given as plain numbers."""
    faithfulness = None
    if faithful is not None:
        claims = [] if faithful == 1 else ["invented"]
        faithfulness = FaithfulnessVerdict(score=faithful, unsupported_claims=claims)
    return AnswerScore(
        run=answer.run,
        system=answer.system,
        case_id=answer.case_id,
        faithfulness=faithfulness,
        correctness=CorrectnessVerdict(
            covered_facts=["fact"] * covered, missing_facts=["fact"] * missing
        ),
    )


async def test_judge_gets_what_each_question_needs(
    cases: list[EvalCase], report: ScoresReport, tmp_path: Path, mocker: MockerFixture
) -> None:
    """Without an answer in the notes, admitting that is the expected fact."""
    supported = FaithfulnessVerdict(score=1, unsupported_claims=[])
    faithfulness = mocker.patch(
        "eval.answers.scores.judge_faithfulness", return_value=supported
    )

    def cover_all(*_: object, facts: Sequence[str], **__: object) -> CorrectnessVerdict:
        """Return a verdict that finds every fact."""
        return CorrectnessVerdict(covered_facts=list(facts), missing_facts=[])

    mocker.patch("eval.answers.scores.judge_correctness", side_effect=cover_all)
    answers = [_answer("services", "$980 and $1,340"), _answer("dog", "No notes")]

    await judge_answers(mocker.Mock(), cases, answers, report, tmp_path / "scores")

    services, dog = report.scores
    assert services.correctness.covered_facts == ["$980", "$1,340"]
    assert dog.correctness.covered_facts == [NO_ANSWER_FACT]
    assert services.faithfulness == dog.faithfulness == supported
    assert faithfulness.await_args_list[0].kwargs == {
        "question": "How much were the new brakes?",
        "answer": "$980 and $1,340",
        "notes": "notes of services",
    }


async def test_failure_covers_nothing(
    cases: list[EvalCase], report: ScoresReport, tmp_path: Path, mocker: MockerFixture
) -> None:
    """A failed answer lowers the coverage without asking the judge."""
    judge = mocker.patch("eval.answers.scores.judge_faithfulness")

    failure = _answer("services", None)
    await judge_answers(mocker.Mock(), cases, [failure], report, tmp_path / "scores")

    [score] = report.scores
    assert score.faithfulness is None
    assert score.correctness.missing_facts == ["$980", "$1,340"]
    judge.assert_not_called()


async def test_stopped_judging_is_continued(
    cases: list[EvalCase], report: ScoresReport, tmp_path: Path, mocker: MockerFixture
) -> None:
    """Verdicts and tokens from before the stop are kept, nothing is judged twice."""
    answers = [_answer("services", "$980"), _answer("dog", "Rex")]
    verdicts = [_score(answers[0], 1.0, 1, 1), _score(answers[1], 0.0, 0, 1)]
    judge = mocker.patch(
        "eval.answers.scores._judge_answer",
        side_effect=[verdicts[0], KeyboardInterrupt],
    )
    progress = tmp_path / "scores.json"
    stopped = report.model_copy(
        deep=True,
        update={"usage": [TokenUsage(model="claude", input_tokens=5, output_tokens=1)]},
    )
    with pytest.raises(KeyboardInterrupt):
        await judge_answers(mocker.Mock(), cases, answers, stopped, progress)

    continued = resume(progress, report)
    judge.side_effect = [verdicts[1]]
    await judge_answers(mocker.Mock(), cases, answers, continued, progress)

    assert continued.scores == verdicts
    assert continued.usage[0].input_tokens == 5


def test_metrics_are_averaged_per_kind_system_and_run(cases: list[EvalCase]) -> None:
    """Different questions, systems and runs are not mixed together."""
    scored = [
        (_answer("dog", "Rex", "agent"), 0.0, 0, 1),
        (_answer("services", "$980", "agent"), 1.0, 1, 1),
        (_answer("services", "both", "rag", run=2), 1.0, 2, 0),
        (_answer("services", "wrong", "rag"), 0.5, 0, 2),
    ]
    answers = [answer for answer, *_ in scored]

    metrics = measure_answers(cases, answers, [_score(*row) for row in scored])

    assert [
        (m.kind, m.system, m.run, m.faithfulness, m.coverage, m.seconds)
        for m in metrics
    ] == [
        ("processed", "rag", 1, 0.5, 0, 10),
        ("processed", "rag", 2, 1, 1, 20),
        ("processed", "agent", 1, 1, 0.5, 10),
        ("unanswerable", "agent", 1, 0, 0, 10),
    ]


def test_failures_count_for_facts_but_not_for_faithfulness(
    cases: list[EvalCase],
) -> None:
    """An error says nothing untrue, but it does not answer the question."""
    answers = [_answer("services", "both"), _answer("services", None)]
    scores = [_score(answers[0], 1.0, 2, 0), _score(answers[1], None, 0, 2)]

    [metrics] = measure_answers(cases, answers, scores)

    assert (metrics.questions, metrics.failed) == (2, 1)
    assert (metrics.faithfulness, metrics.coverage) == (1, 0.5)


def test_only_failures(cases: list[EvalCase]) -> None:
    """Without a single answer there is no faithfulness to average."""
    answer = _answer("services", None)

    [metrics] = measure_answers(cases, [answer], [_score(answer, None, 0, 2)])

    assert metrics.faithfulness is None


def test_format_scores() -> None:
    """The table shows the average of the runs and how far apart they are."""

    def row(
        system: System, run: int, faithful: float | None, facts: float, failed: int
    ) -> AnswerMetrics:
        """Return one row of metrics."""
        return AnswerMetrics(
            kind="processed",
            system=system,
            run=run,
            questions=20,
            failed=failed,
            faithfulness=faithful,
            coverage=facts,
            seconds=10 * run,
        )

    metrics = [
        row("rag", 1, 0.9, 0.95, 0),
        row("rag", 2, 1.0, 0.95, 0),
        row("agent", 1, None, 0.0, 20),
        row("agent", 2, None, 0.0, 19),
    ]

    assert format_scores(metrics).splitlines() == [
        "questions         system            faithful         facts  failed  seconds",
        "processed (20)    rag           95% (90-100)           95%       0       15",
        "processed (20)    agent                    -            0%      39       15",
    ]
