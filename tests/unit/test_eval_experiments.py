import asyncio
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from pytest_mock import MockerFixture

from core.tracing import langfuse_client
from eval.answers.schemas import (
    AnswerScore,
    AnswersReport,
    CorrectnessVerdict,
    FaithfulnessVerdict,
    ScoresReport,
    SystemAnswer,
)
from eval.dataset.schemas import EvalCase
from eval.experiments.compare import format_comparison, format_differences, save_runs
from eval.experiments.run import PromptRun
from modules.ai.agent.graph import build_agent_graph
from tests.helpers import Traces, eval_case, trace_attribute
from tests.unit.test_agent_graph import TOOLS, ScriptedChatModel

METADATA = {"commit": "abc1234", "model": "claude"}


@pytest.fixture
def cases() -> list[EvalCase]:
    """Two questions of different groups.

    Returns:
        The questions.
    """
    return [
        EvalCase.model_validate(eval_case(id="brakes")),
        EvalCase.model_validate(eval_case(id="tires", group="second")),
    ]


def _score(run: int, case_id: str, *, covered: bool = True) -> AnswerScore:
    """Build a verdict on an answer with one expected fact.

    Args:
        run: Number of the run.
        case_id: ID of the question.
        covered: Whether the answer states the fact.

    Returns:
        The verdict.
    """
    facts = ["$4,200"]
    return AnswerScore(
        run=run,
        system="agent",
        case_id=case_id,
        faithfulness=FaithfulnessVerdict(score=1, unsupported_claims=[]),
        correctness=CorrectnessVerdict(
            covered_facts=facts if covered else [],
            missing_facts=[] if covered else facts,
        ),
    )


def _run(cases: list[EvalCase], version: str = "v1", number: int = 1) -> PromptRun:
    """Build a run whose agent answers "$4,200" to everything.

    Args:
        cases: The questions.
        version: Version of the prompt.
        number: Number of the run.

    Returns:
        The run, not started yet.
    """
    replies = [AIMessage("$4,200") for _ in cases]
    graph = build_agent_graph(ScriptedChatModel(replies=replies), TOOLS)
    return PromptRun(
        graph=graph,
        judge=ScriptedChatModel(replies=[]),
        cases=cases,
        version=version,
        number=number,
    )


def _finished(
    cases: list[EvalCase], version: str, number: int, *missed: str
) -> PromptRun:
    """Build a run that is over.

    Args:
        cases: The questions.
        version: Version of the prompt.
        number: Number of the run.
        *missed: IDs of the questions answered without the fact.

    Returns:
        The run with answers and verdicts.
    """
    run = _run(cases, version, number)
    for case in cases:
        run.answers[case.id] = SystemAnswer(
            run=number,
            system="agent",
            case_id=case.id,
            seconds=2,
            text="answer",
            notes="",
            error=None,
        )
        run.scores[case.id] = _score(number, case.id, covered=case.id not in missed)
    return run


def _dataset(cases: list[EvalCase]) -> Any:
    """Build a dataset that runs experiments with the real code of Langfuse.

    Args:
        cases: The questions.

    Returns:
        Stand-in for the dataset fetched from the server.
    """
    items: Any = [
        SimpleNamespace(
            input=case.question,
            expected_output=case.reference_facts,
            metadata={"case_id": case.id},
        )
        for case in cases
    ]
    return SimpleNamespace(
        run_experiment=partial(langfuse_client().run_experiment, data=items)
    )


async def test_experiment_scores_every_answer_in_its_trace(
    cases: list[EvalCase], traces: Traces, mocker: MockerFixture
) -> None:
    """The agent and the judge run in our loop, and the steps in the item's trace."""
    home, seen = asyncio.get_running_loop(), []

    async def judge(_: Any, case: EvalCase, answer: SystemAnswer) -> AnswerScore:
        """Accept the answer to one question only.

        Args:
            _: The judge.
            case: The question.
            answer: The answer.

        Returns:
            The verdict.
        """
        seen.append((asyncio.get_running_loop() is home, answer.text))
        return _score(answer.run, case.id, covered=case.id == "brakes")

    mocker.patch("eval.experiments.run.judge_answer", side_effect=judge)
    run = _run(cases, "v2")

    await run.execute(_dataset(cases), METADATA)

    assert seen == [(True, "$4,200")] * 2
    assert run.answers.keys() == run.scores.keys() == {"brakes", "tires"}
    steps = traces()
    items = [step for step in steps if step.name == "experiment-item-run"]
    agents = [step for step in steps if step.name == "LangGraph"]
    assert len(items) == len(agents) == 2
    assert {step.context.trace_id for step in items if step.context} == {
        step.context.trace_id for step in agents if step.context
    }
    assert all("prompt:v2" in trace_attribute(a, "langfuse.trace.tags") for a in agents)


async def test_unjudged_question_fails_the_run(
    cases: list[EvalCase], traces: Traces, mocker: MockerFixture
) -> None:
    """Langfuse only logs an error, and the average would hide the question."""
    mocker.patch(
        "eval.experiments.run.judge_answer", side_effect=RuntimeError("overloaded")
    )

    with pytest.raises(RuntimeError, match="No verdict on 2 questions"):
        await _run(cases).execute(_dataset(cases), METADATA)

    assert traces()


async def test_scores_tell_the_reason(
    cases: list[EvalCase], mocker: MockerFixture
) -> None:
    """The interface shows which fact is missing without opening the trace."""
    mocker.patch(
        "eval.experiments.run.judge_answer",
        return_value=_score(1, "brakes", covered=False),
    )
    run = _finished(cases, "v1", 1)

    facts, faithfulness = await run.evaluate(metadata={"case_id": "brakes"})

    assert (facts.name, facts.value, facts.comment) == ("facts", 0, "Missing: $4,200")
    assert (faithfulness.value, faithfulness.comment) == (1, None)


async def test_failed_answer_has_no_faithfulness(cases: list[EvalCase]) -> None:
    """An error states no facts, and there is nothing to compare with the notes."""
    run = _finished(cases, "v1", 1)
    run.answers["brakes"].text = None

    [facts] = await run.evaluate(metadata={"case_id": "brakes"})

    assert (facts.name, facts.value) == ("facts", 0)


def test_comparison_shows_versions_side_by_side(cases: list[EvalCase]) -> None:
    """The average of a version is over its runs, with the range in brackets."""
    runs = [
        _finished(cases, "v1", 1, "tires"),
        _finished(cases, "v2", 1),
        _finished(cases, "v1", 2),
        _finished(cases, "v2", 2),
    ]

    lines = [line.split() for line in format_comparison(cases, runs).splitlines()]

    assert ["second", "group", "(1)", "v1", "50%", "(0-100)", "100%", "2.0"] in lines
    assert ["second", "group", "(1)", "v2", "100%", "100%", "2.0"] in lines
    assert not any(line[0] == "several" for line in lines)


def test_only_questions_that_differ_are_listed(cases: list[EvalCase]) -> None:
    """A question both versions answer alike says nothing about the prompt."""
    runs = [_finished(cases, "v1", 1, "tires"), _finished(cases, "v2", 1)]

    [line] = format_differences(cases, runs).splitlines()

    assert line.split() == ["tires", "v1:", "0%", "v2:", "100%"]


def test_versions_are_saved_apart(cases: list[EvalCase], tmp_path: Path) -> None:
    """The files can be judged again or compared like those of any other eval."""
    runs = [_finished(cases, version, n) for n in (1, 2) for version in ("v1", "v2")]

    paths = save_runs(cases, runs, commit="abc1234", folder=tmp_path, label="haiku")

    assert [path.name.split("_")[1] for path in paths] == [
        "scores-haiku-prompt-v1.json",
        "scores-haiku-prompt-v2.json",
    ]
    scores = ScoresReport.model_validate_json(paths[1].read_text())
    answers = AnswersReport.model_validate(
        json.loads((tmp_path / scores.answers_file).read_text())
    )
    assert answers.prompt_version == "v2"
    assert [(a.run, a.case_id) for a in answers.answers] == [
        (1, "brakes"),
        (1, "tires"),
        (2, "brakes"),
        (2, "tires"),
    ]
    assert len(scores.scores) == 4
    assert {metric.run for metric in scores.metrics} == {1, 2}
