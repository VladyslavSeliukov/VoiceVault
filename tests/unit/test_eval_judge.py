import json
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable

from eval.judge import JUDGE_ATTEMPTS, judge_correctness, judge_faithfulness
from eval.schemas import CorrectnessVerdict, FaithfulnessVerdict


class ScriptedJudge(BaseChatModel):
    """Judge that replies with prepared JSON, one per call.

    Every prompt it receives is kept in `prompts`, and the way its output is
    constrained in `methods`.
    """

    replies: list[dict[str, Any]]
    prompts: list[str] = []
    methods: list[str] = []

    @property
    def _llm_type(self) -> str:
        """Name of the model type, required by LangChain."""
        return "scripted-judge"

    def with_structured_output(
        self, schema: Any, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[Any, Any]:
        """Parse the replies the way providers do in json_schema mode.

        Args:
            schema: Pydantic model of the verdict.
            include_raw: Ignored.
            **kwargs: Holds the method.

        Returns:
            The model followed by the parser.
        """
        self.methods.append(kwargs["method"])
        return self | PydanticOutputParser(pydantic_object=schema)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Record the prompt and return the next prepared reply.

        Args:
            messages: Prompt of the judge.
            stop: Ignored.
            run_manager: Ignored.
            **kwargs: Ignored.

        Returns:
            The next reply from the script.
        """
        self.prompts.append(messages[0].text)
        reply = AIMessage(json.dumps(self.replies.pop(0)))
        return ChatResult(generations=[ChatGeneration(message=reply)])


SUPPORTED = {"score": 1, "unsupported_claims": []}
CONTRADICTORY = {"score": 1, "unsupported_claims": ["Ron did it"]}


async def test_faithfulness_verdict() -> None:
    """The judge sees question, answer and notes, and its verdict is returned."""
    judge = ScriptedJudge(
        replies=[{"score": 0.5, "unsupported_claims": ["Ron did it"]}]
    )

    verdict = await judge_faithfulness(
        judge, question="How much?", answer="$4,200, Ron did it", notes="Cost: $4,200"
    )

    assert verdict == FaithfulnessVerdict(score=0.5, unsupported_claims=["Ron did it"])
    assert "<question>\nHow much?\n</question>" in judge.prompts[0]
    assert "<answer>\n$4,200, Ron did it\n</answer>" in judge.prompts[0]
    assert "<notes>\nCost: $4,200\n</notes>" in judge.prompts[0]


async def test_faithfulness_without_notes() -> None:
    """A search that found nothing is spelled out instead of leaving a gap."""
    judge = ScriptedJudge(replies=[SUPPORTED])

    await judge_faithfulness(judge, question="Dog?", answer="No notes", notes="")

    assert "<notes>\n(no notes)\n</notes>" in judge.prompts[0]


async def test_correctness_verdict() -> None:
    """The judge sees every fact, and its verdict is returned."""
    judge = ScriptedJudge(
        replies=[{"covered_facts": ["$980"], "missing_facts": ["$1,340"]}]
    )

    verdict = await judge_correctness(
        judge, question="Costs?", answer="$980", facts=["$980", "$1,340"]
    )

    assert verdict == CorrectnessVerdict(
        covered_facts=["$980"], missing_facts=["$1,340"]
    )
    assert "<question>\nCosts?\n</question>" in judge.prompts[0]
    assert "<answer>\n$980\n</answer>" in judge.prompts[0]
    assert "<facts>\n- $980\n- $1,340\n</facts>" in judge.prompts[0]


async def test_judge_may_think_first() -> None:
    """Both verdicts use the output mode that does not switch thinking off."""
    judge = ScriptedJudge(
        replies=[SUPPORTED, {"covered_facts": ["a"], "missing_facts": []}]
    )

    await judge_faithfulness(judge, question="q", answer="a", notes="n")
    await judge_correctness(judge, question="q", answer="a", facts=["a"])

    assert judge.methods == ["json_schema", "json_schema"]


async def test_contradictory_verdict_is_asked_again() -> None:
    """A perfect score next to an unsupported claim is not accepted."""
    judge = ScriptedJudge(replies=[CONTRADICTORY, SUPPORTED])

    verdict = await judge_faithfulness(judge, question="q", answer="a", notes="n")

    assert verdict.score == 1
    assert len(judge.prompts) == 2


@pytest.mark.parametrize(
    "bad_verdict",
    [
        {"covered_facts": ["$980"], "missing_facts": []},
        {"covered_facts": ["$980"], "missing_facts": ["$980", "$1,340"]},
        {"covered_facts": ["980 dollars"], "missing_facts": ["$1,340"]},
    ],
    ids=["lost", "repeated", "reworded"],
)
async def test_other_facts_are_asked_again(bad_verdict: dict[str, Any]) -> None:
    """A verdict must sort exactly the facts it was given."""
    good_verdict = {"covered_facts": ["$1,340", "$980"], "missing_facts": []}
    judge = ScriptedJudge(replies=[bad_verdict, good_verdict])

    verdict = await judge_correctness(
        judge, question="q", answer="a", facts=["$980", "$1,340"]
    )

    assert verdict == CorrectnessVerdict.model_validate(good_verdict)


async def test_gives_up_after_the_last_attempt() -> None:
    """A judge that never gives a usable verdict breaks the run, loudly."""
    judge = ScriptedJudge(replies=[CONTRADICTORY] * (JUDGE_ATTEMPTS + 1))

    with pytest.raises(OutputParserException, match="does not match"):
        await judge_faithfulness(judge, question="q", answer="a", notes="n")

    assert len(judge.prompts) == JUDGE_ATTEMPTS


async def test_no_facts() -> None:
    """Without facts there is nothing to judge, so the judge is not called."""
    judge = ScriptedJudge(replies=[])

    with pytest.raises(ValueError, match="no facts"):
        await judge_correctness(judge, question="q", answer="a", facts=[])
