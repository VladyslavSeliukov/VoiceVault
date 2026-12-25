from collections.abc import Sequence
from functools import partial
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import ValidationError

from eval.answers.prompts import CORRECTNESS_PROMPT, FAITHFULNESS_PROMPT
from eval.answers.schemas import CorrectnessVerdict, FaithfulnessVerdict

JUDGE_ATTEMPTS = 3

# Errors of a verdict that cannot be used; asking again helps.
VERDICT_ERRORS = (OutputParserException, ValidationError)


def _with_retry(chain: Runnable[Any, Any]) -> Runnable[Any, Any]:
    """Ask the judge again when its verdict cannot be used.

    Args:
        chain: Judge call that raises one of VERDICT_ERRORS on a bad verdict.

    Returns:
        The same call, made up to JUDGE_ATTEMPTS times; the last error is raised.
    """
    return chain.with_retry(
        retry_if_exception_type=VERDICT_ERRORS,
        wait_exponential_jitter=False,
        stop_after_attempt=JUDGE_ATTEMPTS,
    )


async def judge_faithfulness(
    model: BaseChatModel, *, question: str, answer: str, notes: str
) -> FaithfulnessVerdict:
    """Check that an answer says nothing the notes do not support.

    Args:
        model: The judge, from get_chat_model("judge").
        question: What the user asked.
        answer: What the system replied.
        notes: Everything the system could see when it wrote the answer.

    Returns:
        The verdict.
    """
    prompt = FAITHFULNESS_PROMPT.format(
        question=question, answer=answer, notes=notes or "(no notes)"
    )
    # json_schema lets Claude think before the verdict; the default method
    # forces a tool call, which skips thinking.
    judge = model.with_structured_output(FaithfulnessVerdict, method="json_schema")
    return FaithfulnessVerdict.model_validate(await _with_retry(judge).ainvoke(prompt))


def _check_facts(result: Any, facts: Sequence[str]) -> CorrectnessVerdict:
    """Reject a verdict that lost, repeated or reworded a fact.

    Args:
        result: What the structured-output parser returned.
        facts: Facts the judge was given.

    Returns:
        The verdict.

    Raises:
        OutputParserException: If its two lists do not hold exactly these facts.
    """
    verdict = CorrectnessVerdict.model_validate(result)
    judged = [*verdict.covered_facts, *verdict.missing_facts]
    if sorted(judged) != sorted(facts):
        raise OutputParserException(
            f"The judge returned other facts: {judged}, expected {list(facts)}"
        )
    return verdict


async def judge_correctness(
    model: BaseChatModel, *, question: str, answer: str, facts: Sequence[str]
) -> CorrectnessVerdict:
    """Check which of the expected facts an answer contains.

    Args:
        model: The judge, from get_chat_model("judge").
        question: What the user asked.
        answer: What the system replied.
        facts: Facts a correct answer must contain.

    Returns:
        The verdict; together its lists hold exactly the given facts.

    Raises:
        ValueError: If there are no facts to look for.
    """
    if not facts:
        raise ValueError("no facts to look for in the answer")

    prompt = CORRECTNESS_PROMPT.format(
        question=question,
        answer=answer,
        facts="\n".join(f"- {fact}" for fact in facts),
    )
    judge = model.with_structured_output(CorrectnessVerdict, method="json_schema")
    chain = _with_retry(judge | RunnableLambda(partial(_check_facts, facts=facts)))
    return CorrectnessVerdict.model_validate(await chain.ainvoke(prompt))
