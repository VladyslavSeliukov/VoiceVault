from string import Formatter

import pytest
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from modules.ai.agent.schemas import GradeResult
from modules.ai.agent.state import new_question
from modules.ai.llm.prompts import (
    GRADE_DOCUMENTS_PROMPT,
    REWRITE_HINT_PROMPT,
    REWRITE_QUERY_PROMPT,
)


def _placeholders(template: str) -> set[str]:
    """List the names a prompt template expects in format().

    Args:
        template: Prompt with {name} placeholders.

    Returns:
        The placeholder names.
    """
    return {name for _, name, _, _ in Formatter().parse(template) if name}


def test_new_question_starts_with_fresh_per_question_fields() -> None:
    """Verifies a new question gets the full rewrite budget and no stale query."""
    question = HumanMessage("q", id="ask-1")

    assert new_question(question) == {
        "messages": [question],
        "rewrites": 0,
        "relevant": False,
        "grade_reason": "",
        "rewritten_query": None,
    }


def test_grade_result_parses_the_models_json() -> None:
    """Verifies a well-formed verdict becomes a GradeResult."""
    grade = GradeResult.model_validate_json(
        '{"relevant": false, "reason": "Notes are about groceries."}'
    )

    assert grade == GradeResult(relevant=False, reason="Notes are about groceries.")


def test_grade_result_rejects_a_verdict_without_reason() -> None:
    """Verifies a reply missing a field fails, so the grader can be asked again."""
    with pytest.raises(ValidationError, match="reason"):
        GradeResult.model_validate_json('{"relevant": true}')


def test_grade_result_schema_describes_its_fields() -> None:
    """Verifies the JSON schema sent to the model explains both fields."""
    properties = GradeResult.model_json_schema()["properties"]

    assert properties["relevant"]["description"]
    assert properties["reason"]["description"]


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (GRADE_DOCUMENTS_PROMPT, {"question", "query", "results"}),
        (REWRITE_QUERY_PROMPT, {"question", "query", "reason"}),
        (REWRITE_HINT_PROMPT, {"query"}),
    ],
)
def test_prompts_expect_exactly_the_values_the_nodes_pass(
    template: str, expected: set[str]
) -> None:
    """Verifies a typo in a placeholder is caught here, not as KeyError at runtime.

    Args:
        template: Prompt under test.
        expected: Names the nodes fill in.
    """
    assert _placeholders(template) == expected
