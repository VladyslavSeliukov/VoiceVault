from pydantic import BaseModel, Field


class GradeResult(BaseModel):
    """Verdict on whether the notes a search found can answer the question.

    Attributes:
        relevant: True if at least one found note helps answer the question.
        reason: One short sentence explaining the verdict, kept for the logs and
            for rewriting the query.
    """

    relevant: bool = Field(
        description="True if at least one found note helps answer the question."
    )
    reason: str = Field(description="One short sentence explaining the verdict.")
