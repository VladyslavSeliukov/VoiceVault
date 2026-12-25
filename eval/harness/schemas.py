from datetime import datetime

from pydantic import BaseModel


class Report(BaseModel):
    """What every saved run has in common.

    Attributes:
        created_at: When the run was made.
        commit: Code version, ending with '-dirty' if it had uncommitted changes.
    """

    created_at: datetime
    commit: str


class TokenUsage(BaseModel):
    """Tokens a paid model used, as its provider counted them.

    Attributes:
        model: Name of the model.
        input_tokens: Tokens in the prompts.
        output_tokens: Tokens in the replies, thinking included.
    """

    model: str
    input_tokens: int
    output_tokens: int
