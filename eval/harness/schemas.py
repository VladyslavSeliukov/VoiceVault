from datetime import datetime
from typing import ClassVar

from pydantic import BaseModel


class Report(BaseModel):
    """What every saved run has in common.

    Attributes:
        created_at: When the run was made.
        commit: Code version, ending with '-dirty' if it had uncommitted changes.
        RESULT_FIELDS: Fields a run fills as it goes. All the others say how it is
            made, and a stopped run is continued only if they are the same.
    """

    RESULT_FIELDS: ClassVar[frozenset[str]] = frozenset()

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
