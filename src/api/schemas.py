from typing import Literal

from pydantic import BaseModel, Field

ServiceStatus = Literal["ok", "down"]


class AskRequest(BaseModel):
    """A question to the agent.

    Attributes:
        question: The question, in plain text.
        session_id: Any name for the dialog. Questions with the same name continue
            it, a new name starts a new one.
    """

    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")


class HealthReport(BaseModel):
    """State of the services the API cannot work without.

    Attributes:
        postgres: Whether the database with dialogs and tags answers.
        qdrant: Whether the vector database with the notes answers.
        redis: Whether the storage of the dialog locks answers.
    """

    postgres: ServiceStatus
    qdrant: ServiceStatus
    redis: ServiceStatus
