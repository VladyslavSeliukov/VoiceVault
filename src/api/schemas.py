from typing import Literal

from pydantic import BaseModel

ServiceStatus = Literal["ok", "down"]


class HealthReport(BaseModel):
    """State of the services the API cannot work without.

    Attributes:
        postgres: Whether the database with dialogs and tags answers.
        qdrant: Whether the vector database with the notes answers.
    """

    postgres: ServiceStatus
    qdrant: ServiceStatus
