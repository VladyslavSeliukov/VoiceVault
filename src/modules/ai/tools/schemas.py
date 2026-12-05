from datetime import date

from pydantic import BaseModel, Field


class SearchNotesArgs(BaseModel):
    """Arguments of the note search tool, as the model sees them.

    Field descriptions are sent to the model inside the tool's JSON schema,
    so they work as part of the prompt.

    Attributes:
        query: What to look for, phrased like the user did.
        tags: Keep notes that have at least one of these tags.
        date_from: First day to include.
        date_to: Last day to include.
        limit: Maximum number of notes to return.
    """

    query: str = Field(
        description="What to look for, in the user's words, e.g. 'gym workout'."
    )
    tags: list[str] | None = Field(
        default=None,
        description=(
            "Only notes with at least one of these tags. "
            "Omit unless the user names a topic."
        ),
    )
    date_from: date | None = Field(
        default=None, description="First day to include, YYYY-MM-DD."
    )
    date_to: date | None = Field(
        default=None, description="Last day to include, YYYY-MM-DD (inclusive)."
    )
    limit: int = Field(
        default=5, ge=1, le=20, description="Maximum number of notes to return."
    )


class GetNoteArgs(BaseModel):
    """Arguments of the note reading tool, as the model sees them.

    Attributes:
        filename: Exact filename of the note inside the 'Processed' folder.
    """

    filename: str = Field(
        description="Exact filename from search_notes results, e.g. 'Gym plan.md'."
    )
