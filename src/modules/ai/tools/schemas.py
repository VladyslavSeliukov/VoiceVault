from datetime import date
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from modules.vector.schemas import NoteHit

# Arguments of the note tools with the descriptions the model reads. They are
# separate types because LangChain takes a model class and FastMCP a function
# signature: this way descriptions and limits are written once for both.
SearchQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
    Field(description="What to look for, in the user's words, e.g. 'gym workout'."),
]
TagFilter = Annotated[
    list[str] | None,
    Field(
        description=(
            "Only notes with at least one of these tags. "
            "Omit unless the user names a topic."
        )
    ),
]
FirstDay = Annotated[
    date | None, Field(description="First day to include, YYYY-MM-DD.")
]
LastDay = Annotated[
    date | None, Field(description="Last day to include, YYYY-MM-DD (inclusive).")
]
HitLimit = Annotated[
    int, Field(ge=1, le=20, description="Maximum number of notes to return.")
]
NoteFilename = Annotated[
    str,
    Field(description="Exact filename from search_notes results, e.g. 'Gym plan.md'."),
]
IncludeRaw = Annotated[
    bool,
    Field(
        description=(
            "Also return the full transcript of what the user said. Set it to true "
            "when the note does not have the detail the question asks for."
        )
    ),
]


class SearchNotesArgs(BaseModel):
    """Arguments of the note search tool, as the model sees them.

    Field descriptions are sent to the model inside the tool's JSON schema,
    so they work as part of the prompt.

    Attributes:
        query: What to look for, phrased like the user did. Never empty: a text
            without words has no vector to search with.
        tags: Keep notes that have at least one of these tags.
        date_from: First day to include.
        date_to: Last day to include.
        limit: Maximum number of notes to return.
    """

    query: SearchQuery
    tags: TagFilter = None
    date_from: FirstDay = None
    date_to: LastDay = None
    limit: HitLimit = 5


class GetNoteArgs(BaseModel):
    """Arguments of the note reading tool, as the model sees them.

    Attributes:
        filename: Exact filename of the note inside the 'Processed' folder.
        include_raw: Whether to add the raw transcript the note was made from.
    """

    filename: NoteFilename
    include_raw: IncludeRaw = False


class FoundNotes(BaseModel):
    """What search_notes sends over MCP next to the text.

    The text is for the model. A program needs the filenames too, and must not
    pick them out of the text. The hits are sent in full, because some clients
    show the model this data instead of the text.

    Attributes:
        hits: The found notes, best first.
    """

    hits: list[NoteHit]


class CreateNoteArgs(BaseModel):
    """Arguments of the note creation tool, as the model sees them.

    The conversation and the source voice message are deliberately absent:
    the tool takes them from the run config, so the model cannot alter them.

    Attributes:
        title: Short title, also used as the filename.
        summary: Main points of the voice message.
        tags: Tags for the note, expected to come from the tag list.
        action_points: Tasks mentioned in the voice message.
    """

    title: str = Field(description="Short title, 5-7 words; used as the filename.")
    summary: str = Field(description="Main points of what the user said, in markdown.")
    tags: list[str] = Field(
        default_factory=list,
        description="Tags from list_tags only. Leave empty if none fit.",
    )
    action_points: list[str] = Field(
        default_factory=list,
        description="Tasks the user mentioned. Leave empty if there are none.",
    )


class CreatedNote(BaseModel):
    """Outcome of a successful note creation.

    Attributes:
        filename: Name of the saved file in the 'Processed' folder.
        dropped_tags: Requested tags that are not in the taxonomy.
    """

    filename: str
    dropped_tags: list[str] = Field(default_factory=list)
