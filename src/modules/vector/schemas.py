from datetime import datetime

from pydantic import BaseModel, Field


class NoteVector(BaseModel):
    """A note ready to be written to Qdrant.

    Attributes:
        filepath: Path of the note relative to the vault's 'Processed' folder.
        vector: Embedding of the note's text.
        tags: Topic tags, stored for keyword filtering.
        created_at: Timezone-aware creation time, stored for date filtering.
        note_type: Note kind from the frontmatter, e.g. 'Analysed'.
        snippet: The beginning of the note's text, shown in search results.
    """

    filepath: str
    vector: list[float]
    tags: list[str]
    created_at: datetime
    note_type: str | None
    snippet: str


class NoteHit(BaseModel):
    """A note returned by filtered semantic search, built from a Qdrant point.

    Fields other than the path and score have defaults, because older points
    may have been indexed before that field was stored in the payload.

    Attributes:
        filepath: Path of the note relative to the vault's 'Processed' folder.
        score: Cosine similarity between the query and the note vector.
        tags: Topic tags of the note.
        created_at: When the note was created, timezone-aware.
        note_type: Note kind from the frontmatter, e.g. 'Analysed'.
        snippet: The beginning of the note's text on one line.
    """

    filepath: str
    score: float
    tags: list[str] = Field(default_factory=list)
    created_at: datetime | None = None
    note_type: str | None = None
    snippet: str = ""
