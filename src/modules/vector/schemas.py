from datetime import datetime

from pydantic import BaseModel, Field


class NoteHit(BaseModel):
    """A note returned by filtered semantic search, built from a Qdrant point.

    Metadata fields have defaults because points indexed before tags and dates
    were stored in the payload only contain 'filepath'.

    Attributes:
        filepath: Path of the note relative to the vault's 'Processed' folder.
        score: Cosine similarity between the query and the note vector.
        tags: Topic tags of the note.
        created_at: When the note was created, timezone-aware.
        note_type: Note kind from the frontmatter, e.g. 'Analysed'.
    """

    filepath: str
    score: float
    tags: list[str] = Field(default_factory=list)
    created_at: datetime | None = None
    note_type: str | None = None
