from datetime import datetime

from pydantic import BaseModel, Field


class NoteMeta(BaseModel):
    """Metadata stored in the YAML frontmatter of a vault note.

    Attributes:
        type: Note kind, e.g. 'Analysed' for LLM-processed notes.
        tags: Topic tags assigned to the note.
        source: Obsidian link to the raw transcript, e.g. '[[raw_voice_x.md]]'.
        created: When the note was created; None for notes written before
            this field existed.
    """

    type: str | None = None
    tags: list[str] = Field(default_factory=list)
    source: str | None = None
    created: datetime | None = None


class ParsedNote(BaseModel):
    """A vault note split into frontmatter metadata and markdown body.

    Attributes:
        meta: Parsed frontmatter; empty if the note has none or it is invalid.
        body: Markdown content after the frontmatter block.
    """

    meta: NoteMeta
    body: str
