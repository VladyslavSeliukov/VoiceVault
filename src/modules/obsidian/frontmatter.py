from datetime import datetime
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

from core.logger import logger

_DELIMITER = "---\n"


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


def parse_note(text: str) -> ParsedNote:
    """Split a markdown note into frontmatter metadata and body.

    Notes without a complete frontmatter block are returned as body-only.
    Invalid YAML or unexpected field types are logged and yield empty
    metadata, so one broken note never stops vault indexing.

    Args:
        text: Full text of the markdown file.

    Returns:
        The parsed metadata and the remaining markdown body.
    """
    if not text.startswith(_DELIMITER):
        return ParsedNote(meta=NoteMeta(), body=text)

    parts = text.split(_DELIMITER, 2)
    if len(parts) < 3:
        return ParsedNote(meta=NoteMeta(), body=text)

    _, raw_meta, body = parts
    body = body.lstrip("\n")

    try:
        data: Any = yaml.safe_load(raw_meta)
        if not isinstance(data, dict):
            return ParsedNote(meta=NoteMeta(), body=body)
        clean = {key: value for key, value in data.items() if value is not None}
        meta = NoteMeta.model_validate(clean)
    except (yaml.YAMLError, ValidationError):
        logger.warning("[obsidian] Invalid frontmatter, indexing note without it")
        meta = NoteMeta()

    return ParsedNote(meta=meta, body=body)
