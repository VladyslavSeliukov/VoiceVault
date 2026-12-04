from typing import Any

import yaml
from pydantic import ValidationError

from core.logger import logger
from modules.obsidian.schemas import NoteMeta, ParsedNote

_DELIMITER = "---\n"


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
