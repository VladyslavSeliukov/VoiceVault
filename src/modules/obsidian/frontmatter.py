import re
import textwrap
from typing import Any

import yaml
from pydantic import ValidationError

from core.logger import logger
from modules.obsidian.schemas import NoteMeta, ParsedNote

_DELIMITER = "---\n"
# A space after the hashes tells a heading from an Obsidian "#tag".
_HEADING = re.compile(r"#{1,6}\s")
# Obsidian also allows a label after the target: "[[note.md|label]]".
_LINK_TARGET = re.compile(r"\[\[([^\[\]|]+)")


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


def transcript_filename(meta: NoteMeta) -> str | None:
    """Take the filename of the raw transcript out of a note's 'source' link.

    The name comes from a file the user can edit, so it is not checked here to
    be a safe path: whoever opens the file has to do that.

    Args:
        meta: Metadata of a processed note.

    Returns:
        The filename with its extension, which Obsidian may leave out of a link,
        or None if the note has no link.
    """
    link = _LINK_TARGET.search(meta.source or "")
    if link is None:
        return None
    return link[1].strip().removesuffix(".md") + ".md"


def make_snippet(body: str, max_chars: int) -> str:
    """Cut the beginning of a note's text down to one short line.

    Headings are dropped: every processed note starts with the same
    "## Summary", which says nothing about the note.

    Args:
        body: Markdown body of the note, without the frontmatter.
        max_chars: Longest snippet to return, including the ellipsis.

    Returns:
        The text on one line, cut at a word boundary and ending with an
        ellipsis if something was left out.
    """
    lines = [line for line in body.splitlines() if not _HEADING.match(line)]
    return textwrap.shorten(" ".join(lines), width=max_chars, placeholder="…")
