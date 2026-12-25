from collections.abc import Sequence
from math import ceil

# An estimate, not a tokenizer. Measured on qwen3.5:9b, transcripts have 3.8 to
# 4.4 characters per token, so their real size is below the estimate.
CHARS_PER_TOKEN = 3.5
CUT_MARK = "\n[text cut here]"


def estimate_tokens(text: str) -> int:
    """Estimate how many tokens of the context window a text takes.

    Args:
        text: Text for the prompt.

    Returns:
        The estimate, rounded up.
    """
    return ceil(len(text) / CHARS_PER_TOKEN)


def cut_to_tokens(text: str, max_tokens: int) -> str:
    """Keep the beginning of a text that is too long, up to a whole word.

    The cut is marked, so the model can tell that something is missing from
    something that was never said.

    Args:
        text: Text to shorten.
        max_tokens: Most tokens it may take, the mark included.

    Returns:
        The text itself if it fits, otherwise its beginning with the mark; an
        empty string if there is no room even for the mark.
    """
    if estimate_tokens(text) <= max_tokens:
        return text
    room = int(max_tokens * CHARS_PER_TOKEN) - len(CUT_MARK)
    if room <= 0:
        return ""
    return text[:room].rsplit(" ", 1)[0].rstrip() + CUT_MARK


def fit_texts(texts: Sequence[str], max_tokens: int) -> list[str]:
    """Shorten texts so that together they fit into a token budget.

    Every text gets an equal share, and what short ones leave unused goes to the
    longer ones. So one long text cannot push the others out.

    Args:
        texts: Texts for the prompt.
        max_tokens: Most tokens they may take together.

    Returns:
        The texts in the same order, cut where needed.
    """
    fitted = list(texts)
    left = max_tokens
    # Shortest first: only then is it known how much is left for the longer ones.
    shortest_first = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for done, i in enumerate(shortest_first):
        share = left // (len(texts) - done)
        fitted[i] = cut_to_tokens(texts[i], share)
        left -= estimate_tokens(fitted[i])
    return fitted
