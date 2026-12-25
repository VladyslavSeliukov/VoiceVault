import pytest

from modules.ai.budget import CUT_MARK, cut_to_tokens, estimate_tokens, fit_texts


def _text(tokens: int) -> str:
    """Build a text of short words with a known estimated size.

    Args:
        tokens: Size of the text; an even number, so it is exact.

    Returns:
        The text.
    """
    return "abcdef " * (tokens // 2)


@pytest.mark.parametrize(
    ("length", "tokens"), [(0, 0), (1, 1), (7, 2), (8, 3)], ids=str
)
def test_estimate_is_rounded_up(length: int, tokens: int) -> None:
    """A part of a token takes a whole one."""
    assert estimate_tokens("x" * length) == tokens


def test_text_that_fits_exactly_is_not_cut() -> None:
    """The limit itself is still allowed."""
    assert cut_to_tokens(_text(100), 100) == _text(100)


def test_cut_keeps_whole_words_and_is_marked() -> None:
    """The model sees the beginning and that the rest is missing."""
    cut = cut_to_tokens("one two three four five six seven eight", 8)

    # 8 tokens are 28 characters, 16 of them go to the mark.
    assert cut == "one two" + CUT_MARK


def test_no_room_for_the_mark_gives_nothing() -> None:
    """A mark without text would only waste the budget."""
    assert cut_to_tokens(_text(100), 4) == ""


@pytest.mark.parametrize("max_tokens", [5, 17, 50, 99])
@pytest.mark.parametrize("text", [_text(100), "x" * 350], ids=["words", "one_word"])
def test_cut_text_is_within_the_limit(text: str, max_tokens: int) -> None:
    """The mark counts too, and a text without spaces is no exception."""
    cut = cut_to_tokens(text, max_tokens)

    assert cut.endswith(CUT_MARK)
    assert estimate_tokens(cut) <= max_tokens


def test_texts_that_fit_together_are_not_changed() -> None:
    """A text over the equal share stays whole if the others leave it room."""
    texts = [_text(100), _text(20), _text(30)]

    assert fit_texts(texts, 150) == texts


def test_only_the_long_text_is_cut() -> None:
    """Short texts stay whole, the long one gets the rest, the order is kept."""
    long, short, medium = fit_texts([_text(3000), _text(300), _text(900)], 2600)

    assert (short, medium) == (_text(300), _text(900))
    assert long.endswith(CUT_MARK)
    assert 1390 < estimate_tokens(long) <= 1400


def test_long_first_text_leaves_room_for_the_others() -> None:
    """Three long texts are cut to a third each, up to a word, whatever their place."""
    fitted = fit_texts([_text(5000), _text(3000), _text(4000)], 3000)

    assert all(990 < estimate_tokens(text) <= 1010 for text in fitted)
    assert all(text.endswith(CUT_MARK) for text in fitted)


@pytest.mark.parametrize("max_tokens", [-100, 0, 1, 40, 333, 1000])
def test_budget_is_never_exceeded(max_tokens: int) -> None:
    """The sum stays within any budget, even one the notes already used up."""
    fitted = fit_texts([_text(700), _text(40), _text(400)], max_tokens)

    assert sum(map(estimate_tokens, fitted)) <= max(max_tokens, 0)


def test_no_texts() -> None:
    """Notes without transcripts are nothing to divide the budget between."""
    assert fit_texts([], 1000) == []
