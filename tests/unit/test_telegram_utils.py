from modules.telegram.utils import split_message


def test_text_within_limit_is_one_part() -> None:
    """Verifies a short answer is sent as it is."""
    assert split_message("short answer", limit=20) == ["short answer"]


def test_cuts_at_paragraph_break_first() -> None:
    """Verifies a paragraph is not split when a paragraph break fits."""
    text = "first line\nsecond line\n\nthird"

    assert split_message(text, limit=25) == ["first line\nsecond line", "third"]


def test_falls_back_to_line_break_then_space() -> None:
    """Verifies the cut moves to a smaller boundary when no paragraph fits."""
    assert split_message("one two\nthree", limit=10) == ["one two", "three"]
    assert split_message("one two three", limit=10) == ["one two", "three"]


def test_cuts_a_word_only_when_there_is_no_space() -> None:
    """Verifies one endless word is cut at the limit instead of looping."""
    assert split_message("x" * 25, limit=10) == ["x" * 10, "x" * 10, "x" * 5]


def test_every_part_fits_and_no_text_is_lost() -> None:
    """Verifies a long multi-paragraph text keeps every word, in order."""
    text = "\n\n".join(f"paragraph {i} " + "word " * 30 for i in range(20))

    parts = split_message(text, limit=300)

    assert all(len(part) <= 300 for part in parts)
    assert " ".join(parts).split() == text.split()
