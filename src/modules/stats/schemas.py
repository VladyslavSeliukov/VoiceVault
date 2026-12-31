from datetime import date

from pydantic import BaseModel


class WeekCount(BaseModel):
    """How many notes were made in one week.

    Attributes:
        start: Monday the week starts with.
        notes: Number of notes, 0 for a week without any.
    """

    start: date
    notes: int


class TagCount(BaseModel):
    """How many notes have a tag."""

    tag: str
    notes: int


class MonthLength(BaseModel):
    """How long the notes of one month are.

    Attributes:
        start: First day of the month.
        words: Average number of words in a note, rounded.
    """

    start: date
    words: int


class Streak(BaseModel):
    """Days in a row with at least one note each."""

    days: int
    start: date
    end: date


class NoteStats(BaseModel):
    """What /stats says about the notes of the vault.

    Attributes:
        total: Number of notes.
        not_indexed: Notes the search does not know yet.
        weeks: The last weeks up to the current one, oldest first.
        tags: The most frequent tags, starting with the first.
        months: The last months that have notes, oldest first.
        streak: The longest streak; None if no note has a date.
    """

    total: int
    not_indexed: int
    weeks: list[WeekCount]
    tags: list[TagCount]
    months: list[MonthLength]
    streak: Streak | None
