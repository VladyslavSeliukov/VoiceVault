from datetime import date
from zoneinfo import ZoneInfo

import pandas as pd

from modules.stats.schemas import MonthLength, NoteStats, Streak, TagCount, WeekCount

WEEKS = 8
TOP_TAGS = 10
MONTHS = 12


def combine(
    notes: pd.DataFrame, index: pd.DataFrame, timezone: ZoneInfo
) -> pd.DataFrame:
    """Join the notes of the vault with what the search index knows about them.

    Every note stays, whether it is indexed or not. Index rows of deleted notes are
    dropped. A note without a creation date gets the modification time from the index,
    the same date the search uses for it.

    Args:
        notes: One row per note: filepath, created, tags and words.
        index: One row per indexed note: filepath and last_modified.
        timezone: The time zone that decides on which day a note was made.

    Returns:
        The notes with two more columns: "indexed", and "day", the local date without
        a time zone. The day is missing if neither side knows a date.
    """
    table = notes.merge(index, on="filepath", how="left", validate="one_to_one")
    created = pd.to_datetime(table["created"], utc=True)
    modified = pd.to_datetime(table["last_modified"], utc=True)
    local = created.fillna(modified).dt.tz_convert(timezone)
    # Without the zone every day has 24 hours, also when the clocks change.
    day = local.dt.tz_localize(None).dt.normalize()
    return table.assign(indexed=modified.notna(), day=day)


def notes_per_week(notes: pd.DataFrame, today: date) -> list[WeekCount]:
    """Count the notes of the last weeks, the current one included.

    Args:
        notes: Table with the column "day".
        today: The local date; its week is the last one.

    Returns:
        One entry per week, oldest first, also for weeks without notes.
    """
    counts = notes.dropna(subset=["day"]).set_index("day").resample("W").size()
    # "W" names a week after its Sunday.
    this_sunday = pd.Timestamp(today) + pd.offsets.Week(n=0, weekday=6)
    sundays = pd.date_range(end=this_sunday, periods=WEEKS, freq="W")
    mondays = sundays - pd.Timedelta(days=6)
    return [
        WeekCount(start=monday.date(), notes=count)
        for monday, count in zip(
            mondays, counts.reindex(sundays, fill_value=0), strict=True
        )
    ]


def top_tags(notes: pd.DataFrame) -> list[TagCount]:
    """Find the tags that most notes have.

    Args:
        notes: Table with the column "tags", a list in every row.

    Returns:
        The most frequent tags; equally frequent ones in alphabetical order.
    """
    tags = notes["tags"].explode().dropna().str.strip().str.lower()
    # A note with both "Work" and "work" counts once.
    tags = tags.reset_index().drop_duplicates()["tags"]
    counts = tags.value_counts().sort_index()
    top = counts.sort_values(ascending=False, kind="stable").head(TOP_TAGS)
    return [TagCount(tag=str(tag), notes=count) for tag, count in top.items()]


def average_length(notes: pd.DataFrame) -> list[MonthLength]:
    """Average the length of the notes by month.

    Args:
        notes: Table with the columns "day" and "words".

    Returns:
        The last months that have notes, oldest first.
    """
    dated = notes.dropna(subset=["day"])
    months = dated["day"].dt.to_period("M").dt.start_time
    averages = dated.groupby(months)["words"].mean().tail(MONTHS)
    return [
        MonthLength(start=month.date(), words=round(words))
        for month, words in zip(pd.DatetimeIndex(averages.index), averages, strict=True)
    ]


def longest_streak(notes: pd.DataFrame) -> Streak | None:
    """Find the longest row of days with at least one note each.

    Args:
        notes: Table with the column "day".

    Returns:
        The longest streak, the earliest of equally long ones, or None if no note
        has a date.
    """
    days = notes["day"].dropna().drop_duplicates().sort_values()
    if days.empty:
        return None

    # A gap starts a new streak, and the number of gaps so far is its number.
    starts_streak = days.diff() != pd.Timedelta(days=1)
    streaks = days.groupby(starts_streak.cumsum()).agg(["size", "min", "max"])
    longest = streaks.nlargest(1, "size").iloc[0]
    return Streak(
        days=longest["size"], start=longest["min"].date(), end=longest["max"].date()
    )


def calculate_stats(
    notes: pd.DataFrame, index: pd.DataFrame, timezone: ZoneInfo, today: date
) -> NoteStats:
    """Calculate everything /stats shows.

    Args:
        notes: One row per note: filepath, created, tags and words.
        index: One row per indexed note: filepath and last_modified.
        timezone: The time zone of the user.
        today: The date in that time zone.

    Returns:
        The statistics.
    """
    table = combine(notes, index, timezone)
    return NoteStats(
        total=len(table),
        not_indexed=(~table["indexed"]).sum(),
        weeks=notes_per_week(table, today),
        tags=top_tags(table),
        months=average_length(table),
        streak=longest_streak(table),
    )
