from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from modules.stats.calculations import (
    MONTHS,
    TOP_TAGS,
    WEEKS,
    average_length,
    calculate_stats,
    combine,
    longest_streak,
    notes_per_week,
    top_tags,
)
from modules.stats.schemas import MonthLength, NoteStats, Streak, TagCount

WARSAW = ZoneInfo("Europe/Warsaw")
UTC_ZONE = ZoneInfo("UTC")


def _days(*days: str | None) -> pd.DataFrame:
    """Return one note per given day; None is a note without a date."""
    return pd.DataFrame({"day": pd.to_datetime(pd.Series(days, dtype=object))})


def _notes(**created: datetime | None) -> pd.DataFrame:
    """Return the notes as they are read from the vault, named by the arguments."""
    tags: list[str] = []
    rows = [(name, moment, tags, 10) for name, moment in created.items()]
    return pd.DataFrame(rows, columns=["filepath", "created", "tags", "words"])


def _index(**modified: datetime) -> pd.DataFrame:
    """Return the rows of the search index, named by the arguments."""
    return pd.DataFrame(modified.items(), columns=["filepath", "last_modified"])


class TestCombine:
    """Tests for joining the vault with the search index."""

    def test_only_notes_of_the_vault_stay(self) -> None:
        """Verifies a new note is kept and the row of a deleted one is dropped."""
        moment = datetime(2026, 3, 1, 12, tzinfo=UTC)

        table = combine(
            _notes(known=moment, new=moment),
            _index(known=moment, deleted=moment),
            UTC_ZONE,
        )

        assert table["filepath"].tolist() == ["known", "new"]
        assert table["indexed"].tolist() == [True, False]

    def test_note_without_a_date_takes_it_from_the_index(self) -> None:
        """Verifies the index fills a gap and never replaces a known date."""
        march = datetime(2026, 3, 1, 12, tzinfo=UTC)
        april = datetime(2026, 4, 1, 12, tzinfo=UTC)

        table = combine(
            _notes(dated=march, old=None, unknown=None),
            _index(dated=april, old=april),
            UTC_ZONE,
        )

        days = table["day"].tolist()
        assert days[:2] == [pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-01")]
        assert pd.isna(days[2])

    def test_day_is_the_local_one(self) -> None:
        """Verifies a note made after midnight in Warsaw is not of the day before."""
        late = datetime(2026, 3, 1, 23, 30, tzinfo=UTC)

        table = combine(_notes(late=late), _index(), WARSAW)

        assert table["day"].tolist() == [pd.Timestamp("2026-03-02")]

    def test_date_without_a_zone_is_read_as_utc(self) -> None:
        """Verifies a date typed by hand works next to the ones the bot writes."""
        table = combine(
            _notes(typed=datetime(2026, 3, 1), saved=datetime(2026, 3, 2, tzinfo=UTC)),
            _index(),
            UTC_ZONE,
        )

        assert table["day"].dt.day.tolist() == [1, 2]


class TestNotesPerWeek:
    """Tests for the number of notes in the last weeks."""

    def test_weeks_start_on_monday_and_empty_ones_are_shown(self) -> None:
        """Verifies Sunday and Monday fall into different weeks, also over New Year."""
        # December 27 is a Sunday, January 1 belongs to the week of December 28.
        notes = _days("2026-12-07", "2026-12-27", "2026-12-28", "2027-01-01")

        weeks = notes_per_week(notes, today=date(2027, 1, 2))

        assert len(weeks) == WEEKS
        assert [(week.start.isoformat(), week.notes) for week in weeks[-4:]] == [
            ("2026-12-07", 1),
            ("2026-12-14", 0),
            ("2026-12-21", 1),
            ("2026-12-28", 2),
        ]

    @pytest.mark.parametrize("today", [date(2026, 12, 28), date(2027, 1, 3)])
    def test_current_week_is_the_last_on_any_day(self, today: date) -> None:
        """Verifies both ends of a week, its Monday and its Sunday."""
        assert notes_per_week(_days(), today)[-1].start == date(2026, 12, 28)

    def test_older_notes_are_left_out(self) -> None:
        """Verifies a pause of a year gives empty weeks and not old ones."""
        weeks = notes_per_week(_days("2025-12-31", None), today=date(2026, 12, 31))

        assert [week.notes for week in weeks] == [0] * WEEKS


class TestTopTags:
    """Tests for the most frequent tags."""

    def test_tags_are_counted_over_all_notes(self) -> None:
        """Verifies lists are taken apart and equal counts are sorted by name."""
        notes = pd.DataFrame({"tags": [["home", "work"], ["work"], [], ["car"]]})

        assert top_tags(notes) == [
            TagCount(tag="work", notes=2),
            TagCount(tag="car", notes=1),
            TagCount(tag="home", notes=1),
        ]

    def test_spelling_of_a_tag_does_not_matter(self) -> None:
        """Verifies tags typed by hand join the others, once per note."""
        notes = pd.DataFrame({"tags": [["Work", " work"], ["work"]]})

        assert top_tags(notes) == [TagCount(tag="work", notes=2)]

    def test_rare_tags_are_cut_off(self) -> None:
        """Verifies the list ends after the most frequent ones."""
        rare = [[f"tag{number:02}"] for number in range(TOP_TAGS)]
        notes = pd.DataFrame({"tags": [*rare, ["z"], ["z"]]})

        tags = [tag.tag for tag in top_tags(notes)]

        assert len(tags) == TOP_TAGS
        assert tags[0] == "z"
        assert f"tag{TOP_TAGS - 1:02}" not in tags


class TestAverageLength:
    """Tests for the average length of the notes by month."""

    def test_every_month_has_its_own_average(self) -> None:
        """Verifies months are not mixed and the same month of two years is not one."""
        days = _days("2025-03-01", "2026-03-31", "2026-03-01", None)
        notes = days.assign(words=[100, 10, 21, 999])

        assert average_length(notes) == [
            MonthLength(start=date(2025, 3, 1), words=100),
            MonthLength(start=date(2026, 3, 1), words=16),
        ]

    def test_only_the_last_months_are_shown(self) -> None:
        """Verifies a long history does not make the message endless."""
        months = pd.date_range("2024-01-01", periods=MONTHS + 3, freq="MS")
        notes = pd.DataFrame({"day": months, "words": 5})

        lengths = average_length(notes)

        assert len(lengths) == MONTHS
        assert lengths[-1].start == months[-1].date()


class TestLongestStreak:
    """Tests for the longest row of days with notes."""

    def test_longest_of_several_streaks_is_found(self) -> None:
        """Verifies the order of the notes and two notes a day do not matter."""
        notes = _days(
            "2026-03-07", "2026-03-03", "2026-03-01", "2026-03-02", "2026-03-02", None
        )

        assert longest_streak(notes) == Streak(
            days=3, start=date(2026, 3, 1), end=date(2026, 3, 3)
        )

    def test_one_note_is_a_streak_of_one_day(self) -> None:
        """Verifies the shortest possible history."""
        day = date(2026, 3, 1)

        assert longest_streak(_days("2026-03-01")) == Streak(days=1, start=day, end=day)

    def test_change_of_the_clocks_does_not_break_it(self) -> None:
        """Verifies the short day of March 29 still counts as a day in Warsaw."""
        moments: dict[str, Any] = {
            f"note{day}": datetime(2026, 3, day, 12, tzinfo=UTC) for day in (28, 29, 30)
        }

        streak = longest_streak(combine(_notes(**moments), _index(), WARSAW))

        assert streak is not None
        assert streak.days == 3


class TestCalculateStats:
    """Tests for the statistics as a whole."""

    def test_empty_vault(self) -> None:
        """Verifies a new user gets zeros and not an error."""
        stats = calculate_stats(_notes(), _index(), WARSAW, date(2026, 12, 31))

        assert stats == NoteStats(
            total=0, not_indexed=0, weeks=stats.weeks, tags=[], months=[], streak=None
        )
        assert [week.notes for week in stats.weeks] == [0] * WEEKS

    def test_all_parts_come_from_the_same_notes(self) -> None:
        """Verifies the parts are put together from the joined table."""
        moment = datetime(2026, 12, 30, 12, tzinfo=UTC)
        notes = _notes(old=None, new=moment, newer=moment).assign(
            tags=pd.Series([["work"], [], []])
        )

        stats = calculate_stats(notes, _index(old=moment), WARSAW, date(2026, 12, 31))

        day = date(2026, 12, 30)
        assert (stats.total, stats.not_indexed) == (3, 2)
        assert stats.weeks[-1].notes == 3
        assert stats.tags == [TagCount(tag="work", notes=1)]
        assert stats.months == [MonthLength(start=date(2026, 12, 1), words=10)]
        assert stats.streak == Streak(days=1, start=day, end=day)
