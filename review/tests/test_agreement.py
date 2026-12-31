import pytest
from django.contrib.auth.models import User

from answers.agreement import Comparison, compare, summarize, with_verdicts
from answers.models import Answer, Review
from tests.conftest import MakeAnswer

pytestmark = pytest.mark.django_db


def _review(
    answer: Answer, user: User, invented: str, missing: tuple[str, ...] = ()
) -> Review:
    """Return a saved review of an answer."""
    review = Review.objects.create(answer=answer, reviewer=user, invented=invented)
    review.missing_facts.set(answer.facts.filter(text__in=missing))
    return review


@pytest.mark.parametrize(
    ("invented", "missing", "expected"),
    [
        ("yes", ("red",), Comparison(facts=True, invented=True)),
        ("no", ("red",), Comparison(facts=True, invented=False)),
        ("yes", ("blue",), Comparison(facts=False, invented=True)),
        ("yes", ("red", "blue"), Comparison(facts=False, invented=True)),
        ("debatable", ("red",), Comparison(facts=True, invented=None)),
    ],
)
def test_review_is_compared_with_the_verdict(
    reviewer: User,
    make_answer: MakeAnswer,
    invented: str,
    missing: tuple[str, ...],
    expected: Comparison,
) -> None:
    """Verifies the same number of missing facts is not enough, they must be equal."""
    answer = make_answer("one", missing=("red",), claims=("x",))

    assert compare(_review(answer, reviewer, invented, missing)) == expected


def test_halves_count_by_their_real_size(
    reviewer: User, make_answer: MakeAnswer
) -> None:
    """Verifies the many rejected answers in the queue do not distort the result.

    The judge rejected 1 of 4 answers. The person agrees with that rejection never
    and with acceptance always: 75% of all answers and not half of the two reviewed.
    """
    good = [make_answer(f"good{number}") for number in range(3)]
    bad = make_answer("bad", claims=("x",))
    _review(good[0], reviewer, "no")
    _review(bad, reviewer, "no")

    summary = summarize(with_verdicts(Review.objects.all()))

    assert summary.reviewed == 2
    assert summary.invented.accepted.share == 1
    assert summary.invented.rejected.share == 0
    assert summary.invented.overall == 0.75
    assert summary.facts.overall == 1


def test_debatable_answers_are_counted_apart(
    reviewer: User, make_answer: MakeAnswer
) -> None:
    """Verifies they are neither agreement nor disagreement about inventions."""
    _review(make_answer("one"), reviewer, "debatable")

    summary = summarize(with_verdicts(Review.objects.all()))

    assert (summary.reviewed, summary.debatable) == (1, 1)
    assert summary.invented.accepted.total == 0
    assert summary.facts.accepted.total == 1


def test_one_half_is_not_enough_for_a_result(
    reviewer: User, make_answer: MakeAnswer
) -> None:
    """Verifies no number is shown before both halves have reviews."""
    make_answer("bad", claims=("x",))
    _review(make_answer("good"), reviewer, "no")

    assert summarize(with_verdicts(Review.objects.all())).invented.overall is None
