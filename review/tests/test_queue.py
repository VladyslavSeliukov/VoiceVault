import pytest
from django.contrib.auth.models import User

from answers.models import Answer, Review
from answers.queue import next_answer
from tests.conftest import MakeAnswer

pytestmark = pytest.mark.django_db


def _review_next(user: User) -> Answer:
    """Return the next answer after reviewing it."""
    answer = next_answer(user.pk)
    assert answer is not None
    Review.objects.create(answer=answer, reviewer=user, invented="no")
    return answer


def test_answer_stays_until_it_is_reviewed(
    reviewer: User, make_answer: MakeAnswer
) -> None:
    """Verifies reloading the page is no way around a hard answer."""
    for number in range(4):
        make_answer(f"good{number}")
        make_answer(f"bad{number}", claims=("x",))

    assert len({next_answer(reviewer.pk) for _ in range(20)}) == 1


def test_everything_is_reviewed_once(reviewer: User, make_answer: MakeAnswer) -> None:
    """Verifies the queue goes on when one half is empty, and then ends."""
    for number in range(5):
        make_answer(f"good{number}")
    make_answer("bad", claims=("x",))

    assert len({_review_next(reviewer) for _ in range(6)}) == 6
    assert next_answer(reviewer.pk) is None


def test_rejected_answers_come_more_often_than_they_are(
    reviewer: User, make_answer: MakeAnswer
) -> None:
    """Verifies about half of the queue is rejected, in an order nobody can guess."""
    for number in range(40):
        make_answer(f"good{number:02}")
        make_answer(f"bad{number:02}", missing=("red",))

    rejected = [_review_next(reviewer).verdict.rejected for _ in range(40)]

    assert 12 <= sum(rejected) <= 28
    turns = sum(one != two for one, two in zip(rejected, rejected[1:], strict=False))
    assert turns < 35


def test_reviews_of_others_do_not_shorten_the_queue(
    reviewer: User, colleague: User, make_answer: MakeAnswer
) -> None:
    """Verifies two people can review the same answer."""
    answer = make_answer("one")
    _review_next(colleague)

    assert next_answer(reviewer.pk) == answer
