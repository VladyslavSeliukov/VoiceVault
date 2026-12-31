import random

from answers.models import Answer, Review


def next_answer(reviewer_id: int | None) -> Answer | None:
    """Choose the answer a person has to review now.

    The judge accepts three answers of four. To see enough of its rejections, a coin
    decides from which half the next answer comes. A strict turn would let the
    reviewer guess the verdict. The coin is seeded with the number of finished
    reviews, so reloading the page does not replace an inconvenient answer.

    Args:
        reviewer_id: Id of the person. Callers check first that it is a reviewer, so
            it is never None in practice; the type is that of any site visitor.

    Returns:
        The answer, or None if the person has reviewed everything.
    """
    done = Review.objects.filter(reviewer=reviewer_id).count()
    rejected = random.Random(f"{reviewer_id}:{done}").random() < 0.5
    left = Answer.objects.exclude(reviews__reviewer=reviewer_id)
    return left.filter(verdict__rejected=rejected).first() or left.first()
