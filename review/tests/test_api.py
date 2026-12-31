from typing import Any

import pytest
from django.contrib.auth.models import User
from django.db import connection
from django.test.utils import CaptureQueriesContext
from rest_framework.test import APIClient

from answers.models import Answer, Review
from tests.conftest import MakeAnswer

pytestmark = pytest.mark.django_db

NEXT, REVIEWS, RESULTS = "/api/answers/next/", "/api/reviews/", "/api/results/"


def _body(answer: Answer, **changes: Any) -> dict[str, Any]:
    """Return a valid review of an answer."""
    return {"answer": answer.pk, "invented": "no", "missing_facts": [], **changes}


@pytest.mark.parametrize("address", [NEXT, REVIEWS, RESULTS])
def test_only_reviewers_get_in(outsider: User, address: str) -> None:
    """Verifies neither a stranger nor a colleague without the right sees anything."""
    client = APIClient()
    assert client.get(address).status_code in {401, 403}

    client.force_authenticate(outsider)
    assert client.get(address).status_code == 403


def test_next_answer_does_not_give_the_verdict_away(
    api: APIClient, make_answer: MakeAnswer
) -> None:
    """Verifies the reviewer sees neither the verdict nor who wrote the answer."""
    make_answer("one", missing=("red",), claims=("secret-claim",))

    response = api.get(NEXT)

    assert set(response.json()) == {
        "id",
        "question",
        "dialog",
        "notes",
        "text",
        "facts",
    }
    assert "secret" not in response.content.decode()


def test_review_is_answered_with_the_verdict(
    api: APIClient, reviewer: User, make_answer: MakeAnswer
) -> None:
    """Verifies the review is saved under the own name and then compared."""
    answer = make_answer("one", missing=("red",), claims=("secret-claim",))
    red = answer.facts.get(text="red")

    response = api.post(
        REVIEWS, _body(answer, invented="yes", missing_facts=[red.pk]), format="json"
    )

    assert response.status_code == 201
    assert response.json()["agrees"] is True
    assert response.json()["verdict"]["unsupported_claims"] == ["secret-claim"]
    review = Review.objects.get()
    assert review.reviewer == reviewer
    assert list(review.missing_facts.all()) == [red]
    assert api.get(NEXT).status_code == 204


def test_review_is_final(api: APIClient, make_answer: MakeAnswer) -> None:
    """Verifies nobody can correct a review after seeing the verdict."""
    answer = make_answer("one", claims=("x",))
    review = api.post(REVIEWS, _body(answer), format="json").json()
    address = f"{REVIEWS}{review['id']}/"

    assert api.post(REVIEWS, _body(answer), format="json").status_code == 400
    assert api.patch(address, {"invented": "yes"}).status_code == 405
    assert api.delete(address).status_code == 405


def test_wrong_reviews_are_refused(api: APIClient, make_answer: MakeAnswer) -> None:
    """Verifies the turn, the facts and forgotten fields are checked."""
    first, second = make_answer("one"), make_answer("two")
    foreign = second.facts.first()
    assert foreign is not None
    forgotten = {"answer": first.pk, "invented": "no"}

    for body, field in [
        (_body(second), "answer"),
        (_body(first, missing_facts=[foreign.pk]), "missing_facts"),
        (_body(first, invented="maybe"), "invented"),
        (forgotten, "missing_facts"),
    ]:
        response = api.post(REVIEWS, body, format="json")
        assert (response.status_code, list(response.json())) == (400, [field])
    assert not Review.objects.exists()


def test_reviews_of_others_are_not_visible(
    api: APIClient, reviewer: User, colleague: User, make_answer: MakeAnswer
) -> None:
    """Verifies the list, a single review and the results are the own ones."""
    answer = make_answer("one")
    foreign = Review.objects.create(answer=answer, reviewer=colleague, invented="yes")
    own = Review.objects.create(answer=answer, reviewer=reviewer, invented="no")

    listed = api.get(REVIEWS).json()["results"]

    assert [review["id"] for review in listed] == [own.pk]
    assert api.get(f"{REVIEWS}{foreign.pk}/").status_code == 404
    assert api.get(RESULTS).json()["reviewed"] == 1


def test_list_is_filtered_and_paged(
    api: APIClient, reviewer: User, make_answer: MakeAnswer
) -> None:
    """Verifies one opinion can be picked and long lists come in pages."""
    for number in range(21):
        Review.objects.create(
            answer=make_answer(f"case{number}"),
            reviewer=reviewer,
            invented="yes" if number else "debatable",
        )

    assert len(api.get(REVIEWS).json()["results"]) == 20
    assert api.get(REVIEWS, {"page": 2}).json()["count"] == 21
    assert api.get(REVIEWS, {"invented": "debatable"}).json()["count"] == 1
    assert api.get(REVIEWS, {"invented": "maybe"}).status_code == 400


def test_longer_list_needs_no_more_queries(
    api: APIClient, reviewer: User, make_answer: MakeAnswer
) -> None:
    """Verifies the verdicts are loaded together and not review by review."""

    def queries_with_one_more_review(number: int) -> int:
        """Return how many queries the list takes."""
        answer = make_answer(f"case{number}", missing=("red",))
        Review.objects.create(answer=answer, reviewer=reviewer, invented="no")
        with CaptureQueriesContext(connection) as queries:
            assert len(api.get(REVIEWS).json()["results"]) == number + 1
        return len(queries)

    counts = [queries_with_one_more_review(number) for number in range(4)]

    # The first request also loads the rights of the person.
    assert counts[1] == counts[3]


def test_results(api: APIClient, make_answer: MakeAnswer) -> None:
    """Verifies the numbers reach the client."""
    answer = make_answer("one", claims=("x",))
    api.post(REVIEWS, _body(answer, invented="yes"), format="json")

    assert api.get(RESULTS).json()["invented"] == {
        "overall": None,
        "accepted_by_judge": {"agreed": 0, "total": 0},
        "rejected_by_judge": {"agreed": 1, "total": 1},
    }
