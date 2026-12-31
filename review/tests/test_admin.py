from typing import Any

import pytest
from django.contrib.auth.models import User
from django.db import connection
from django.test import Client
from django.test.utils import CaptureQueriesContext
from django.urls import reverse

from answers.models import Answer, Review
from tests.conftest import MakeAnswer

pytestmark = pytest.mark.django_db

LIST = "/admin/answers/answer/"


def _page(answer: Answer) -> str:
    """Return the address of an answer."""
    return reverse("admin:answers_answer_change", args=[answer.pk])


def _form(**fields: Any) -> dict[str, Any]:
    """Return a filled in form of a review."""
    counters = {"TOTAL_FORMS": 1, "INITIAL_FORMS": 0}
    return {f"reviews-{name}": value for name, value in counters.items()} | {
        f"reviews-0-{name}": value for name, value in fields.items()
    }


def test_start_page_leads_to_the_next_answer(
    site: Client, make_answer: MakeAnswer
) -> None:
    """Verifies one address is enough to start working."""
    answer = make_answer("one")

    response = site.get("/", follow=True)

    assert response.redirect_chain[-1][0] == _page(answer)


def test_stranger_has_to_sign_in(client: Client, make_answer: MakeAnswer) -> None:
    """Verifies the notes are not public."""
    response = client.get(_page(make_answer("one")))

    assert response.status_code == 302
    assert response["Location"].startswith("/admin/login/")


def test_staff_without_the_right_sees_nothing(
    outsider: User, make_answer: MakeAnswer
) -> None:
    """Verifies signing in is not enough, not even for the own pages."""
    client = Client()
    client.force_login(outsider)

    for address in (LIST, _page(make_answer("one")), f"{LIST}next/", f"{LIST}results/"):
        assert client.get(address).status_code == 403


def test_verdict_is_hidden_until_the_review(
    site: Client, reviewer: User, make_answer: MakeAnswer
) -> None:
    """Verifies the page asks first and reveals the verdict and the author later."""
    answer = make_answer("one", missing=("red",), claims=("secret-claim",))
    red = answer.facts.get(text="red")
    before = site.get(_page(answer)).content.decode()

    after = site.post(
        _page(answer), _form(invented="no", missing_facts=[red.pk]), follow=True
    ).content.decode()

    assert "Text one" in before
    assert "secret" not in before
    for revealed in ("secret-claim", "secret-model", "Not stated: red"):
        assert revealed in after
    review = Review.objects.get()
    assert review.reviewer == reviewer
    assert list(review.missing_facts.all()) == [red]


def test_list_does_not_name_the_author(site: Client, make_answer: MakeAnswer) -> None:
    """Verifies the list gives nothing away about the next answer."""
    make_answer("one", claims=("secret-claim",))

    assert "secret" not in site.get(LIST).content.decode()


def test_form_without_an_opinion_is_not_saved(
    site: Client, make_answer: MakeAnswer
) -> None:
    """Verifies an empty form comes back with an error and reveals nothing."""
    answer = make_answer("one", claims=("secret-claim",))

    page = site.post(_page(answer), _form(), follow=True).content.decode()

    assert "This field is required." in page
    assert "secret" not in page
    assert not Review.objects.exists()


def test_review_cannot_be_changed(site: Client, make_answer: MakeAnswer) -> None:
    """Verifies a second form for the same answer is refused."""
    answer = make_answer("one")
    site.post(_page(answer), _form(invented="no"))

    response = site.post(_page(answer), _form(invented="yes"))

    assert response.status_code == 403
    assert Review.objects.get().invented == "no"


def test_answers_cannot_be_picked(site: Client, make_answer: MakeAnswer) -> None:
    """Verifies an answer whose turn has not come is not shown."""
    make_answer("one")
    later = make_answer("two")

    page = site.get(_page(later), follow=True).content.decode()

    assert "Text two" not in page
    assert "Question two?" not in site.get(LIST).content.decode()


def test_facts_of_other_answers_are_not_offered(
    site: Client, make_answer: MakeAnswer
) -> None:
    """Verifies a review cannot name a fact of another answer."""
    answer, other = make_answer("one"), make_answer("two")
    foreign = other.facts.first()
    assert foreign is not None

    site.post(_page(answer), _form(invented="no", missing_facts=[foreign.pk]))

    assert not Review.objects.exists()


def test_note_cannot_bring_html_into_the_page(
    site: Client, make_answer: MakeAnswer
) -> None:
    """Verifies texts of a model are shown and not executed."""
    answer = make_answer("one")
    Answer.objects.filter(pk=answer.pk).update(notes="<script>alert(1)</script>")

    page = site.get(_page(answer)).content.decode()

    assert "<script>alert(1)" not in page
    assert "&lt;script&gt;alert(1)" in page


def test_longer_list_needs_no_more_queries(
    site: Client, reviewer: User, make_answer: MakeAnswer
) -> None:
    """Verifies the list does not ask the database once per row."""

    def queries_with_one_more_review(number: int) -> int:
        """Return how many queries the list takes."""
        answer = make_answer(f"case{number}", missing=("red",))
        Review.objects.create(answer=answer, reviewer=reviewer, invented="no")
        with CaptureQueriesContext(
            connection,
        ) as queries:
            assert site.get(LIST).status_code == 200
        return len(queries)

    counts = [queries_with_one_more_review(number) for number in range(4)]

    assert counts[1] == counts[3]


def test_results_name_the_disagreements(
    site: Client, reviewer: User, colleague: User, make_answer: MakeAnswer
) -> None:
    """Verifies only own reviews count and only real disagreements are listed."""
    agreed, disputed = make_answer("one"), make_answer("two", claims=("x",))
    for answer, user in [(agreed, reviewer), (disputed, reviewer), (agreed, colleague)]:
        Review.objects.create(answer=answer, reviewer=user, invented="no")

    page = site.get(f"{LIST}results/").content.decode()

    assert "Reviewed: 2" in page
    assert "Question two?" in page
    assert "Question one?" not in page
    assert "50%" in page


def test_finished_queue_leads_to_the_results(site: Client) -> None:
    """Verifies the last review does not end on an error page."""
    response = site.get(f"{LIST}next/")

    assert response["Location"] == f"{LIST}results/"
