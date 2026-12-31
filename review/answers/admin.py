from typing import Any

from django import forms
from django.contrib import admin
from django.core.exceptions import PermissionDenied
from django.db.models import Prefetch, Q, QuerySet
from django.forms import BaseInlineFormSet, ModelMultipleChoiceField
from django.http import HttpRequest, HttpResponse, HttpResponseBase
from django.shortcuts import redirect
from django.template.response import TemplateResponse
from django.urls import URLPattern, path
from django.utils.html import format_html, format_html_join
from django.utils.safestring import SafeString

from answers.agreement import compare, summarize, with_verdicts
from answers.models import REVIEW_PERMISSION, Answer, Fact, Review
from answers.queue import next_answer

admin.site.site_header = "VoiceVault: is the judge right?"
admin.site.site_title = "VoiceVault review"

ASKED = ("asked", "dialog_text", "answer_text", "notes_text")
REVEALED = ("verdict_text", "origin")


def _as_written(text: str) -> SafeString:
    """Return a long text that keeps its line breaks, escaped."""
    return format_html('<div style="white-space: pre-wrap">{}</div>', text)


def _own_review(answer: Answer, request: HttpRequest) -> Review | None:
    """Return what the person who looks at an answer said about it, if anything."""
    reviews = with_verdicts(Review.objects.filter(reviewer=request.user.pk))
    return reviews.filter(answer=answer).first()


class ReviewInline(admin.StackedInline[Review, Answer]):
    """The form under the answer. After saving it shows what was said."""

    model = Review
    fields = ("invented", "missing_facts", "comment")
    radio_fields = {"invented": admin.VERTICAL}
    # Exactly one form, and it may not be left empty.
    extra = 0
    min_num = 1
    max_num = 1
    verbose_name_plural = "Your review"

    def get_queryset(self, request: HttpRequest) -> QuerySet[Review]:
        """Hide what other people said.

        Args:
            request: The request.

        Returns:
            Only own reviews.
        """
        return super().get_queryset(request).filter(reviewer=request.user.pk)

    def has_view_permission(
        self, request: HttpRequest, obj: Answer | None = None
    ) -> bool:
        """Let reviewers see their reviews.

        Args:
            request: The request.
            obj: The answer.

        Returns:
            Whether the person is a reviewer.
        """
        return request.user.has_perm(REVIEW_PERMISSION)

    def has_add_permission(  # type: ignore[override]
        self, request: HttpRequest, obj: Answer | None
    ) -> bool:
        """Offer the form only for the answer whose turn it is.

        Args:
            request: The request.
            obj: The answer.

        Returns:
            Whether the form is shown.
        """
        return AnswerAdmin.is_next(request, obj)

    def has_change_permission(
        self, request: HttpRequest, obj: Answer | None = None
    ) -> bool:
        """Keep reviews as they are: their author has seen the verdict.

        Args:
            request: The request.
            obj: The answer.

        Returns:
            Always False.
        """
        return False

    def has_delete_permission(
        self, request: HttpRequest, obj: Answer | None = None
    ) -> bool:
        """Keep reviews, otherwise one could be given again.

        Args:
            request: The request.
            obj: The answer.

        Returns:
            Always False.
        """
        return False

    def formfield_for_manytomany(
        self, db_field: Any, request: HttpRequest, **kwargs: Any
    ) -> ModelMultipleChoiceField[Fact] | None:
        """Offer the facts of this answer as checkboxes.

        Args:
            db_field: The field, there is only missing_facts.
            request: The request; its address names the answer.
            **kwargs: Options of the field.

        Returns:
            The form field.
        """
        assert request.resolver_match is not None
        answer_id = request.resolver_match.kwargs["object_id"]
        kwargs["queryset"] = Fact.objects.filter(answer=answer_id)
        kwargs["widget"] = forms.CheckboxSelectMultiple
        kwargs["label"] = "Facts the answer does NOT state"
        kwargs["help_text"] = "Leave all empty if the answer states every fact."
        return super().formfield_for_manytomany(db_field, request, **kwargs)


@admin.register(Answer)
class AnswerAdmin(admin.ModelAdmin[Answer]):
    """Answers of a reviewer: the finished ones and the next one."""

    list_display = ("question", "reviewed_at", "agrees")
    inlines = (ReviewInline,)

    @staticmethod
    def is_next(request: HttpRequest, answer: Answer | None) -> bool:
        """Tell whether a person may review an answer now.

        Args:
            request: The request of the person.
            answer: The answer.

        Returns:
            True if the person is a reviewer and it is the turn of this answer.
        """
        if answer is None or not request.user.has_perm(REVIEW_PERMISSION):
            return False
        return answer == next_answer(request.user.pk)

    def has_view_permission(
        self, request: HttpRequest, obj: Answer | None = None
    ) -> bool:
        """Let reviewers in; which answers they see is up to get_queryset().

        Args:
            request: The request.
            obj: The answer, None for the list.

        Returns:
            Whether the person is a reviewer.
        """
        return request.user.has_perm(REVIEW_PERMISSION)

    def has_change_permission(
        self, request: HttpRequest, obj: Answer | None = None
    ) -> bool:
        """Allow the page to be saved only while it has a form.

        Args:
            request: The request.
            obj: The answer, None for the list.

        Returns:
            Whether there is something to save.
        """
        return self.is_next(request, obj)

    def has_add_permission(self, request: HttpRequest) -> bool:
        """Leave adding answers to the import.

        Args:
            request: The request.

        Returns:
            Always False.
        """
        return False

    def has_delete_permission(
        self, request: HttpRequest, obj: Answer | None = None
    ) -> bool:
        """Keep the answers: the results are about all of them.

        Args:
            request: The request.
            obj: The answer.

        Returns:
            Always False.
        """
        return False

    def get_queryset(self, request: HttpRequest) -> QuerySet[Answer]:
        """Show no answer in advance, so nobody can pick the easy ones.

        Args:
            request: The request.

        Returns:
            Answers with an own review and the next one, with what the list shows.
        """
        reviews = Review.objects.filter(reviewer=request.user.pk)
        upcoming = next_answer(request.user.pk)
        visible = Q(pk__in=reviews.values("answer")) | Q(
            pk=upcoming.pk if upcoming else None
        )
        return (
            super()
            .get_queryset(request)
            .filter(visible)
            .prefetch_related(
                Prefetch("reviews", with_verdicts(reviews), to_attr="own_reviews")
            )
        )

    def get_fields(
        self, request: HttpRequest, obj: Answer | None = None
    ) -> tuple[str, ...]:
        """Reveal the verdict only after the review.

        Args:
            request: The request.
            obj: The answer.

        Returns:
            Names of the methods that show the parts of the page.
        """
        if obj is not None and _own_review(obj, request):
            return ASKED + REVEALED
        return ASKED

    def get_readonly_fields(
        self, request: HttpRequest, obj: Answer | None = None
    ) -> tuple[str, ...]:
        """Make everything but the review read-only.

        Args:
            request: The request.
            obj: The answer.

        Returns:
            All fields of the page.
        """
        return self.get_fields(request, obj)

    @admin.display(description="Question")
    def asked(self, answer: Answer) -> str:
        """Show the question.

        Args:
            answer: The answer.

        Returns:
            The question.
        """
        return answer.question

    @admin.display(description="Dialog")
    def dialog_text(self, answer: Answer) -> str:
        """Show the dialog the question is from.

        Args:
            answer: The answer.

        Returns:
            One line per turn, or a dash.
        """
        return _as_written("\n\n".join(answer.dialog)) if answer.dialog else "-"

    @admin.display(description="Notes the model saw")
    def notes_text(self, answer: Answer) -> str:
        """Show what the answer may be based on.

        Args:
            answer: The answer.

        Returns:
            The notes, or a dash if the model saw none. They may take several
            screens, so they scroll in a box and the form stays in reach.
        """
        if not answer.notes:
            return "-"
        return format_html(
            '<div style="max-height: 25em; overflow: auto">{}</div>',
            _as_written(answer.notes),
        )

    @admin.display(description="Answer to check")
    def answer_text(self, answer: Answer) -> str:
        """Show the answer.

        Args:
            answer: The answer.

        Returns:
            The text.
        """
        return _as_written(answer.text)

    @admin.display(description="What the judge said")
    def verdict_text(self, answer: Answer) -> str:
        """Show the verdict.

        Args:
            answer: A reviewed answer.

        Returns:
            Everything the judge found wrong.
        """
        verdict = answer.verdict
        problems = [("Made up", claim) for claim in verdict.unsupported_claims]
        problems += [("Not stated", str(fact)) for fact in verdict.missing_facts.all()]
        if not problems:
            return "Nothing is wrong"
        return format_html_join("", "<div>{}: {}</div>", problems)

    @admin.display(description="Written by")
    def origin(self, answer: Answer) -> str:
        """Show who wrote the answer.

        Args:
            answer: A reviewed answer.

        Returns:
            The system, the model and the file.
        """
        return f"{answer.system}, {answer.model}, {answer.source}, run {answer.run}"

    @admin.display(description="Reviewed")
    def reviewed_at(self, answer: Answer) -> Any:
        """Show when the answer was reviewed.

        Args:
            answer: A row of the list.

        Returns:
            The time, or None for the next answer.
        """
        reviews: list[Review] = answer.own_reviews  # type: ignore[attr-defined]
        return reviews[0].created_at if reviews else None

    @admin.display(description="Agrees with the judge", boolean=True)
    def agrees(self, answer: Answer) -> bool | None:
        """Show whether there is something to discuss.

        Args:
            answer: A row of the list.

        Returns:
            None for the next answer.
        """
        reviews: list[Review] = answer.own_reviews  # type: ignore[attr-defined]
        return compare(reviews[0]).is_full if reviews else None

    def save_formset(
        self,
        request: HttpRequest,
        form: Any,
        formset: BaseInlineFormSet[Any, Any, Any],
        change: bool,
    ) -> None:
        """Save the review under the name of the person who filled in the form.

        Args:
            request: The request.
            form: The form of the answer, it has no fields.
            formset: The form of the review.
            change: Always True, answers are not added here.
        """
        for review in formset.save(commit=False):
            review.reviewer = request.user
            review.save()
        formset.save_m2m()

    def response_change(self, request: HttpRequest, obj: Answer) -> HttpResponse:
        """Stay on the page, which now shows the verdict.

        Args:
            request: The request.
            obj: The answer.

        Returns:
            A redirect to the same page.
        """
        return redirect(request.path)

    def get_urls(self) -> list[URLPattern]:
        """Add the pages "next" and "results" to those of the admin.

        Returns:
            All addresses, the own ones first: "next" would be taken for an id.
        """
        wrap = self.admin_site.admin_view
        return [
            path("next/", wrap(self.next_view), name="answers_answer_next"),
            path("results/", wrap(self.results_view), name="answers_answer_results"),
            *super().get_urls(),
        ]

    def _require_reviewer(self, request: HttpRequest) -> None:
        """Refuse staff without the right: admin_view() only checks the sign-in.

        Args:
            request: The request.

        Raises:
            PermissionDenied: If the person may not review.
        """
        if not self.has_view_permission(request):
            raise PermissionDenied

    def next_view(self, request: HttpRequest) -> HttpResponseBase:
        """Open the answer whose turn it is.

        Args:
            request: The request.

        Returns:
            A redirect to it, or to the results if none is left.
        """
        self._require_reviewer(request)
        answer = next_answer(request.user.pk)
        if answer is None:
            return redirect("admin:answers_answer_results")
        return redirect("admin:answers_answer_change", answer.pk)

    def results_view(self, request: HttpRequest) -> HttpResponseBase:
        """Show how often the person and the judge agree, and where they do not.

        Args:
            request: The request.

        Returns:
            The page.
        """
        self._require_reviewer(request)
        reviews = list(with_verdicts(Review.objects.filter(reviewer=request.user.pk)))
        context = {
            **self.admin_site.each_context(request),
            "title": "Do you agree with the judge?",
            "opts": self.opts,
            "summary": summarize(reviews),
            "disagreements": [one for one in reviews if not compare(one).is_full],
        }
        return TemplateResponse(request, "admin/answers/answer/results.html", context)
