from dataclasses import asdict
from typing import Any

from django.db.models import QuerySet
from rest_framework import mixins, status, viewsets
from rest_framework.decorators import action
from rest_framework.exceptions import ValidationError
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.serializers import BaseSerializer
from rest_framework.views import APIView

from answers.agreement import Agreement, summarize, with_verdicts
from answers.api.serializers import AnswerSerializer, ReviewSerializer
from answers.models import Answer, Review
from answers.queue import next_answer


class AnswerViewSet(viewsets.GenericViewSet[Answer]):
    """The queue of answers to review."""

    queryset = Answer.objects.all()
    serializer_class = AnswerSerializer

    @action(detail=False)
    def next(self, request: Request) -> Response:
        """Give the answer whose turn it is.

        Args:
            request: The request of the reviewer.

        Returns:
            The answer, or an empty response with status 204 if none is left.
        """
        answer = next_answer(request.user.pk)
        if answer is None:
            return Response(status=status.HTTP_204_NO_CONTENT)
        return Response(self.get_serializer(answer).data)


class ReviewViewSet(
    mixins.CreateModelMixin,
    mixins.RetrieveModelMixin,
    mixins.ListModelMixin,
    viewsets.GenericViewSet[Review],
):
    """The reviews of the person who asks. They cannot be changed or deleted."""

    serializer_class = ReviewSerializer

    def get_queryset(self) -> QuerySet[Review]:
        """Leave out the reviews of other people.

        Returns:
            Own reviews, only with one opinion if the address has ?invented=.

        Raises:
            ValidationError: If there is no such opinion.
        """
        reviews = with_verdicts(Review.objects.filter(reviewer=self.request.user.pk))
        invented = self.request.query_params.get("invented")
        if invented is None:
            return reviews
        if invented not in Review.Invented.values:
            raise ValidationError({"invented": f"Use one of {Review.Invented.values}."})
        return reviews.filter(invented=invented)

    def perform_create(self, serializer: BaseSerializer[Review]) -> None:
        """Save the review under the name of the person who sent it.

        Args:
            serializer: The checked review.
        """
        serializer.save(reviewer=self.request.user)


def _describe(agreement: Agreement) -> dict[str, Any]:
    """Return the agreement the way the API shows it."""
    return {
        "overall": agreement.overall,
        "accepted_by_judge": asdict(agreement.accepted),
        "rejected_by_judge": asdict(agreement.rejected),
    }


class ResultsView(APIView):
    """How often the reviewer and the judge agree."""

    def get(self, request: Request) -> Response:
        """Summarize the reviews of the person who asks.

        Args:
            request: The request.

        Returns:
            The agreement on facts and on made up claims.
        """
        summary = summarize(
            with_verdicts(Review.objects.filter(reviewer=request.user.pk))
        )
        return Response({
            "reviewed": summary.reviewed,
            "debatable": summary.debatable,
            "facts": _describe(summary.facts),
            "invented": _describe(summary.invented),
        })
