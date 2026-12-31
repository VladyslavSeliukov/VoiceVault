from typing import Any

from rest_framework import serializers

from answers.agreement import compare
from answers.models import Answer, Fact, Review, Verdict
from answers.queue import next_answer


class FactSerializer(serializers.ModelSerializer[Fact]):
    """An expected fact with the id a review refers to."""

    class Meta:
        model = Fact
        fields = ["id", "text"]


class AnswerSerializer(serializers.ModelSerializer[Answer]):
    """An answer to review.

    It does not say who wrote the answer or what the judge thinks: both would
    influence the reviewer.
    """

    facts = FactSerializer(many=True, read_only=True)

    class Meta:
        model = Answer
        fields = ["id", "question", "dialog", "notes", "text", "facts"]


class VerdictSerializer(serializers.ModelSerializer[Verdict]):
    """The verdict of the judge, shown only next to a finished review."""

    class Meta:
        model = Verdict
        fields = ["judge_model", "unsupported_claims", "missing_facts"]


class ReviewSerializer(serializers.ModelSerializer[Review]):
    """A review; the answer to it reveals the verdict."""

    verdict = VerdictSerializer(source="answer.verdict", read_only=True)
    agrees = serializers.SerializerMethodField()

    class Meta:
        model = Review
        fields = [
            "id",
            "answer",
            "invented",
            "missing_facts",
            "comment",
            "created_at",
            "verdict",
            "agrees",
        ]
        # An empty list has to be sent, or a forgotten field would mean "all stated".
        extra_kwargs = {"missing_facts": {"required": True, "allow_empty": True}}

    def get_agrees(self, review: Review) -> bool:
        """Tell whether the review and the verdict say the same.

        Args:
            review: The finished review.

        Returns:
            True if there is nothing to discuss.
        """
        return compare(review).is_full

    def validate(self, attrs: dict[str, Any]) -> dict[str, Any]:
        """Accept only the answer whose turn it is, and only its own facts.

        Args:
            attrs: The fields of the new review.

        Returns:
            The fields unchanged.

        Raises:
            ValidationError: If the review is about something else.
        """
        answer: Answer = attrs["answer"]
        if answer != next_answer(self.context["request"].user.pk):
            raise serializers.ValidationError({
                "answer": "Review the answer from /api/answers/next/."
            })
        if any(fact.answer_id != answer.pk for fact in attrs["missing_facts"]):
            raise serializers.ValidationError({
                "missing_facts": "Name only facts of this answer."
            })
        return attrs
