from django.conf import settings
from django.db import models

# One right for the whole site: whoever may review sees answers and own reviews.
REVIEW_PERMISSION = "answers.add_review"


class Answer(models.Model):
    """What the agent or /rag replied to one question in one run of the eval.

    Attributes:
        source: File with the answers in eval/results.
        run: Number of the run in that file.
        system: Which system answered: rag, rag_rewrite or agent.
        case_id: Id of the question or the dialog in the dataset.
        model: Chat model that wrote the answer.
        question: What the answer has to answer.
        dialog: What was asked and answered up to this answer, empty for a single
            question.
        text: The answer.
        notes: Everything the model could see when it wrote the answer.
        shuffle: Decides the order of reviewing. It is a hash, so the order looks
            random and is the same for everyone.
    """

    source = models.CharField(max_length=200)
    run = models.PositiveSmallIntegerField()
    system = models.CharField(max_length=20)
    case_id = models.CharField(max_length=100)
    model = models.CharField(max_length=100)
    question = models.TextField()
    dialog = models.JSONField(default=list, blank=True)
    text = models.TextField()
    notes = models.TextField(blank=True)
    shuffle = models.CharField(max_length=64, db_index=True)

    class Meta:
        ordering = ["shuffle"]
        constraints = [
            models.UniqueConstraint(
                fields=["source", "run", "system", "case_id"], name="unique_answer"
            )
        ]

    def __str__(self) -> str:
        """Return the question only: who answered must not influence the reviewer."""
        return self.question


class Fact(models.Model):
    """A fact a correct answer has to state."""

    answer = models.ForeignKey(Answer, on_delete=models.CASCADE, related_name="facts")
    position = models.PositiveSmallIntegerField()
    text = models.TextField()

    class Meta:
        ordering = ["position"]
        constraints = [
            models.UniqueConstraint(fields=["answer", "position"], name="unique_fact")
        ]

    def __str__(self) -> str:
        """Return the fact itself, as it stands next to its checkbox."""
        return self.text


class Verdict(models.Model):
    """What the judge of the eval, a model, said about an answer.

    Attributes:
        answer: The judged answer.
        judge_model: Model that judged it.
        unsupported_claims: Claims the judge did not find in the notes.
        missing_facts: Expected facts the judge did not find in the answer.
        rejected: Whether the judge found anything wrong. It could be computed from
            the two above, but every choice of the next answer filters by it.
    """

    answer = models.OneToOneField(
        Answer, on_delete=models.CASCADE, related_name="verdict"
    )
    judge_model = models.CharField(max_length=100)
    unsupported_claims = models.JSONField(default=list, blank=True)
    missing_facts = models.ManyToManyField(Fact, related_name="+", blank=True)
    rejected = models.BooleanField(db_index=True)

    def __str__(self) -> str:
        """Return whether the judge was satisfied."""
        return "rejected" if self.rejected else "accepted"


class Review(models.Model):
    """What a person said about the same answer, without knowing the verdict.

    Attributes:
        answer: The reviewed answer.
        reviewer: Who reviewed it.
        invented: Whether the answer claims something the notes do not say.
        missing_facts: Expected facts the reviewer did not find in the answer.
        comment: Anything worth remembering.
        created_at: When the review was saved. It is never changed later, because
            the reviewer has seen the verdict by then.
    """

    class Invented(models.TextChoices):
        """Does the answer claim something the notes do not say?"""

        NO = "no", "No, the notes support everything"
        YES = "yes", "Yes, something is made up"
        DEBATABLE = "debatable", "Debatable"

    answer = models.ForeignKey(Answer, on_delete=models.CASCADE, related_name="reviews")
    reviewer = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="reviews"
    )
    invented = models.CharField(
        "is something made up?", max_length=10, choices=Invented
    )
    missing_facts = models.ManyToManyField(Fact, related_name="+", blank=True)
    comment = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["answer", "reviewer"], name="one_review_per_reviewer"
            )
        ]

    def __str__(self) -> str:
        """Return the reviewer and the question."""
        return f"{self.reviewer}: {self.answer}"
