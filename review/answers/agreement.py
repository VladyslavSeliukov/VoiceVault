from collections.abc import Iterable
from dataclasses import dataclass, field

from django.db.models import Count, QuerySet

from answers.models import Review, Verdict


@dataclass(frozen=True)
class Comparison:
    """Whether a person and the judge said the same about one answer.

    Attributes:
        facts: Whether they miss exactly the same facts.
        invented: Whether they agree that something is made up or that nothing is;
            None if the person found it debatable.
    """

    facts: bool
    invented: bool | None

    @property
    def is_full(self) -> bool:
        """Whether there is nothing to discuss."""
        return self.facts and self.invented is not False


@dataclass
class Rate:
    """How often two sides agreed."""

    agreed: int = 0
    total: int = 0

    @property
    def share(self) -> float | None:
        """Share from 0 to 1, None if there was nothing to compare."""
        return self.agreed / self.total if self.total else None

    def add(self, agreed: bool) -> None:
        """Count one more comparison.

        Args:
            agreed: Whether the sides agreed.
        """
        self.agreed += agreed
        self.total += 1


@dataclass
class Agreement:
    """Agreement on one question, apart for what the judge accepted and rejected.

    Attributes:
        accepted: Agreement on answers the judge accepted.
        rejected: Agreement on answers it rejected.
        rejected_weight: Share of rejected answers among all judged ones.
    """

    rejected_weight: float
    accepted: Rate = field(default_factory=Rate)
    rejected: Rate = field(default_factory=Rate)

    @property
    def overall(self) -> float | None:
        """Agreement to expect on all answers, None while one half has no reviews.

        Reviewers see far more rejected answers than there are, so a plain average
        of the reviews would be wrong. Each half counts as much as it really has.
        """
        accepted, rejected = self.accepted.share, self.rejected.share
        if accepted is None or rejected is None:
            return None
        weight = self.rejected_weight
        return accepted * (1 - weight) + rejected * weight


@dataclass
class Summary:
    """Everything the results say.

    Attributes:
        reviewed: Number of reviews.
        debatable: Reviews that leave open whether something is made up.
        facts: Agreement on which facts are missing.
        invented: Agreement on whether something is made up.
    """

    reviewed: int
    debatable: int
    facts: Agreement
    invented: Agreement


def with_verdicts(reviews: QuerySet[Review]) -> QuerySet[Review]:
    """Load reviews together with everything compare() looks at.

    Args:
        reviews: Any reviews.

    Returns:
        The same reviews; comparing them needs no further queries.
    """
    return reviews.select_related("answer__verdict").prefetch_related(
        "missing_facts", "answer__verdict__missing_facts"
    )


def compare(review: Review) -> Comparison:
    """Compare a review with the verdict on the same answer.

    Args:
        review: The review.

    Returns:
        On what the two agree.
    """
    verdict = review.answer.verdict
    said_invented = {Review.Invented.YES: True, Review.Invented.NO: False}.get(
        Review.Invented(review.invented)
    )
    return Comparison(
        facts=set(review.missing_facts.all()) == set(verdict.missing_facts.all()),
        invented=(
            None
            if said_invented is None
            else said_invented == bool(verdict.unsupported_claims)
        ),
    )


def _rejected_share() -> float:
    """Return which share of all judged answers the judge rejected."""
    counts = dict(Verdict.objects.values_list("rejected").annotate(Count("pk")))
    total = sum(counts.values())
    return counts.get(True, 0) / total if total else 0.0


def summarize(reviews: Iterable[Review]) -> Summary:
    """Count how often the reviews agree with the judge.

    Args:
        reviews: Reviews from with_verdicts().

    Returns:
        The agreement on facts and on made up claims.
    """
    weight = _rejected_share()
    summary = Summary(0, 0, Agreement(weight), Agreement(weight))
    for review in reviews:
        comparison = compare(review)
        half = "rejected" if review.answer.verdict.rejected else "accepted"
        summary.reviewed += 1
        getattr(summary.facts, half).add(comparison.facts)
        if comparison.invented is None:
            summary.debatable += 1
        else:
            getattr(summary.invented, half).add(comparison.invented)
    return summary
