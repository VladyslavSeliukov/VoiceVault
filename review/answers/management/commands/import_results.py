from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from answers.importing import import_results


class Command(BaseCommand):
    """Load the saved answers and verdicts of the eval."""

    help = "Adds the judged answers from eval/results. Repeating it adds only new ones."

    def handle(self, *args: Any, **options: Any) -> None:
        """Run the import and print what it did.

        Args:
            *args: Not used.
            **options: Not used.

        Raises:
            CommandError: If a file or a field of it is missing.
        """
        try:
            result = import_results(settings.EVAL_DIR)
        except (OSError, KeyError) as e:
            raise CommandError(f"Cannot read the results of the eval: {e!r}") from e
        self.stdout.write(
            f"Added {result.created} answers, {result.known} were known, "
            f"{result.failed} have no text"
        )
