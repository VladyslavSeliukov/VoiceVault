from pathlib import Path

import pytest
from django.core.management import CommandError, call_command
from pytest_django import Settings

from answers.importing import ImportResult, import_results
from answers.models import Answer, Verdict

pytestmark = pytest.mark.django_db


def test_answers_come_with_facts_and_verdicts(eval_dir: Path) -> None:
    """Verifies everything the pages show is taken from the files."""
    assert import_results(eval_dir) == ImportResult(created=2, known=0, failed=1)

    answer = Answer.objects.get(case_id="brakes")
    assert (answer.question, answer.model) == ("How much were the brakes?", "qwen")
    # The judge lists the missing facts last; the page must not show that order.
    assert [str(fact) for fact in answer.facts.all()] == ["$4,200", "by card"]
    assert [str(fact) for fact in answer.verdict.missing_facts.all()] == ["$4,200"]
    assert answer.verdict.unsupported_claims == ["by Ron"]
    assert answer.verdict.rejected


def test_dialog_keeps_its_turns(eval_dir: Path) -> None:
    """Verifies the question of a dialog makes sense alone and has its context."""
    import_results(eval_dir)

    answer = Answer.objects.get(case_id="who")
    assert answer.question == "Who did the work?"
    assert answer.dialog == ["Q: Cost?", "A: $4,200"]
    assert not answer.verdict.rejected


def test_second_import_adds_nothing(eval_dir: Path) -> None:
    """Verifies the command can be repeated after every run of the eval."""
    import_results(eval_dir)

    assert import_results(eval_dir) == ImportResult(created=0, known=2, failed=1)
    assert Verdict.objects.count() == 2


def test_broken_file_leaves_nothing_behind(eval_dir: Path, settings: Settings) -> None:
    """Verifies a file is imported as a whole or not at all."""
    scores = eval_dir / "results" / "scores.json"
    scores.write_text(scores.read_text().replace("covered_facts", "covered", 1))
    settings.EVAL_DIR = eval_dir

    with pytest.raises(CommandError, match="covered_facts"):
        call_command("import_results")

    assert not Answer.objects.exists()


def test_real_results_can_be_imported() -> None:
    """Verifies the files of the project have the format the import expects."""
    result = import_results(Path(__file__).parents[2] / "eval")

    assert result.created > 2000
    assert Answer.objects.filter(facts=None).count() == 0
