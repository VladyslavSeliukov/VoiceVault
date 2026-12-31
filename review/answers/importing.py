import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from django.db import transaction

from answers.models import Answer, Fact, Verdict

# What tells the answers of one file apart: run, system and id of the question.
type AnswerKey = tuple[int, str, str]


@dataclass
class ImportResult:
    """What an import did.

    Attributes:
        created: Answers added with their verdicts.
        known: Answers that were already there.
        failed: Entries without a text, because the system failed to answer.
    """

    created: int = 0
    known: int = 0
    failed: int = 0


def _read_questions(dataset_dir: Path) -> dict[str, str]:
    """Read what every question asks.

    Args:
        dataset_dir: Folder with dataset.yaml and dialogs.yaml.

    Returns:
        Texts by the id of the question. The last turn of a dialog is given in the
        form that makes sense alone, the one the judge got.
    """
    cases = yaml.safe_load((dataset_dir / "dataset.yaml").read_text())["cases"]
    dialogs = yaml.safe_load((dataset_dir / "dialogs.yaml").read_text())["dialogs"]
    return {case["id"]: case["question"] for case in cases} | {
        dialog["id"]: dialog["standalone"] for dialog in dialogs
    }


def _key(entry: dict[str, Any]) -> AnswerKey:
    """Return what connects an answer with its verdict."""
    return entry["run"], entry["system"], entry["case_id"]


def _build_answer(
    source: str, model: str, entry: dict[str, Any], question: str
) -> Answer:
    """Turn a saved answer into a row that is not in the database yet.

    Args:
        source: Name of the file the answer is from.
        model: Model that wrote it.
        entry: The answer as it was saved.
        question: What was asked.

    Returns:
        The unsaved answer.
    """
    run, system, case_id = _key(entry)
    identity = f"{source}|{run}|{system}|{case_id}"
    return Answer(
        source=source,
        run=run,
        system=system,
        case_id=case_id,
        model=model,
        question=question,
        dialog=entry.get("dialog", []),
        text=entry["text"],
        notes=entry["notes"],
        shuffle=hashlib.sha256(identity.encode()).hexdigest(),
    )


def _save(answers: list[Answer], scores: list[dict[str, Any]], judge: str) -> None:
    """Save answers together with their facts and verdicts.

    Each kind of row takes one query for the whole file instead of one per answer.

    Args:
        answers: The unsaved answers.
        scores: The verdict on each of them, in the same order.
        judge: Model that judged them.
    """
    Answer.objects.bulk_create(answers)
    facts: list[Fact] = []
    missing: list[tuple[int, Fact]] = []
    verdicts: list[Verdict] = []
    for number, (answer, score) in enumerate(zip(answers, scores, strict=True)):
        covered_texts = score["correctness"]["covered_facts"]
        missing_texts = score["correctness"]["missing_facts"]
        # Sorted: the order of the judge would show which ones it did not find.
        for position, text in enumerate(sorted(covered_texts + missing_texts)):
            fact = Fact(answer=answer, position=position, text=text)
            facts.append(fact)
            if text in missing_texts:
                missing.append((number, fact))
        claims = score["faithfulness"]["unsupported_claims"]
        verdicts.append(
            Verdict(
                answer=answer,
                judge_model=judge,
                unsupported_claims=claims,
                rejected=bool(claims or missing_texts),
            )
        )
    Fact.objects.bulk_create(facts)
    Verdict.objects.bulk_create(verdicts)
    links = Verdict.missing_facts.through
    links.objects.bulk_create(
        links(verdict_id=verdicts[number].pk, fact_id=fact.pk)
        for number, fact in missing
    )


@transaction.atomic
def _import_file(
    scores_file: Path, questions: dict[str, str], result: ImportResult
) -> None:
    """Add the answers of one judged run that are not in the database yet.

    Args:
        scores_file: File with the verdicts; it names the file with the answers.
        questions: Texts of the questions by id.
        result: Counters to update.
    """
    report = json.loads(scores_file.read_text())
    source = report["answers_file"]
    saved = json.loads((scores_file.parent / source).read_text())
    entries = {_key(entry): entry for entry in saved["answers"]}
    known = set(
        Answer.objects.filter(source=source).values_list("run", "system", "case_id")
    )

    answers, scores = [], []
    for score in report["scores"]:
        entry = entries[_key(score)]
        if _key(score) in known:
            result.known += 1
        elif entry["text"] is None:
            result.failed += 1
        else:
            question = questions[entry["case_id"]]
            answers.append(_build_answer(source, saved["llm_model"], entry, question))
            scores.append(score)
    # Reports older than this field do not name the judge.
    _save(answers, scores, report.get("judge_model") or "unknown")
    result.created += len(answers)


def import_results(eval_dir: Path) -> ImportResult:
    """Import every judged answer of the eval that is not in the database yet.

    Args:
        eval_dir: The eval folder with "results" and "dataset".

    Returns:
        How many answers were added and skipped.
    """
    questions = _read_questions(eval_dir / "dataset")
    result = ImportResult()
    for scores_file in sorted((eval_dir / "results").glob("*scores*.json")):
        _import_file(scores_file, questions, result)
    return result
