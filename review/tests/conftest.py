import json
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import pytest
from django.contrib.auth.models import Permission, User
from django.db import connections
from django.test import Client
from rest_framework.test import APIClient
from testcontainers.community.postgres import PostgresContainer

from answers.models import Answer, Fact, Verdict

MakeAnswer = Callable[..., Answer]


@pytest.fixture(scope="session")
def django_db_modify_db_settings() -> Generator[None, None, None]:
    """Give the tests a Postgres of their own, the database the site runs on.

    Yields:
        Nothing, while the container is up.
    """
    with PostgresContainer("postgres:16-alpine") as postgres:
        connections["default"].settings_dict |= {
            "HOST": postgres.get_container_host_ip(),
            "PORT": str(postgres.get_exposed_port(5432)),
            "USER": postgres.username,
            "PASSWORD": postgres.password,
        }
        yield


def _add_user(name: str, *, may_review: bool) -> User:
    """Return a new member of staff, with or without the right to review."""
    user = User.objects.create_user(name, password="pass", is_staff=True)
    if may_review:
        user.user_permissions.add(Permission.objects.get(codename="add_review"))
    return user


@pytest.fixture
def reviewer(db: None) -> User:
    """Return a person who may review."""
    return _add_user("reviewer", may_review=True)


@pytest.fixture
def colleague(db: None) -> User:
    """Return another person who may review."""
    return _add_user("colleague", may_review=True)


@pytest.fixture
def outsider(db: None) -> User:
    """Return a member of staff without the right to review."""
    return _add_user("outsider", may_review=False)


@pytest.fixture
def site(reviewer: User) -> Client:
    """Return a browser in which the reviewer is signed in."""
    client = Client()
    client.force_login(reviewer)
    return client


@pytest.fixture
def api(reviewer: User) -> APIClient:
    """Return an API client that is signed in as the reviewer."""
    client = APIClient()
    client.force_authenticate(reviewer)
    return client


@pytest.fixture
def make_answer(db: None) -> MakeAnswer:
    """Return a function that adds an answer with two facts and a verdict."""

    def make(
        case_id: str, *, missing: tuple[str, ...] = (), claims: tuple[str, ...] = ()
    ) -> Answer:
        """Add one answer; the queue follows the names of the cases.

        Args:
            case_id: Name of the case.
            missing: Facts the judge did not find: "red" or "blue".
            claims: Claims the judge calls made up.

        Returns:
            The answer.
        """
        answer = Answer.objects.create(
            source="secret-file.json",
            run=1,
            system="secret-system",
            case_id=case_id,
            model="secret-model",
            question=f"Question {case_id}?",
            text=f"Text {case_id}",
            notes="Notes",
            shuffle=case_id,
        )
        facts = {
            text: Fact.objects.create(answer=answer, position=position, text=text)
            for position, text in enumerate(("blue", "red"))
        }
        verdict = Verdict.objects.create(
            answer=answer,
            judge_model="secret-judge",
            unsupported_claims=list(claims),
            rejected=bool(missing or claims),
        )
        verdict.missing_facts.set(facts[text] for text in missing)
        return answer

    return make


@pytest.fixture
def eval_dir(tmp_path: Path) -> Path:
    """Return a small copy of the eval folder: one file, one dialog, one failure."""
    dataset, results = tmp_path / "dataset", tmp_path / "results"
    dataset.mkdir()
    results.mkdir()
    (dataset / "dataset.yaml").write_text(
        "cases:\n  - {id: brakes, question: 'How much were the brakes?'}\n"
    )
    (dataset / "dialogs.yaml").write_text(
        "dialogs:\n  - {id: who, standalone: 'Who did the work?'}\n"
    )

    def entry(case_id: str, **fields: Any) -> dict[str, Any]:
        """Return an entry of a report."""
        return {"run": 1, "system": "agent", "case_id": case_id, **fields}

    answers = [
        entry("brakes", text="By card, by Ron", notes="$4,200 by card"),
        entry("who", text="Ron", notes="Ron", dialog=["Q: Cost?", "A: $4,200"]),
        entry("who", text=None, notes="") | {"run": 2},
    ]
    scores = [
        entry(
            "brakes",
            faithfulness={"score": 0.5, "unsupported_claims": ["by Ron"]},
            correctness={"covered_facts": ["by card"], "missing_facts": ["$4,200"]},
        ),
        entry(
            "who",
            faithfulness={"score": 1.0, "unsupported_claims": []},
            correctness={"covered_facts": ["Ron"], "missing_facts": []},
        ),
        entry("who", faithfulness=None, correctness={}) | {"run": 2},
    ]
    (results / "answers.json").write_text(
        json.dumps({"llm_model": "qwen", "answers": answers})
    )
    (results / "scores.json").write_text(
        json.dumps({"answers_file": "answers.json", "scores": scores})
    )
    return tmp_path
