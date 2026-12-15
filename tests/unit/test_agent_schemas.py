import json

import pytest
from pydantic import ValidationError

from modules.agent.schemas import AgentAnswerEvent, AgentErrorEvent


def test_answer_event_carries_routing_fields_for_listener() -> None:
    """Verifies the JSON has the keys listener.process_event routes on."""
    event = AgentAnswerEvent(
        user_id=1, status_message_id=10, answer="Found it.", sources=["Gym.md"]
    )

    payload = json.loads(event.model_dump_json())

    assert payload == {
        "event_type": "agent_answer",
        "user_id": 1,
        "status_message_id": 10,
        "answer": "Found it.",
        "sources": ["Gym.md"],
    }


def test_error_event_has_its_own_type() -> None:
    """Verifies error events are told apart from answers by event_type."""
    event = AgentErrorEvent(user_id=1, status_message_id=10, error_type="internal")

    assert event.event_type == "agent_error"


def test_error_event_rejects_unknown_error_type() -> None:
    """Verifies a typo in error_type fails at creation, not in the bot."""
    with pytest.raises(ValidationError):
        AgentErrorEvent.model_validate({
            "user_id": 1,
            "status_message_id": 10,
            "error_type": "oops",
        })


def test_event_type_cannot_be_overridden() -> None:
    """Verifies an answer event cannot be sent under another event type."""
    with pytest.raises(ValidationError):
        AgentAnswerEvent.model_validate({
            "user_id": 1,
            "event_type": "llm_completed",
            "answer": "x",
        })
