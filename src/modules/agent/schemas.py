from typing import Literal

from modules.voice.schema import UIEventBase

AgentErrorType = Literal[
    "busy", "loop", "timeout", "model_unavailable", "internal", "critical"
]


class AgentAnswerEvent(UIEventBase):
    """Event emitted when the agent has answered the user's question.

    Attributes:
        answer: The agent's final answer, in Markdown.
        sources: Filenames of the notes the answer is based on.
    """

    event_type: Literal["agent_answer"] = "agent_answer"
    answer: str
    sources: list[str]


class AgentErrorEvent(UIEventBase):
    """Event emitted when the agent could not answer the user's question."""

    event_type: Literal["agent_error"] = "agent_error"
    error_type: AgentErrorType
