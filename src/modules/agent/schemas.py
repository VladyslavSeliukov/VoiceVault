from typing import Any, ClassVar, Literal

from pydantic import BaseModel

from modules.voice.schema import UIEventBase

AgentErrorType = Literal[
    "busy", "loop", "timeout", "model_unavailable", "internal", "critical"
]
# Where a question came from; traces are marked with it.
RunSource = Literal["telegram", "api", "eval"]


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


class StreamToken(BaseModel):
    """The next piece of the text the agent is writing.

    Attributes:
        text: A few characters or words, spaces included.
    """

    name: ClassVar[str] = "token"

    text: str


class StreamTool(BaseModel):
    """The agent has decided to use a tool, which is about to run.

    Attributes:
        tool: Name of the tool.
        args: Arguments chosen by the model.
    """

    name: ClassVar[str] = "tool"

    tool: str
    args: dict[str, Any]


class StreamDone(BaseModel):
    """The question is answered; nothing follows.

    Attributes:
        answer: The whole answer, in Markdown. The tokens may hold more: a model
            can say what it is going to do before it calls a tool.
        sources: Filenames of the notes the answer is based on.
    """

    name: ClassVar[str] = "done"

    answer: str
    sources: list[str]


class StreamError(BaseModel):
    """The question could not be answered; nothing follows.

    Attributes:
        error_type: What went wrong.
    """

    name: ClassVar[str] = "error"

    error_type: AgentErrorType


StreamEvent = StreamToken | StreamTool | StreamDone | StreamError
