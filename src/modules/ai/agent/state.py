from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


class AgentState(TypedDict):
    """State shared by every node of the agent graph.

    Attributes:
        messages: Conversation history; new messages are appended, not replaced.
        rewrites: How many times the agent has rephrased the search query.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    rewrites: int
