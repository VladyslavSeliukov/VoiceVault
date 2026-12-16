from collections.abc import Sequence
from datetime import date
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from core.config import settings
from modules.ai.agent.graph import build_agent_graph
from modules.ai.agent.state import AgentState


class ScriptedChatModel(BaseChatModel):
    """Chat model that replies with prepared messages, one per call.

    LangChain's fake models do not support bind_tools, so this one accepts
    any tools and ignores them. Every prompt it receives is kept in `seen`.
    """

    replies: list[AIMessage]
    seen: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        """Return the model itself: the replies are already decided.

        Args:
            tools: Ignored.
            **kwargs: Ignored.

        Returns:
            This same model.
        """
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Record the prompt and return the next prepared reply.

        Args:
            messages: Prompt sent by the agent node.
            stop: Ignored.
            run_manager: Ignored.
            **kwargs: Ignored.

        Returns:
            The next reply from the script.
        """
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


@tool
def echo(text: str) -> str:
    """Return the text back with a prefix."""
    return f"echo:{text}"


TOOLS: list[BaseTool] = [echo]


def _call_echo(call_id: str = "call-1") -> AIMessage:
    """Build a model reply that asks to run the echo tool.

    Args:
        call_id: Id the matching ToolMessage must answer to.

    Returns:
        An AIMessage with a single echo tool call.
    """
    return AIMessage(
        "", tool_calls=[{"name": "echo", "args": {"text": "hi"}, "id": call_id}]
    )


def _config(thread_id: str = "test") -> RunnableConfig:
    """Build a run config with the given conversation id.

    Args:
        thread_id: Conversation the checkpointer stores the state under.

    Returns:
        Config for ainvoke.
    """
    return {"configurable": {"thread_id": thread_id}}


def _question(text: str) -> AgentState:
    """Build the graph input for one user question.

    Args:
        text: The question.

    Returns:
        State update with the question and a fresh rewrite counter.
    """
    return {"messages": [HumanMessage(text)], "rewrites": 0}


async def test_tool_call_then_answer_keeps_message_order() -> None:
    """Verifies the loop agent -> tools -> agent -> END and the history it leaves."""
    model = ScriptedChatModel(replies=[_call_echo(), AIMessage("The note says hi.")])
    graph = build_agent_graph(model, TOOLS)

    state = await graph.ainvoke(_question("q"))

    messages = state["messages"]
    assert [type(m) for m in messages] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
    ]
    assert isinstance(messages[2], ToolMessage)
    assert messages[2].tool_call_id == "call-1"
    assert messages[2].content == "echo:hi"
    assert messages[3].content == "The note says hi."


async def test_answer_without_tool_call_ends_right_away() -> None:
    """Verifies tools_condition sends a plain answer straight to END."""
    model = ScriptedChatModel(replies=[AIMessage("No notes about it.")])
    graph = build_agent_graph(model, TOOLS)

    state = await graph.ainvoke(_question("q"))

    assert [type(m) for m in state["messages"]] == [HumanMessage, AIMessage]
    assert len(model.seen) == 1


async def test_system_prompt_is_sent_but_not_stored() -> None:
    """Verifies the model sees the dated prompt while the state never keeps it."""
    model = ScriptedChatModel(replies=[_call_echo(), AIMessage("done")])
    graph = build_agent_graph(model, TOOLS)

    state = await graph.ainvoke(_question("q"))

    for prompt in model.seen:
        assert isinstance(prompt[0], SystemMessage)
        assert date.today().isoformat() in str(prompt[0].content)
    assert not any(isinstance(m, SystemMessage) for m in state["messages"])


async def test_checkpointer_keeps_history_per_thread() -> None:
    """Verifies a thread continues its own history and other threads start clean."""
    model = ScriptedChatModel(
        replies=[AIMessage("first"), AIMessage("second"), AIMessage("other")]
    )
    graph = build_agent_graph(model, TOOLS, InMemorySaver())

    await graph.ainvoke(_question("q1"), _config("a"))
    await graph.ainvoke(_question("q2"), _config("a"))
    await graph.ainvoke(_question("q3"), _config("b"))

    second_prompt = [m.content for m in model.seen[1][1:]]
    third_prompt = [m.content for m in model.seen[2][1:]]
    assert second_prompt == ["q1", "first", "q2"]
    assert third_prompt == ["q3"]


async def test_model_gets_trimmed_history_while_checkpoint_keeps_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies old turns are left out of the prompt but not out of the state."""
    monkeypatch.setattr(settings, "AGENT_HISTORY_MAX_TOKENS", 50)
    long = "x" * 400  # about 100 tokens, so one old turn already fills the budget
    model = ScriptedChatModel(replies=[AIMessage(long), AIMessage("second")])
    graph = build_agent_graph(model, TOOLS, InMemorySaver())

    await graph.ainvoke(_question("q1"), _config())
    state = await graph.ainvoke(_question("q2"), _config())

    assert [m.content for m in model.seen[1][1:]] == ["q2"]
    assert [m.content for m in state["messages"]] == ["q1", long, "q2", "second"]


async def test_recursion_limit_stops_model_stuck_on_a_tool() -> None:
    """Verifies a model that never stops calling tools is cut off."""
    model = ScriptedChatModel(replies=[_call_echo(f"call-{i}") for i in range(20)])
    graph = build_agent_graph(model, TOOLS)

    with pytest.raises(GraphRecursionError):
        await graph.ainvoke(
            _question("q"),
            {"recursion_limit": 5},
        )
