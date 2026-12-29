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

from core.config import AGENT_BASE_STEPS, AGENT_STEPS_PER_REWRITE, settings
from core.exceptions import VectorStorageError
from modules.ai.agent.graph import build_agent_graph
from modules.ai.agent.state import AgentState, new_question
from modules.ai.llm.prompts import SEARCH_EXHAUSTED_PROMPT
from tests.helpers import metric_value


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


@tool("search_notes")
def fake_search(query: str) -> str:
    """Pretend to search the notes and report what was searched for.

    Args:
        query: What the model searched for.

    Returns:
        A result that names the query, so prompts can be checked for it.
    """
    return f"found:{query}"


TOOLS: list[BaseTool] = [echo, fake_search]


def _search(query: str, call_id: str = "search-1") -> AIMessage:
    """Build a model reply that asks to search the notes.

    Args:
        query: Search query the model chose.
        call_id: Id the matching ToolMessage must answer to.

    Returns:
        An AIMessage with a single search_notes call.
    """
    return AIMessage(
        "",
        tool_calls=[{"name": "search_notes", "args": {"query": query}, "id": call_id}],
    )


def _grade(*, relevant: bool, reason: str = "reason") -> AIMessage:
    """Build a grader reply, as tool calling delivers structured output.

    Args:
        relevant: The verdict.
        reason: Why.

    Returns:
        An AIMessage calling the GradeResult tool.
    """
    return AIMessage(
        "",
        tool_calls=[
            {
                "name": "GradeResult",
                "args": {"relevant": relevant, "reason": reason},
                "id": "grade",
            }
        ],
    )


def _all_searches_miss() -> list[AIMessage]:
    """Script searches the grader rejects until the rewrite budget is used up.

    Returns:
        Model replies up to the last verdict; the agent speaks next.
    """
    replies: list[AIMessage] = []
    for attempt in range(settings.AGENT_MAX_REWRITES + 1):
        replies += [_search(f"q{attempt}", f"search-{attempt}"), _grade(relevant=False)]
        if attempt < settings.AGENT_MAX_REWRITES:
            replies.append(AIMessage(f"q{attempt + 1}"))
    return replies


def _system_prompt(prompt: list[BaseMessage]) -> str:
    """Return the system prompt text of one agent call.

    Args:
        prompt: Messages the agent node sent.

    Returns:
        The text of the first message.
    """
    return prompt[0].text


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
        State update with the question and fresh per-question fields.
    """
    return new_question(HumanMessage(text))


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


async def test_new_question_resets_the_previous_questions_fields() -> None:
    """Verifies a used-up rewrite budget does not carry over to the next question."""
    model = ScriptedChatModel(replies=[AIMessage("first"), AIMessage("second")])
    graph = build_agent_graph(model, TOOLS, InMemorySaver())
    await graph.ainvoke(_question("q1"), _config())
    await graph.aupdate_state(
        _config(),
        {
            "rewrites": 2,
            "relevant": True,
            "grade_reason": "old",
            "rewritten_query": "old query",
        },
    )

    state = await graph.ainvoke(_question("q2"), _config())

    assert state["rewrites"] == 0
    assert state["relevant"] is False
    assert state["grade_reason"] == ""
    assert state["rewritten_query"] is None
    assert [m.content for m in state["messages"]] == ["q1", "first", "q2", "second"]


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


async def test_other_system_prompt_replaces_the_default_one() -> None:
    """Verifies the eval can compare versions of the prompt on the same graph."""
    model = ScriptedChatModel(replies=[AIMessage("hi")])
    graph = build_agent_graph(model, TOOLS, system_prompt="Be brief. Today is {today}.")

    await graph.ainvoke(_question("q"))

    assert model.seen[0][0].text == f"Be brief. Today is {date.today().isoformat()}."


async def test_recursion_limit_stops_model_stuck_on_a_tool() -> None:
    """Verifies a model that never stops calling tools is cut off."""
    model = ScriptedChatModel(replies=[_call_echo(f"call-{i}") for i in range(20)])
    graph = build_agent_graph(model, TOOLS)

    with pytest.raises(GraphRecursionError):
        await graph.ainvoke(
            _question("q"),
            {"recursion_limit": 5},
        )


async def test_irrelevant_search_is_rewritten_and_searched_again() -> None:
    """Verifies the path agent -> grade (miss) -> rewrite -> agent -> grade (hit)."""
    model = ScriptedChatModel(
        replies=[
            _search("car", "search-1"),
            _grade(relevant=False, reason="Notes are about groceries."),
            AIMessage('"car repair, oil change"'),
            _search("car repair, oil change", "search-2"),
            _grade(relevant=True),
            AIMessage("You changed the oil in May."),
        ]
    )
    graph = build_agent_graph(model, TOOLS)

    state = await graph.ainvoke(_question("What about my car?"))

    grade_prompt, rewrite_prompt, retry_agent = model.seen[1:4]
    assert "What about my car?" in grade_prompt[0].text
    assert "Search query used: car" in grade_prompt[0].text
    assert "found:car" in grade_prompt[0].text
    assert "Notes are about groceries." in rewrite_prompt[0].text
    assert isinstance(retry_agent[-1], HumanMessage)
    assert "car repair, oil change" in retry_agent[-1].text
    assert "car repair, oil change" not in _system_prompt(retry_agent)
    assert isinstance(model.seen[5][-1], ToolMessage)
    assert state["messages"][-1].content == "You changed the oil in May."
    assert state["rewrites"] == 1
    assert state["rewritten_query"] is None
    assert sum(isinstance(m, HumanMessage) for m in state["messages"]) == 1


async def test_rewrites_stop_when_the_budget_is_used() -> None:
    """Verifies the third miss goes to the agent instead of a third rewrite."""
    model = ScriptedChatModel(
        replies=[
            _search("q1", "search-1"),
            _grade(relevant=False),
            AIMessage("q2"),
            _search("q2", "search-2"),
            _grade(relevant=False),
            AIMessage("q3"),
            _search("q3", "search-3"),
            _grade(relevant=False),
            AIMessage("I found no notes about it."),
        ]
    )
    graph = build_agent_graph(model, TOOLS)

    state = await graph.ainvoke(_question("q"))

    assert state["rewrites"] == settings.AGENT_MAX_REWRITES == 2
    assert state["relevant"] is False
    assert state["messages"][-1].content == "I found no notes about it."
    assert model.seen[-1][-1] == HumanMessage(SEARCH_EXHAUSTED_PROMPT)
    assert sum(isinstance(m, HumanMessage) for m in state["messages"]) == 1
    assert model.replies == []


async def test_stop_hint_is_gone_once_the_agent_opens_a_note() -> None:
    """Verifies the hint follows a rejected search only, not a later get_note."""
    model = ScriptedChatModel(
        replies=[*_all_searches_miss(), _call_echo(), AIMessage("answer")]
    )
    graph = build_agent_graph(model, TOOLS)

    await graph.ainvoke(_question("q"), {"recursion_limit": 20})

    assert model.seen[-2][-1] == HumanMessage(SEARCH_EXHAUSTED_PROMPT)
    assert isinstance(model.seen[-1][-1], ToolMessage)


async def test_run_saved_before_grading_existed_can_be_resumed() -> None:
    """Verifies missing per-question fields do not break or mislead the agent."""
    model = ScriptedChatModel(replies=[AIMessage("answer")])
    graph = build_agent_graph(model, TOOLS, InMemorySaver())
    await graph.aupdate_state(
        _config(),
        {
            "messages": [
                HumanMessage("q"),
                _search("car"),
                ToolMessage("found:car", tool_call_id="search-1", name="search_notes"),
            ]
        },
        as_node="rewrite_query",
    )

    state = await graph.ainvoke(None, _config())

    assert state["messages"][-1].content == "answer"
    assert isinstance(model.seen[0][-1], ToolMessage)


async def test_other_tools_skip_grading() -> None:
    """Verifies a non-search tool goes straight back to the agent."""
    model = ScriptedChatModel(replies=[_call_echo(), AIMessage("done")])
    graph = build_agent_graph(model, TOOLS)

    state = await graph.ainvoke(_question("q"))

    assert len(model.seen) == 2
    assert state["relevant"] is False
    assert state["grade_reason"] == ""


async def test_grader_is_asked_again_after_an_off_schema_reply() -> None:
    """Verifies a reply without a verdict is retried and the retry is used."""
    model = ScriptedChatModel(
        replies=[
            _search("q"),
            AIMessage("I think they fit."),
            _grade(relevant=True, reason="Second try."),
            AIMessage("answer"),
        ]
    )
    graph = build_agent_graph(model, TOOLS)

    state = await graph.ainvoke(_question("q"))

    assert state["grade_reason"] == "Second try."
    assert state["rewrites"] == 0
    assert state["messages"][-1].content == "answer"


async def test_results_are_kept_when_the_grader_keeps_failing() -> None:
    """Verifies a broken grader falls back to the results instead of failing."""
    attempts = settings.AGENT_GRADE_ATTEMPTS
    model = ScriptedChatModel(
        replies=[
            _search("q"),
            *[AIMessage("not a verdict") for _ in range(attempts)],
            AIMessage("answer"),
        ]
    )
    graph = build_agent_graph(model, TOOLS)

    state = await graph.ainvoke(_question("q"))

    assert state["relevant"] is True
    assert state["grade_reason"] == "The grader gave no verdict."
    assert state["rewrites"] == 0
    assert state["messages"][-1].content == "answer"
    assert len(model.seen) == attempts + 2


def _worst_path() -> list[AIMessage]:
    """Script a run that uses every rewrite and then opens two notes.

    Returns:
        Model replies for the longest run the recursion limit must allow.
    """
    return [
        *_all_searches_miss(),
        _call_echo("open-1"),
        _call_echo("open-2"),
        AIMessage("answer"),
    ]


async def test_worst_path_fits_exactly_into_the_needed_steps() -> None:
    """Verifies the step count behind the settings check matches the real graph."""
    needed = AGENT_BASE_STEPS + AGENT_STEPS_PER_REWRITE * settings.AGENT_MAX_REWRITES
    graph = build_agent_graph(ScriptedChatModel(replies=_worst_path()), TOOLS)

    state = await graph.ainvoke(_question("q"), {"recursion_limit": needed})

    assert state["messages"][-1].content == "answer"
    short = build_agent_graph(ScriptedChatModel(replies=_worst_path()), TOOLS)
    with pytest.raises(GraphRecursionError):
        await short.ainvoke(_question("q"), {"recursion_limit": needed - 1})


async def test_tool_calls_are_counted_by_name() -> None:
    """Verifies each call counts under its tool, and a made-up tool as unknown."""
    made_up = AIMessage(
        "", tool_calls=[{"name": "delete_everything", "args": {}, "id": "c9"}]
    )
    model = ScriptedChatModel(replies=[_call_echo(), made_up, AIMessage("done")])
    graph = build_agent_graph(model, TOOLS)
    echo_before = metric_value("agent_tool_calls_total", tool="echo")
    unknown_before = metric_value("agent_tool_calls_total", tool="unknown")

    await graph.ainvoke(new_question(HumanMessage("q")))

    assert metric_value("agent_tool_calls_total", tool="echo") == echo_before + 1
    assert metric_value("agent_tool_calls_total", tool="unknown") == unknown_before + 1
    assert metric_value("agent_tool_calls_total", tool="delete_everything") == 0


async def test_rewrites_are_counted() -> None:
    """Verifies every rephrased query adds one to the counter."""
    model = ScriptedChatModel(replies=[*_all_searches_miss(), AIMessage("not found")])
    graph = build_agent_graph(model, TOOLS)
    before = metric_value("agent_query_rewrites_total")

    await graph.ainvoke(new_question(HumanMessage("q")))

    after = metric_value("agent_query_rewrites_total")
    assert after == before + settings.AGENT_MAX_REWRITES


async def test_storage_error_in_tool_stops_the_run() -> None:
    """Verifies the counting wrapper does not turn an outage into tool output.

    ToolNode handles errors that leave a wrapper separately. If it reported them
    to the model, the agent would answer "nothing found" while Qdrant is down.
    """

    @tool
    def broken() -> str:
        """Fail the way search_notes does when Qdrant is down.

        Raises:
            VectorStorageError: Always.
        """
        raise VectorStorageError("down")

    call = AIMessage("", tool_calls=[{"name": "broken", "args": {}, "id": "c1"}])
    graph = build_agent_graph(ScriptedChatModel(replies=[call]), [broken])

    with pytest.raises(VectorStorageError):
        await graph.ainvoke(new_question(HumanMessage("q")))
