from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from pytest_mock import MockerFixture

from eval.answers.schemas import Reply
from eval.dataset.schemas import EvalDialog
from eval.dialogs.systems import (
    ask_agent_in_dialog,
    ask_last_turn,
    ask_with_rewriting,
    rewrite_question,
)
from modules.ai.agent.graph import build_agent_graph
from tests.helpers import Traces, trace_attribute
from tests.unit.test_agent_graph import ScriptedChatModel


@tool
def get_note(filename: str) -> str:
    """Return the text of a note."""
    return f"text of {filename}"


TOOLS: list[BaseTool] = [get_note]


@pytest.fixture
def dialog() -> EvalDialog:
    """Dialog of three turns.

    Returns:
        The dialog.
    """
    return EvalDialog(
        id="services",
        kind="about_dialog",
        turns=["How much in April?", "And in September?", "Which was more?"],
        standalone="Which service cost more?",
        expected_notes=["April.md"],
        reference_facts=["September"],
    )


@pytest.fixture
def rag(mocker: MockerFixture) -> AsyncMock:
    """Replace /rag.

    Returns:
        Mock that repeats the question it got in its answer.
    """

    async def answer(question: str, model: object) -> Reply:
        """Return an answer to any question."""
        return Reply(text=f"<{question}>", notes=f"notes for {question}")

    return mocker.patch("eval.dialogs.systems.ask_rag", side_effect=answer)


def _model(*replies: str) -> AsyncMock:
    """Return a model that gives these replies in turn."""
    return AsyncMock(ainvoke=AsyncMock(side_effect=[AIMessage(r) for r in replies]))


async def test_rag_gets_only_the_last_turn(dialog: EvalDialog, rag: AsyncMock) -> None:
    """The command has no memory, and the eval does not give it one."""
    await ask_last_turn(None, dialog)

    rag.assert_awaited_once_with("Which was more?", None)


async def test_every_follow_up_is_rewritten(dialog: EvalDialog, rag: AsyncMock) -> None:
    """The first turn is sent as it is, the others with what was said before."""
    model, answer_model = _model("September price?", "April or September?"), _model()

    reply = await ask_with_rewriting(model, answer_model, dialog)

    assert [call.args[0] for call in rag.await_args_list] == [
        "How much in April?",
        "September price?",
        "April or September?",
    ]
    assert all(call.args[1] is answer_model for call in rag.await_args_list)
    last_prompt = model.ainvoke.await_args.args[0][0].text
    assert "User: And in September?\nAssistant: <September price?>" in last_prompt
    assert reply.notes == "notes for April or September?"
    assert reply.seconds is not None
    assert reply.dialog[-1] == "Rewritten: April or September?"


@pytest.mark.parametrize(
    ("reply", "question"), [(' "April?" \n', "April?"), (" ", "And in April?")]
)
async def test_rewritten_question(reply: str, question: str) -> None:
    """Quotes are dropped, and an empty reply leaves the follow-up as it was."""
    assert await rewrite_question(_model(reply), ["User: Hi"], "And in April?") == (
        question
    )


async def test_agent_remembers_the_dialog(dialog: EvalDialog) -> None:
    """Every turn sees the earlier ones, and the notes of all turns are judged."""
    call = {"name": "get_note", "args": {"filename": "April.md"}, "id": "1"}
    answers = [AIMessage(text) for text in ("$980", "$1,340", "September")]
    model = ScriptedChatModel(replies=[AIMessage("", tool_calls=[call]), *answers])
    graph = build_agent_graph(model, TOOLS, InMemorySaver())

    reply = await ask_agent_in_dialog(graph, dialog)

    assert (reply.text, reply.notes) == ("September", "text of April.md")
    last_prompt = [message.text for message in model.seen[-1]]
    assert last_prompt[-3:] == ["And in September?", "$1,340", "Which was more?"]
    assert reply.dialog[:2] == ["User: How much in April?", "Assistant: $980"]


async def test_dialogs_do_not_see_each_other(dialog: EvalDialog) -> None:
    """The same graph starts every dialog without a history."""
    model = ScriptedChatModel(replies=[AIMessage(text) for text in "abcdef"])
    graph = build_agent_graph(model, TOOLS, InMemorySaver())

    await ask_agent_in_dialog(graph, dialog)
    await ask_agent_in_dialog(graph, dialog)

    _, question = model.seen[3]
    assert question.text == "How much in April?"


async def test_dialog_is_one_session_in_langfuse(
    dialog: EvalDialog, traces: Traces
) -> None:
    """Every turn is a trace, and all of them are found by the dialog's ID."""
    model = ScriptedChatModel(replies=[AIMessage(text) for text in "abc"])
    graph = build_agent_graph(model, TOOLS, InMemorySaver())

    await ask_agent_in_dialog(graph, dialog)

    runs = [step for step in traces() if step.parent is None]
    assert len(runs) == 3
    [session] = {trace_attribute(run, "session.id") for run in runs}
    assert session.startswith("eval:services:")
    assert all("eval" in trace_attribute(run, "langfuse.trace.tags") for run in runs)
