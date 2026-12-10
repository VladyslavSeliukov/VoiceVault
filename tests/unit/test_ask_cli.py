from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from scripts import ask_cli
from tests.unit.test_agent_graph import ScriptedChatModel


def test_prints_tool_call_with_its_arguments(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifies a tool request shows which tool and which arguments."""
    message = AIMessage(
        "", tool_calls=[{"name": "search_notes", "args": {"query": "gym"}, "id": "1"}]
    )

    ask_cli._print_message("agent", message)

    assert capsys.readouterr().out == "[agent] call search_notes({'query': 'gym'})\n"


def test_marks_failed_tool_result(capsys: pytest.CaptureFixture[str]) -> None:
    """Verifies a tool error is visible in the step log."""
    message = ToolMessage(
        "Note 'x.md' not found.", name="get_note", tool_call_id="1", status="error"
    )

    ask_cli._print_message("tools", message)

    out = capsys.readouterr().out
    assert out.startswith("[tools] get_note (error) -> ")
    assert "not found" in out


def test_prints_final_answer(capsys: pytest.CaptureFixture[str]) -> None:
    """Verifies a plain model reply is printed as the answer."""
    ask_cli._print_message("agent", AIMessage("No notes about it."))

    assert capsys.readouterr().out == "[agent] answer:\nNo notes about it.\n"


async def test_ask_reports_recursion_limit_instead_of_crashing(
    mocker: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies a model stuck on tool calls ends with a message, not a traceback."""
    looping = ScriptedChatModel(
        replies=[
            AIMessage(
                "",
                tool_calls=[{"name": "list_tags", "args": {}, "id": f"call-{i}"}],
            )
            for i in range(ask_cli.RECURSION_LIMIT)
        ]
    )
    mocker.patch.object(ask_cli, "get_chat_model", return_value=looping)
    mocker.patch(
        "modules.ai.tools.core.get_all_tags",
        new_callable=mocker.AsyncMock,
        return_value=["health"],
    )
    mocker.patch("modules.ai.tools.langchain.AsyncSessionLocal")

    await ask_cli.ask("q")

    out = capsys.readouterr().out
    assert f"Stopped: no answer within {ask_cli.RECURSION_LIMIT} steps." in out
