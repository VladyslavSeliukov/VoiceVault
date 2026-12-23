from typing import Any, get_args
from unittest.mock import MagicMock

import pytest
from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest

from modules.agent.schemas import AgentAnswerEvent, AgentErrorEvent, AgentErrorType
from modules.telegram.listener import AGENT_ERROR_TEXTS, process_event
from modules.telegram.templates import UI

USER_ID = 7
STATUS_ID = 100


@pytest.fixture
def bot(mocker: Any) -> Any:
    """Provide a bot whose Telegram calls are recorded instead of sent.

    Returns:
        Mocked Bot instance.
    """
    mock: Any = mocker.AsyncMock(spec=Bot)
    return mock


def _answer(answer: str, sources: list[str], status_id: int | None = STATUS_ID) -> Any:
    """Build an agent_answer payload as the listener reads it from Redis.

    Args:
        answer: The agent's Markdown answer.
        sources: Filenames of the source notes.
        status_id: Telegram message ID of the "thinking" status.

    Returns:
        The event as a JSON-like dict.
    """
    event = AgentAnswerEvent(
        user_id=USER_ID, status_message_id=status_id, answer=answer, sources=sources
    )
    return event.model_dump()


def _edit_fails(bot: Any, message: str) -> None:
    """Make editing the status fail the way Telegram reports it.

    Args:
        bot: The mocked bot.
        message: Error text Telegram returns.
    """
    bot.edit_message_text.side_effect = TelegramBadRequest(
        method=MagicMock(), message=message
    )


async def test_answer_replaces_status_with_html_and_sources(bot: Any) -> None:
    """Verifies the status turns into the formatted answer with its notes."""
    await process_event(bot, _answer("Train **3x** a week.", ["Gym.md", "a&b.md"]))

    bot.edit_message_text.assert_awaited_once_with(
        chat_id=USER_ID,
        message_id=STATUS_ID,
        text=(
            "🤖 Train <b>3x</b> a week.\n\n"
            "📚 <b>Sources:</b>\n- <code>Gym.md</code>\n- <code>a&amp;b.md</code>"
        ),
    )
    bot.send_message.assert_not_awaited()


async def test_answer_without_sources_has_no_sources_block(bot: Any) -> None:
    """Verifies an answer from no notes does not show an empty sources header."""
    await process_event(bot, _answer("No notes about it.", []))

    text = bot.edit_message_text.call_args.kwargs["text"]
    assert text == "🤖 No notes about it."


async def test_long_answer_continues_in_new_messages(bot: Any) -> None:
    """Verifies an answer over Telegram's limit is split, status first."""
    answer = "a" * 3000 + "\n\n" + "b" * 3000

    await process_event(bot, _answer(answer, ["Gym.md"]))

    first = bot.edit_message_text.call_args.kwargs["text"]
    rest = bot.send_message.call_args.kwargs["text"]
    assert first == "🤖 " + "a" * 3000
    assert rest.startswith("b" * 3000)
    assert rest.endswith("<code>Gym.md</code>")


async def test_answer_is_measured_before_html_escaping(bot: Any) -> None:
    """Verifies the limit counts visible text, which escaping does not lengthen.

    "&" becomes "&amp;" in HTML, so this answer is 4000 characters to the user
    but 7000 in HTML; Telegram counts the 4000, so it fits in one message.
    """
    await process_event(bot, _answer("R&D " * 1000, []))

    bot.edit_message_text.assert_awaited_once()
    bot.send_message.assert_not_awaited()


async def test_answer_is_sent_anew_when_status_is_gone(bot: Any) -> None:
    """Verifies a deleted status does not swallow the answer."""
    _edit_fails(bot, "Bad Request: message to edit not found")

    await process_event(bot, _answer("Found it.", []))

    bot.send_message.assert_awaited_once_with(chat_id=USER_ID, text="🤖 Found it.")


async def test_repeated_answer_is_not_sent_twice(bot: Any) -> None:
    """Verifies a republished answer already shown in the status is not resent."""
    _edit_fails(bot, "Bad Request: message is not modified")

    await process_event(bot, _answer("Found it.", []))

    bot.send_message.assert_not_awaited()


async def test_answer_without_status_is_sent_as_new_message(bot: Any) -> None:
    """Verifies an event with no status to edit still reaches the user."""
    await process_event(bot, _answer("Found it.", [], status_id=None))

    bot.edit_message_text.assert_not_awaited()
    bot.send_message.assert_awaited_once_with(chat_id=USER_ID, text="🤖 Found it.")


@pytest.mark.parametrize(
    ("error_type", "text"),
    [
        ("busy", UI.AGENT_BUSY),
        ("loop", UI.AGENT_LOOP),
        ("timeout", UI.AGENT_TIMEOUT),
        ("model_unavailable", UI.AGENT_MODEL_UNAVAILABLE),
        ("internal", UI.AGENT_ERROR),
        ("critical", UI.AGENT_ERROR),
    ],
)
async def test_error_replaces_status_with_its_text(
    bot: Any, error_type: AgentErrorType, text: str
) -> None:
    """Verifies each error type tells the user what happened.

    Args:
        bot: The mocked bot.
        error_type: Kind of failure reported by the worker.
        text: Message the user should see.
    """
    event = AgentErrorEvent(
        user_id=USER_ID, status_message_id=STATUS_ID, error_type=error_type
    )

    await process_event(bot, event.model_dump())

    bot.edit_message_text.assert_awaited_once_with(
        chat_id=USER_ID, message_id=STATUS_ID, text=text
    )


async def test_other_edit_errors_are_not_mistaken_for_success(bot: Any) -> None:
    """Verifies only "not modified" counts as already shown."""
    _edit_fails(bot, "Bad Request: message can't be edited")
    event = AgentErrorEvent(
        user_id=USER_ID, status_message_id=STATUS_ID, error_type="busy"
    )

    await process_event(bot, event.model_dump())

    bot.send_message.assert_awaited_once_with(chat_id=USER_ID, text=UI.AGENT_BUSY)


def test_every_agent_error_has_a_text() -> None:
    """Verifies a new error type cannot be added without telling the user."""
    assert set(AGENT_ERROR_TEXTS) == set(get_args(AgentErrorType))
