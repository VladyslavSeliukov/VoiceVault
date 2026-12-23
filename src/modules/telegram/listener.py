import json
from typing import Any

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import ReplyKeyboardRemove

from core.logger import logger
from core.redis import redis_client
from modules.agent.schemas import AgentAnswerEvent, AgentErrorEvent, AgentErrorType
from modules.telegram.keyboards.voice import build_flush_keyboard
from modules.telegram.templates import UI
from modules.telegram.utils import md_to_telegram_html, split_message

AGENT_ERROR_TEXTS: dict[AgentErrorType, str] = {
    "busy": UI.AGENT_BUSY,
    "loop": UI.AGENT_LOOP,
    "timeout": UI.AGENT_TIMEOUT,
    "model_unavailable": UI.AGENT_MODEL_UNAVAILABLE,
    "internal": UI.AGENT_ERROR,
    "critical": UI.AGENT_ERROR,
}


async def _handle_stt_completed(
    bot: Bot, user_id: int, status_id: int | None, payload: dict[str, Any]
) -> None:
    queue_length = payload.get("queue_length", 0)
    text = UI.STT_BUFFERED.format(queue_length=queue_length)

    if not status_id:
        await bot.send_message(
            chat_id=user_id, text=text, reply_markup=build_flush_keyboard()
        )
        return

    try:
        await bot.edit_message_text(chat_id=user_id, message_id=status_id, text=text)
    except Exception:
        await bot.delete_message(chat_id=user_id, message_id=status_id)
        await bot.send_message(
            chat_id=user_id, text=text, reply_markup=build_flush_keyboard()
        )


async def _handle_stt_error(
    bot: Bot, user_id: int, status_id: int | None, payload: dict[str, Any]
) -> None:
    error_type = payload.get("error_type")
    text = UI.ERROR_INTERNAL

    if error_type == "duplicate":
        text = UI.STT_DUPLICATE
    elif error_type == "empty":
        text = UI.STT_EMPTY
    elif error_type == "critical":
        text = UI.ERROR_CRITICAL

    if status_id:
        try:
            await bot.edit_message_text(
                chat_id=user_id, message_id=status_id, text=text
            )
        except Exception:
            pass


async def _handle_llm_completed(bot: Bot, user_id: int, status_id: int | None) -> None:
    if status_id:
        try:
            await bot.delete_message(chat_id=user_id, message_id=status_id)
        except Exception:
            pass

    await bot.send_message(
        chat_id=user_id, text=UI.LLM_SUCCESS, reply_markup=ReplyKeyboardRemove()
    )


async def _handle_llm_error(bot: Bot, user_id: int, status_id: int | None) -> None:
    if status_id:
        try:
            await bot.delete_message(chat_id=user_id, message_id=status_id)
        except Exception:
            pass

    await bot.send_message(chat_id=user_id, text=UI.ERROR_RETRY)


async def _replace_status(
    bot: Bot, user_id: int, status_id: int | None, text: str
) -> None:
    """Show a result in place of the status message, or as a new message.

    A new message is sent when there is no status to edit or the edit fails,
    e.g. because the user deleted the status. An edit to the same text means
    the result is already shown, e.g. after a repeated delivery, so nothing
    is sent again.

    Args:
        bot: The bot instance.
        user_id: Chat to show the text in.
        status_id: Telegram message ID of the status, if there is one.
        text: HTML text to show.
    """
    if status_id:
        try:
            await bot.edit_message_text(
                chat_id=user_id, message_id=status_id, text=text
            )
            return
        except TelegramBadRequest as e:
            if "message is not modified" in e.message:
                return
            logger.warning(f"[listener] Could not edit status {status_id}, resending")
    await bot.send_message(chat_id=user_id, text=text)


def _render_answer(event: AgentAnswerEvent) -> list[str]:
    """Turn the agent's answer and its sources into Telegram messages.

    The text is split while it is still Markdown, so no HTML tag is cut.

    Args:
        event: The answer event from the worker.

    Returns:
        HTML messages in reading order; the sources end the last one.
    """
    text = UI.AGENT_ANSWER.format(answer=event.answer)
    if event.sources:
        sources = "\n".join(f"- `{name}`" for name in event.sources)
        text += "\n\n" + UI.AGENT_SOURCES.format(sources=sources)
    return [md_to_telegram_html(part) for part in split_message(text)]


async def _handle_agent_answer(
    bot: Bot, user_id: int, status_id: int | None, payload: dict[str, Any]
) -> None:
    """Replace the "thinking" status with the agent's answer.

    A long answer continues in new messages after the status.

    Args:
        bot: The bot instance.
        user_id: Chat the question came from.
        status_id: Telegram message ID of the "thinking" status.
        payload: The agent_answer event as received from Redis.
    """
    first, *rest = _render_answer(AgentAnswerEvent.model_validate(payload))
    await _replace_status(bot, user_id, status_id, first)
    for part in rest:
        await bot.send_message(chat_id=user_id, text=part)


async def _handle_agent_error(
    bot: Bot, user_id: int, status_id: int | None, payload: dict[str, Any]
) -> None:
    """Replace the "thinking" status with what went wrong.

    Args:
        bot: The bot instance.
        user_id: Chat the question came from.
        status_id: Telegram message ID of the "thinking" status.
        payload: The agent_error event as received from Redis.
    """
    event = AgentErrorEvent.model_validate(payload)
    await _replace_status(bot, user_id, status_id, AGENT_ERROR_TEXTS[event.error_type])


async def process_event(bot: Bot, payload: dict[str, Any]) -> None:
    """Routes a single parsed event to the appropriate handler."""
    event_type = payload.get("event_type")
    user_id = payload.get("user_id")
    status_id = payload.get("status_message_id")

    if not user_id or not event_type:
        return

    match event_type:
        case "stt_completed":
            await _handle_stt_completed(bot, user_id, status_id, payload)
        case "stt_error":
            await _handle_stt_error(bot, user_id, status_id, payload)
        case "llm_completed":
            await _handle_llm_completed(bot, user_id, status_id)
        case "llm_error":
            await _handle_llm_error(bot, user_id, status_id)
        case "agent_answer":
            await _handle_agent_answer(bot, user_id, status_id, payload)
        case "agent_error":
            await _handle_agent_error(bot, user_id, status_id, payload)
        case _:
            logger.warning(f"[listener] Unknown event type: {event_type}")


async def listen_ui_events(bot: Bot) -> None:
    """Background task to listen for UI events from Redis and update Telegram."""
    pubsub = redis_client.pubsub()
    await pubsub.subscribe("telegram_ui_events")
    logger.info("[listener] Subscribed to telegram_ui_events channel")

    try:
        async for message in pubsub.listen():
            if message["type"] != "message":
                continue

            try:
                payload = json.loads(message["data"])
                await process_event(bot, payload)
            except Exception:
                logger.exception("[listener] Failed to process UI event")
    finally:
        await pubsub.unsubscribe("telegram_ui_events")
        await pubsub.close()
