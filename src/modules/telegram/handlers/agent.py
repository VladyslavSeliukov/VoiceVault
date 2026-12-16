from aiogram import Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from core.logger import logger
from core.metrics.definitions import BusinessMetrics
from modules.agent.session import current_thread_id, start_new_session
from modules.agent.tasks import agent_ask_task
from modules.telegram.templates import UI

router = Router()


@router.message(Command("ask"))
async def handle_ask_command(message: Message, command: CommandObject) -> None:
    """Queue the user's question for the agent and show a "thinking" status.

    The handler only enqueues: an agent run takes up to minutes, and waiting
    for it here would hold the update far longer than Telegram and aiogram
    expect. The worker answers later by replacing the status through the
    listener. The dialog is fixed now, so /new sent while the question waits
    in the queue does not move it to the new dialog.

    Args:
        message: The incoming /ask message.
        command: Parsed command; its args are the question.
    """
    if not message.from_user:
        logger.warning("[agent] Received /ask without from_user context")
        return
    if not command.args:
        await message.answer(UI.AGENT_USAGE)
        return

    BusinessMetrics.AGENT_QUESTIONS.inc()
    user_id = message.from_user.id
    status_msg = await message.answer(UI.AGENT_THINKING)

    try:
        await agent_ask_task.kiq(
            user_id=user_id,
            thread_id=await current_thread_id(user_id),
            question=command.args,
            status_message_id=status_msg.message_id,
        )
    except Exception:
        logger.exception("[agent] Failed to queue the question")
        await status_msg.edit_text(UI.AGENT_QUEUE_ERROR)


@router.message(Command("new"))
async def handle_new_command(message: Message) -> None:
    """Start a new, empty dialog with the agent.

    Args:
        message: The incoming /new message.
    """
    if not message.from_user:
        logger.warning("[agent] Received /new without from_user context")
        return

    try:
        await start_new_session(message.from_user.id)
    except Exception:
        logger.exception("[agent] Failed to start a new dialog")
        await message.answer(UI.ERROR_INTERNAL)
        return

    await message.answer(UI.AGENT_NEW_SESSION)
