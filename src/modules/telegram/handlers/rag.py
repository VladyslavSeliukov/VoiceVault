from aiogram import Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from core.exceptions import VoiceVaultError
from core.logger import logger
from core.metrics.definitions import BusinessMetrics
from modules.ai.llm.client import generate_rag_response
from modules.rag.service import find_context
from modules.telegram.templates import UI
from modules.telegram.utils import md_to_telegram_html

router = Router()


@router.message(Command("rag"))
async def handle_rag_command(message: Message, command: CommandObject) -> None:
    """Answers the /rag Telegram command from the user's notes.

    Finds the relevant notes, asks the LLM to answer from them, and updates the
    status message at each stage. If no notes are found or their files are
    missing, says so without calling the LLM.

    All internal exceptions (e.g., database timeouts, filesystem errors, or LLM
    failures) are caught and logged, notifying the user via the Telegram UI
    instead of raising an unhandled exception.

    Args:
        message (Message): The Telegram message object triggering the command.
        command (CommandObject): The parsed command arguments containing the user's
            actual query string.
    """
    if not command.args:
        await message.answer(UI.RAG_USAGE)
        return

    BusinessMetrics.RAG_QUERIES.inc()
    query = command.args

    user_id = message.from_user.id if message.from_user else "unknown"
    logger.info(f"[rag] Started RAG pipeline for user={user_id}")

    status_msg = await message.answer(UI.RAG_SEARCHING)

    try:
        context = await find_context(query)

        if not context.found:
            await status_msg.edit_text(UI.RAG_NO_NOTES)
            return
        if not context.sources:
            await status_msg.edit_text(UI.RAG_MISSING_FILES)
            return

        await status_msg.edit_text(UI.RAG_ANALYZING)
        raw_answer = await generate_rag_response(query=query, context=context.text)
        safe_html_answer = md_to_telegram_html(raw_answer)

        sources_text = "\n".join([f"- <code>{src}</code>" for src in context.sources])
        final_text = UI.RAG_ANSWER.format(answer=safe_html_answer, sources=sources_text)

        await status_msg.edit_text(final_text)

    except VoiceVaultError:
        logger.exception("[rag] Domain error processing RAG query")
        await status_msg.edit_text(UI.ERROR_INTERNAL)

    except Exception:
        logger.exception("[rag] Fatal unexpected error processing RAG query")
        await status_msg.edit_text(UI.ERROR_CRITICAL)
