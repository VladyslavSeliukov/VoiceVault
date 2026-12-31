from typing import Any

from aiogram import Bot

from modules.telegram.ui import setup_bot_ui


async def test_menu_lists_commands_about_notes(mocker: Any) -> None:
    """Verifies /ask, /new, /rag and /stats are shown in the bot's command menu."""
    bot: Any = mocker.AsyncMock(spec=Bot)

    await setup_bot_ui(bot)

    commands = [c.command for c in bot.set_my_commands.call_args.args[0]]
    assert {"ask", "new", "rag", "stats"} <= set(commands)
