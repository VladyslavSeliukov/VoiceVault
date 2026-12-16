from core.redis import RedisKeys, redis_client

FIRST_SESSION = 0


def _thread_id(user_id: int, session: int) -> str:
    """Build the conversation ID the checkpointer stores a dialog under.

    Args:
        user_id: Telegram user ID.
        session: Number of the user's dialog.

    Returns:
        Thread ID in the form "<user_id>:<session>".
    """
    return f"{user_id}:{session}"


async def current_thread_id(user_id: int) -> str:
    """Get the conversation a new question of the user belongs to.

    A user who never started a new dialog is in the first one.

    Args:
        user_id: Telegram user ID.

    Returns:
        Thread ID of the user's current dialog.
    """
    session = await redis_client.get(RedisKeys.agent_session(user_id))
    return _thread_id(user_id, int(session) if session else FIRST_SESSION)


async def start_new_session(user_id: int) -> str:
    """Move the user to a new, empty dialog.

    The old dialog stays in Postgres; only the pointer to the current one moves.

    Args:
        user_id: Telegram user ID.

    Returns:
        Thread ID of the new dialog.
    """
    session = await redis_client.incr(RedisKeys.agent_session(user_id))
    return _thread_id(user_id, session)
