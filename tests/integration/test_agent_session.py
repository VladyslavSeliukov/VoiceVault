from modules.agent.session import current_thread_id, start_new_session

USER_ID = 7


async def test_user_starts_in_first_dialog() -> None:
    """Verifies a user who never ran /new asks in dialog 0."""
    assert await current_thread_id(USER_ID) == "7:0"


async def test_new_session_becomes_current() -> None:
    """Verifies /new moves the user's next questions to a fresh dialog."""
    new_thread = await start_new_session(USER_ID)

    assert new_thread == "7:1"
    assert await current_thread_id(USER_ID) == "7:1"


async def test_each_new_session_gets_next_number() -> None:
    """Verifies repeated /new never returns to an earlier dialog."""
    await start_new_session(USER_ID)

    assert await start_new_session(USER_ID) == "7:2"


async def test_sessions_of_users_are_independent() -> None:
    """Verifies one user's /new does not move another user's dialog."""
    await start_new_session(USER_ID)

    assert await current_thread_id(8) == "8:0"
