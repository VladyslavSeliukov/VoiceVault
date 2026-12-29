from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from psycopg_pool import PoolClosed

from api.main import create_app
from modules.ai.agent.state import new_question
from tests.unit.test_agent_graph import ScriptedChatModel


async def test_started_app_has_an_agent_that_saves_to_postgres(mocker: Any) -> None:
    """Verifies the whole startup on a real database; only the model is scripted.

    After a restart the dialog is still there, and the pool of the stopped
    application is really closed.
    """
    mocker.patch(
        "modules.agent.runtime.get_chat_model",
        return_value=ScriptedChatModel(replies=[AIMessage("hi")]),
    )
    mocker.patch("api.main.start_metrics_server")
    config: Any = {"configurable": {"thread_id": "api-startup-test"}}
    first, second = create_app(), create_app()

    async with first.router.lifespan_context(first):
        await first.state.agent_graph.ainvoke(new_question(HumanMessage("q")), config)

    async with second.router.lifespan_context(second):
        saved = await second.state.agent_graph.aget_state(config)

    assert [m.content for m in saved.values["messages"]] == ["q", "hi"]
    with pytest.raises(PoolClosed):
        await first.state.agent_graph.aget_state(config)
