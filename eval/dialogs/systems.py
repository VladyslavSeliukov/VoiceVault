import time
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from core.config import settings
from eval.answers.collect import agent_reply, ask_rag
from eval.answers.schemas import Reply
from eval.dataset.schemas import EvalDialog
from eval.dialogs.prompts import STANDALONE_QUESTION_PROMPT
from modules.ai.agent.errors import agent_errors
from modules.ai.agent.graph import AgentGraph
from modules.ai.agent.state import new_question


async def ask_last_turn(
    answer_model: BaseChatModel | None, dialog: EvalDialog
) -> Reply:
    """Send only the last turn to /rag, which has no memory of the others.

    Args:
        answer_model: Model that writes the answers, see rag_model.
        dialog: The dialog.

    Returns:
        The answer to the last turn.
    """
    return await ask_rag(dialog.turns[-1], answer_model)


async def rewrite_question(
    model: BaseChatModel, dialog: list[str], question: str
) -> str:
    """Ask the model to rewrite a follow-up so that it makes sense alone.

    Args:
        model: The model of the agent, so that both systems use the same one.
        dialog: What was asked and answered before, one line each.
        question: The follow-up.

    Returns:
        The new question, or the follow-up itself if the model returned nothing.
    """
    prompt = STANDALONE_QUESTION_PROMPT.format(
        dialog="\n".join(dialog), question=question
    )
    with agent_errors():
        response = await model.ainvoke([HumanMessage(prompt)])
    return response.text.strip().strip('"') or question


async def ask_with_rewriting(
    model: BaseChatModel, answer_model: BaseChatModel | None, dialog: EvalDialog
) -> Reply:
    """Go through a dialog with /rag, rewriting every turn after the first.

    Args:
        model: Model that rewrites the turns.
        answer_model: Model that writes the answers, see rag_model.
        dialog: The dialog.

    Returns:
        The answer to the last turn. Its time includes the rewriting.
    """
    log: list[str] = []
    for turn in dialog.turns[:-1]:
        question = await rewrite_question(model, log, turn) if log else turn
        reply = await ask_rag(question, answer_model)
        log += [f"User: {turn}", f"Assistant: {reply.text}"]

    start = time.perf_counter()
    question = await rewrite_question(model, log, dialog.turns[-1])
    reply = await ask_rag(question, answer_model)
    seconds = time.perf_counter() - start
    log += [f"User: {dialog.turns[-1]}", f"Rewritten: {question}"]
    return reply.model_copy(update={"seconds": seconds, "dialog": log})


async def ask_agent_in_dialog(graph: AgentGraph, dialog: EvalDialog) -> Reply:
    """Go through a dialog with the agent, the way /ask does.

    An error on any turn fails the whole dialog: without that answer the next
    question would not be the same dialog any more.

    Args:
        graph: The agent graph with a checkpointer, which remembers the dialog.
        dialog: The dialog.

    Returns:
        The answer to the last turn, with everything the tools returned in the
        whole dialog: the agent may answer from the notes of an earlier turn.
    """
    config: RunnableConfig = {
        "configurable": {"thread_id": str(uuid4())},
        "recursion_limit": settings.AGENT_RECURSION_LIMIT,
    }
    log: list[str] = []
    for turn in dialog.turns:
        start = time.perf_counter()
        with agent_errors():
            state = await graph.ainvoke(new_question(HumanMessage(turn)), config)
        reply = agent_reply(state["messages"])
        seconds = time.perf_counter() - start
        log += [f"User: {turn}", f"Assistant: {reply.text}"]
    return reply.model_copy(update={"seconds": seconds, "dialog": log})
