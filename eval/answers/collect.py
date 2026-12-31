import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from itertools import product
from pathlib import Path
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig

from core.config import settings
from core.exceptions import AgentModelUnavailableError, VoiceVaultError
from core.logger import logger
from eval.answers.schemas import AnswersReport, Question, Reply, System, SystemAnswer
from eval.harness.environment import RUNS
from eval.harness.progress import save_progress
from modules.agent.runs import run_config
from modules.ai.agent.errors import agent_errors
from modules.ai.agent.graph import AgentGraph
from modules.ai.agent.state import new_question
from modules.ai.llm.client import generate_rag_response
from modules.ai.llm.prompts import PROMPT_VERSION, RAG_SYSTEM_PROMPT
from modules.ai.providers import get_chat_model
from modules.rag.service import find_context
from modules.telegram.templates import UI

# How to ask one system one question or one dialog.
type Ask[Q] = Callable[[Q], Awaitable[Reply]]


def rag_model() -> BaseChatModel | None:
    """Pick the model that writes the answers of /rag in this run.

    In the bot /rag always uses the local model. To compare models, the eval gives it
    the model of the agent whenever that is another one.

    Returns:
        The model of the agent, or None for the model the bot uses.
    """
    return None if settings.AGENT_PROVIDER == "ollama" else get_chat_model("agent")


async def ask_rag(question: str, model: BaseChatModel | None = None) -> Reply:
    """Answer a question the way the /rag command does.

    Args:
        question: What the user asks.
        model: Model that writes the answer instead of the one the bot uses; it gets
            the same prompt.

    Returns:
        The answer and the notes the model got in its prompt.
    """
    context = await find_context(question)
    if not context.sources:
        return Reply(text=UI.RAG_NO_NOTES, notes="")
    if model is None:
        text = await generate_rag_response(query=question, context=context.text)
    else:
        system = SystemMessage(RAG_SYSTEM_PROMPT.format(context=context.text))
        with agent_errors():
            text = (await model.ainvoke([system, HumanMessage(question)])).text
    return Reply(text=text, notes=context.text)


def agent_reply(messages: Sequence[AnyMessage]) -> Reply:
    """Take the last answer out of a conversation with the agent.

    Args:
        messages: The whole conversation.

    Returns:
        The answer and everything the agent's tools returned.
    """
    results = [message.text for message in messages if isinstance(message, ToolMessage)]
    return Reply(text=messages[-1].text, notes="\n\n".join(results))


def eval_config(case: Question, prompt_version: str = PROMPT_VERSION) -> RunnableConfig:
    """Build the config of a new conversation with the agent.

    It is the config the bot uses. The ID of the question or dialog is a part of the
    conversation's name, which makes its trace easy to find in Langfuse.

    Args:
        case: The question or the dialog.
        prompt_version: Version of the prompts the graph was built with.

    Returns:
        A config no other conversation has, so runs do not remember each other.
    """
    return run_config(
        f"eval:{case.id}:{uuid4().hex[:8]}",
        source="eval",
        prompt_version=prompt_version,
    )


async def ask_agent(
    graph: AgentGraph, case: Question, prompt_version: str = PROMPT_VERSION
) -> Reply:
    """Answer a question the way the /ask command does, in a new dialog.

    Args:
        graph: The agent graph, without a checkpointer.
        case: The question.
        prompt_version: Version of the prompts the graph was built with.

    Returns:
        The answer and everything the agent's tools returned.
    """
    with agent_errors():
        state = await graph.ainvoke(
            new_question(HumanMessage(case.question)), eval_config(case, prompt_version)
        )
    return agent_reply(state["messages"])


async def record_answer[Q: Question](
    system: System, ask: Ask[Q], case: Q, run: int
) -> SystemAnswer:
    """Ask one system one question and note how long it took or why it failed.

    A failure is a result too: the user would get an error instead of an answer.
    Only an unreachable model stops the run, since that says nothing about the
    system.

    Args:
        system: Name of the system.
        ask: How to ask it.
        case: The question or the dialog.
        run: Number of the run, from 1.

    Returns:
        The answer, without text if the system failed.

    Raises:
        AgentModelUnavailableError: If the chat model cannot be used at all.
    """
    start = time.perf_counter()
    reply, error = None, None
    try:
        reply = await ask(case)
    except AgentModelUnavailableError:
        raise
    except VoiceVaultError as e:
        logger.warning(f"[eval] {system} failed on {case.id}: {e}")
        error = f"{type(e).__name__}: {e}"
    seconds = time.perf_counter() - start
    if reply and reply.seconds is not None:
        seconds = reply.seconds
    logger.info(f"[eval] Run {run}, {system}, {case.id}: {seconds:.1f}s")
    return SystemAnswer(
        run=run,
        system=system,
        case_id=case.id,
        seconds=round(seconds, 1),
        text=reply.text if reply else None,
        notes=reply.notes if reply else "",
        error=error,
        dialog=reply.dialog if reply else [],
    )


async def collect_answers[Q: Question](
    cases: Sequence[Q],
    systems: Mapping[System, Ask[Q]],
    report: AnswersReport,
    progress: Path,
) -> None:
    """Ask every system every question and add the answers to the report.

    Questions the report already has answers to are skipped, and every new
    answer is saved at once, so a stopped run can be continued. The local model
    serves one request at a time, so asking in parallel would only make the
    measured times meaningless.

    Args:
        cases: The questions or the dialogs.
        systems: Every system with the way to ask it.
        report: Report to fill.
        progress: File to keep the unfinished report in.
    """
    answered = {(a.run, a.case_id, a.system) for a in report.answers}
    for run, case, system in product(range(1, RUNS + 1), cases, systems):
        if (run, case.id, system) in answered:
            continue
        report.answers.append(await record_answer(system, systems[system], case, run))
        save_progress(progress, report)
