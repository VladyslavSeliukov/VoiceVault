import time
from itertools import product
from pathlib import Path
from typing import get_args

from langchain_core.messages import HumanMessage, ToolMessage

from core.config import settings
from core.exceptions import AgentModelUnavailableError, VoiceVaultError
from core.logger import logger
from eval.progress import save_progress
from eval.schemas import (
    AnswersReport,
    EvalCase,
    EvalDataset,
    Reply,
    System,
    SystemAnswer,
)
from modules.ai.agent.errors import agent_errors
from modules.ai.agent.graph import AgentGraph
from modules.ai.agent.state import new_question
from modules.ai.llm.client import generate_rag_response
from modules.rag.service import find_context
from modules.telegram.templates import UI

# One run is noise: conclusions are drawn from the average.
RUNS = 2
SYSTEMS: tuple[System, ...] = get_args(System)


async def ask_rag(question: str) -> Reply:
    """Answer a question the way the /rag command does.

    Args:
        question: What the user asks.

    Returns:
        The answer and the notes the model got in its prompt.
    """
    context = await find_context(question)
    if not context.sources:
        return Reply(text=UI.RAG_NO_NOTES, notes="")
    text = await generate_rag_response(query=question, context=context.text)
    return Reply(text=text, notes=context.text)


async def ask_agent(graph: AgentGraph, question: str) -> Reply:
    """Answer a question the way the /ask command does, in a new dialog.

    Args:
        graph: The agent graph, without a checkpointer.
        question: What the user asks.

    Returns:
        The answer and everything the agent's tools returned.
    """
    with agent_errors():
        state = await graph.ainvoke(
            new_question(HumanMessage(question)),
            {"recursion_limit": settings.AGENT_RECURSION_LIMIT},
        )
    messages = state["messages"]
    results = [message.text for message in messages if isinstance(message, ToolMessage)]
    return Reply(text=messages[-1].text, notes="\n\n".join(results))


async def _record(
    system: System, case: EvalCase, run: int, graph: AgentGraph
) -> SystemAnswer:
    """Ask one system one question and note how long it took or why it failed.

    A failure is a result too: the user would get an error instead of an answer.
    Only an unreachable model stops the run, since that says nothing about the
    system.

    Args:
        system: Which system to ask.
        case: The question.
        run: Number of the run, from 1.
        graph: The agent graph, without a checkpointer.

    Returns:
        The answer, without text if the system failed.

    Raises:
        AgentModelUnavailableError: If the chat model cannot be used at all.
    """
    start = time.perf_counter()
    text, notes, error = None, "", None
    try:
        reply = await (
            ask_rag(case.question)
            if system == "rag"
            else ask_agent(graph, case.question)
        )
        text, notes = reply.text, reply.notes
    except AgentModelUnavailableError:
        raise
    except VoiceVaultError as e:
        logger.warning(f"[eval] {system} failed on {case.id}: {e}")
        error = f"{type(e).__name__}: {e}"
    seconds = round(time.perf_counter() - start, 1)
    logger.info(f"[eval] Run {run}, {system}, {case.id}: {seconds}s")
    return SystemAnswer(
        run=run,
        system=system,
        case_id=case.id,
        seconds=seconds,
        text=text,
        notes=notes,
        error=error,
    )


async def collect_answers(
    dataset: EvalDataset, graph: AgentGraph, report: AnswersReport, progress: Path
) -> None:
    """Ask both systems every question and add the answers to the report.

    Questions the report already has answers to are skipped, and every new
    answer is saved at once, so a stopped run can be continued. The local model
    serves one request at a time, so asking in parallel would only make the
    measured times meaningless.

    Args:
        dataset: The question set.
        graph: The agent graph, without a checkpointer.
        report: Report to fill.
        progress: File to keep the unfinished report in.
    """
    answered = {(a.run, a.case_id, a.system) for a in report.answers}
    for run, case, system in product(range(1, RUNS + 1), dataset.cases, SYSTEMS):
        if (run, case.id, system) in answered:
            continue
        report.answers.append(await _record(system, case, run, graph))
        save_progress(progress, report)
