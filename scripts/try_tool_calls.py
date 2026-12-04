import asyncio
import time
from datetime import date
from typing import get_args

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from core.config import settings
from modules.ai.providers import ModelRole, get_chat_model
from modules.ai.tools.langchain import search_notes_tool

QUESTIONS = [
    "What did I say about the gym in November?",
    "Find my notes tagged work.",
    "Hi, how are you?",
]


async def ask(role: ModelRole, question: str) -> None:
    """Send one question to the role's model with the search tool bound.

    Args:
        role: The model role whose configured provider should answer.
        question: The user question to send.
    """
    provider = settings.AGENT_PROVIDER if role == "agent" else settings.JUDGE_PROVIDER
    model = get_chat_model(role).bind_tools([search_notes_tool])
    messages = [
        SystemMessage(f"Today is {date.today().isoformat()}."),
        HumanMessage(question),
    ]

    start = time.perf_counter()
    reply = await model.ainvoke(messages)
    elapsed = time.perf_counter() - start

    print(f"[{role} / {provider}] {elapsed:.1f}s")
    if isinstance(reply, AIMessage) and reply.tool_calls:
        for call in reply.tool_calls:
            print(f"  tool_call: {call['name']}({call['args']})")
    else:
        print(f"  text: {reply.text[:200]!r}")


async def main() -> None:
    """Ask every question through every role and print what each model did."""
    for question in QUESTIONS:
        print(f"\n=== {question}")
        for role in get_args(ModelRole):
            await ask(role, question)


if __name__ == "__main__":
    asyncio.run(main())
