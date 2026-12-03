import asyncio
import time
from typing import get_args

from langchain_core.messages import HumanMessage

from core.config import settings
from modules.ai.providers import ModelRole, get_chat_model

QUESTION = "Name three European capitals."


async def ask(role: ModelRole) -> None:
    """Send QUESTION to the model of the given role and print timing and answer.

    Args:
        role: The model role whose configured provider should answer.
    """
    provider = settings.AGENT_PROVIDER if role == "agent" else settings.JUDGE_PROVIDER
    model = get_chat_model(role)

    start = time.perf_counter()
    reply = await model.ainvoke([HumanMessage(QUESTION)])
    elapsed = time.perf_counter() - start

    print(f"[{role} / {provider}] {elapsed:.1f}s\n{reply.text}\n")


async def main() -> None:
    """Ask the question through every role."""
    for role in get_args(ModelRole):
        await ask(role)


if __name__ == "__main__":
    asyncio.run(main())
