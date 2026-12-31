import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.language_models import BaseChatModel
from langfuse import Evaluation

from eval.answers.collect import ask_agent, record_answer
from eval.answers.schemas import AnswerScore, SystemAnswer
from eval.answers.scores import coverage, judge_answer
from eval.dataset.schemas import EvalCase
from eval.harness.report import add_usage
from eval.harness.schemas import TokenUsage
from modules.ai.agent.graph import AgentGraph

# Questions one run asks at the same time. Claude allows far more, but every search
# needs a vector from the local Ollama, which makes them one by one.
CONCURRENCY = 5


def _in_this_loop[R](
    function: Callable[..., Awaitable[R]],
) -> Callable[..., Awaitable[R]]:
    """Let another event loop call a function that has to run in the current one.

    Langfuse runs an experiment in an event loop of its own, in another thread. The
    connections to Postgres, Qdrant and Claude belong to the loop that opened them and
    fail in any other, so the work is sent back here. The context goes along with it,
    which keeps the steps of the agent inside the trace of the experiment.

    Args:
        function: The function to run here.

    Returns:
        A function to call from the other loop, with the same arguments.
    """
    home = asyncio.get_running_loop()

    async def run(**kwargs: Any) -> R:
        """Turn whatever the function returns into a coroutine.

        Args:
            **kwargs: Arguments of the function.

        Returns:
            What the function returns.
        """
        return await function(**kwargs)

    @wraps(function)
    async def call(**kwargs: Any) -> R:
        """Run the function at home and wait for it in the other loop.

        Args:
            **kwargs: Arguments of the function.

        Returns:
            What the function returns.
        """
        future = asyncio.run_coroutine_threadsafe(run(**kwargs), home)
        return await asyncio.wrap_future(future)

    return call


@dataclass(kw_only=True)
class PromptRun:
    """One pass of all questions through the agent with one version of the prompt.

    Langfuse gets the text of the answers and the scores. The answers with the notes
    behind them and the verdicts are kept here, to be saved like those of any eval.

    Attributes:
        graph: The agent graph built with this version of the prompt.
        judge: The judge, from get_chat_model("judge").
        cases: The questions the dataset was made from.
        version: Version of the prompt.
        number: Number of the run with this version, from 1.
        answers: What the agent replied.
        scores: What the judge thinks of it.
        usage: How many tokens the judge has used.
    """

    graph: AgentGraph
    judge: BaseChatModel
    cases: Sequence[EvalCase]
    version: str
    number: int
    answers: dict[str, SystemAnswer] = field(default_factory=dict, init=False)
    scores: dict[str, AnswerScore] = field(default_factory=dict, init=False)
    usage: list[TokenUsage] = field(default_factory=list, init=False)

    def _case_of(self, metadata: dict[str, Any]) -> EvalCase:
        """Find the question a dataset item was made from.

        Args:
            metadata: Metadata of the item.

        Returns:
            The question.
        """
        return next(case for case in self.cases if case.id == metadata["case_id"])

    async def answer(self, *, item: Any, **_: Any) -> str:
        """Ask the agent the question of a dataset item.

        Args:
            item: The dataset item.
            **_: Whatever else Langfuse passes.

        Returns:
            The answer, or the error the user would get instead of it.
        """
        case = self._case_of(item.metadata)
        answer = await record_answer(
            "agent",
            lambda one: ask_agent(self.graph, one, self.version),
            case,
            self.number,
        )
        self.answers[case.id] = answer
        return answer.text or f"No answer: {answer.error}"

    async def evaluate(self, *, metadata: Any, **_: Any) -> list[Evaluation]:
        """Judge the answer to the question of a dataset item.

        Args:
            metadata: Metadata of the dataset item.
            **_: Whatever else Langfuse passes.

        Returns:
            The scores with the reasons for them; a failed question has no
            faithfulness, since there is nothing to check.
        """
        case = self._case_of(metadata)
        with get_usage_metadata_callback() as used:
            score = await judge_answer(self.judge, case, self.answers[case.id])
        self.usage = add_usage(self.usage, used.usage_metadata)
        self.scores[case.id] = score

        missing = score.correctness.missing_facts
        evaluations = [
            Evaluation(
                name="facts",
                value=coverage(score.correctness),
                comment=f"Missing: {'; '.join(missing)}" if missing else None,
            )
        ]
        if score.faithfulness:
            unsupported = score.faithfulness.unsupported_claims
            evaluations.append(
                Evaluation(
                    name="faithfulness",
                    value=score.faithfulness.score,
                    comment="Unsupported: " + "; ".join(unsupported)
                    if unsupported
                    else None,
                )
            )
        return evaluations

    async def execute(self, dataset: Any, metadata: dict[str, str]) -> str | None:
        """Put all questions of the dataset through the agent and the judge.

        Args:
            dataset: The dataset from Langfuse.
            metadata: What to remember about the run in Langfuse.

        Returns:
            Address of the results in Langfuse.

        Raises:
            RuntimeError: If some questions were not answered or not judged. Langfuse
                only logs that, and the averages would silently leave them out.
        """
        result = await asyncio.to_thread(
            dataset.run_experiment,
            name=f"agent-{self.version}",
            run_name=f"agent-{self.version} run {self.number} ({metadata['commit']})",
            task=_in_this_loop(self.answer),
            evaluators=[_in_this_loop(self.evaluate)],
            max_concurrency=CONCURRENCY,
            metadata={**metadata, "prompt": self.version},
        )
        lost = sorted({case.id for case in self.cases} - self.scores.keys())
        if lost:
            raise RuntimeError(f"No verdict on {len(lost)} questions: {lost}")
        url: str | None = result.experiment_url
        return url
