from typing import Any

from taskiq import TaskiqMessage, TaskiqResult
from taskiq.exceptions import NoResultError
from taskiq.receiver import Receiver
from taskiq_aio_pika import AioPikaBroker

from core.middleware import MAX_ERROR_HEADER_LENGTH, DeadLetterMiddleware

DLQ_NAME = "test.dead_letter"


def _make_message() -> TaskiqMessage:
    return TaskiqMessage(
        task_id="task-123",
        task_name="llm_pipeline",
        labels={"max_retries": 3, "retry_on_error": True, "_retries": 3},
        args=[],
        kwargs={"user_id": 42},
    )


def _make_result(error: BaseException | None) -> TaskiqResult[Any]:
    return TaskiqResult(is_err=True, return_value=None, execution_time=0.1, error=error)


def _make_broker(mocker: Any) -> Any:
    broker: Any = mocker.Mock(spec=AioPikaBroker)
    broker.formatter = mocker.Mock()
    broker.formatter.dumps.return_value.message = b"serialized-task"
    broker.write_channel = mocker.Mock()
    broker.write_channel.default_exchange.publish = mocker.AsyncMock()
    return broker


def _make_middleware(broker: Any) -> DeadLetterMiddleware:
    middleware = DeadLetterMiddleware(queue_name=DLQ_NAME)
    middleware.set_broker(broker)
    return middleware


class TestDeadLetterMiddleware:
    """Test routing of permanently failed tasks to the dead-letter queue."""

    async def test_publishes_final_failure_to_dead_letter_queue(
        self, mocker: Any
    ) -> None:
        """Verify a failure without a scheduled retry is published to the DLQ."""
        broker = _make_broker(mocker)
        middleware = _make_middleware(broker)
        error = TimeoutError("LLM timed out")

        await middleware.on_error(_make_message(), _make_result(error), error)

        publish = broker.write_channel.default_exchange.publish
        publish.assert_awaited_once()
        dead_message = publish.await_args.args[0]
        assert publish.await_args.kwargs == {"routing_key": DLQ_NAME}
        assert dead_message.body == b"serialized-task"
        assert dead_message.headers["task_id"] == "task-123"
        assert dead_message.headers["task_name"] == "llm_pipeline"
        assert dead_message.headers["_retries"] == 3
        assert dead_message.headers["x-exception-type"] == "TimeoutError"
        assert dead_message.headers["x-exception-message"] == "LLM timed out"

    async def test_skips_failure_with_scheduled_retry(self, mocker: Any) -> None:
        """Verify failures marked for retry by SimpleRetryMiddleware are skipped."""
        broker = _make_broker(mocker)
        middleware = _make_middleware(broker)

        await middleware.on_error(
            _make_message(), _make_result(NoResultError()), ValueError("boom")
        )

        broker.write_channel.default_exchange.publish.assert_not_awaited()

    async def test_truncates_long_exception_message(self, mocker: Any) -> None:
        """Verify oversized exception text is truncated in the message headers."""
        broker = _make_broker(mocker)
        middleware = _make_middleware(broker)
        error = RuntimeError("x" * (MAX_ERROR_HEADER_LENGTH * 2))

        await middleware.on_error(_make_message(), _make_result(error), error)

        dead_message = broker.write_channel.default_exchange.publish.await_args.args[0]
        header = dead_message.headers["x-exception-message"]
        assert len(header) == MAX_ERROR_HEADER_LENGTH

    async def test_skips_unsupported_broker(self, mocker: Any) -> None:
        """Verify a non-AioPika broker is logged and ignored instead of crashing."""
        middleware = _make_middleware(mocker.Mock())
        error = ValueError("boom")

        await middleware.on_error(_make_message(), _make_result(error), error)

    async def test_skips_broker_without_write_channel(self, mocker: Any) -> None:
        """Verify an unstarted broker is logged and ignored instead of crashing."""
        broker = _make_broker(mocker)
        broker.write_channel = None
        middleware = _make_middleware(broker)
        error = ValueError("boom")

        await middleware.on_error(_make_message(), _make_result(error), error)

        broker.formatter.dumps.assert_not_called()

    async def test_suppresses_publish_error(self, mocker: Any) -> None:
        """Verify a broker outage while dead-lettering does not raise."""
        broker = _make_broker(mocker)
        broker.write_channel.default_exchange.publish.side_effect = ConnectionError(
            "RabbitMQ is down"
        )
        middleware = _make_middleware(broker)
        error = ValueError("boom")

        await middleware.on_error(_make_message(), _make_result(error), error)

        broker.write_channel.default_exchange.publish.assert_awaited_once()


async def _failing_task() -> None:
    raise TimeoutError("LLM timed out")


async def _run_failing_task(mocker: Any, monkeypatch: Any, retries_done: int) -> Any:
    """Run a failing task through the real Taskiq receiver and app middlewares.

    Returns:
        Any: A namespace with the mocked retry ``kick`` and DLQ ``publish``.
    """
    from core.broker import broker

    kick = mocker.AsyncMock()
    monkeypatch.setattr(broker, "kick", kick)
    channel: Any = mocker.Mock()
    channel.default_exchange.publish = mocker.AsyncMock()
    monkeypatch.setattr(broker, "write_channel", channel)

    message = TaskiqMessage(
        task_id="task-123",
        task_name="llm_pipeline",
        labels={"max_retries": 3, "retry_on_error": True, "_retries": retries_done},
        args=[],
        kwargs={},
    )
    await Receiver(broker, run_startup=False).run_task(_failing_task, message)

    return mocker.Mock(kick=kick, publish=channel.default_exchange.publish)


class TestBrokerDeadLetterWiring:
    """Test that the application broker is wired for dead-lettering."""

    async def test_retryable_failure_is_retried_not_dead_lettered(
        self, mocker: Any, monkeypatch: Any
    ) -> None:
        """Verify a failure with attempts left is re-kicked and kept out of the DLQ."""
        calls = await _run_failing_task(mocker, monkeypatch, retries_done=0)

        calls.kick.assert_awaited_once()
        calls.publish.assert_not_awaited()

    async def test_final_failure_is_dead_lettered_not_retried(
        self, mocker: Any, monkeypatch: Any
    ) -> None:
        """Verify the last failed attempt goes to the DLQ instead of another retry."""
        calls = await _run_failing_task(mocker, monkeypatch, retries_done=2)

        calls.kick.assert_not_awaited()
        calls.publish.assert_awaited_once()
        assert calls.publish.await_args.kwargs == {"routing_key": "taskiq.dead_letter"}

    def test_task_queue_has_delivery_limit(self) -> None:
        """Verify the task queue arguments reach the broker configuration."""
        from core.broker import DEAD_LETTER_QUEUE, MAX_DELIVERY_ATTEMPTS, TASK_QUEUE

        assert TASK_QUEUE.arguments["x-delivery-limit"] == MAX_DELIVERY_ATTEMPTS
        assert DEAD_LETTER_QUEUE.name == "taskiq.dead_letter"

    def test_voice_tasks_enable_retries(self) -> None:
        """Verify voice tasks opt in to SimpleRetryMiddleware retries."""
        from modules.voice.tasks import process_llm_note_task, process_voice_task

        for task in (process_voice_task, process_llm_note_task):
            assert task.labels["retry_on_error"] is True
            assert task.labels["max_retries"] == 3
