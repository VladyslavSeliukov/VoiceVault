import time
from typing import Any

from aio_pika import DeliveryMode, Message
from taskiq import TaskiqMessage, TaskiqMiddleware, TaskiqResult
from taskiq.exceptions import NoResultError
from taskiq_aio_pika import AioPikaBroker

from core.logger import logger
from core.metrics.definitions import WorkerMetrics

MAX_ERROR_HEADER_LENGTH = 1024


class MetricsMiddleware(TaskiqMiddleware):
    """Taskiq middleware for collecting Prometheus metrics on background tasks.

    Automatically measures execution duration and tracks completion status
    (success or error) for all tasks processed by the broker.
    """

    def __init__(self) -> None:
        """Initialize the middleware and the storage for task start times."""
        super().__init__()
        self.start_times: dict[str, float] = {}

    def pre_execute(self, message: TaskiqMessage) -> TaskiqMessage:
        """Record the start time of the task before execution.

        Args:
            message (TaskiqMessage): The incoming task message.

        Returns:
            TaskiqMessage: The unmodified task message.
        """
        self.start_times[message.task_id] = time.time()
        return message

    def post_execute(self, message: TaskiqMessage, result: TaskiqResult[Any]) -> None:
        """Calculate duration and record metrics after task execution.

        Args:
            message (TaskiqMessage): The processed task message.
            result (TaskiqResult): The execution result containing status and return
                values.
        """
        start_time = self.start_times.pop(message.task_id, time.time())
        duration = time.time() - start_time

        status = "error" if result.is_err else "success"
        task_name = message.task_name

        WorkerMetrics.TASK_DURATION.labels(task_name=task_name).observe(duration)
        WorkerMetrics.TASKS_TOTAL.labels(task_name=task_name, status=status).inc()


class DeadLetterMiddleware(TaskiqMiddleware):
    """Taskiq middleware that routes permanently failed tasks to a dead-letter queue.

    Taskiq acknowledges a message once the task function returns, even when it
    raised, so RabbitMQ never dead-letters application failures on its own. This
    middleware closes that gap: when a task fails and no retry was scheduled
    (retries are exhausted or disabled for the task), it republishes the original
    message to the dead-letter queue with the error details in its headers.

    It must be registered before ``SimpleRetryMiddleware``. Taskiq calls
    ``on_error`` in reverse registration order, so the retry middleware runs first
    and marks a scheduled retry by setting ``result.error`` to ``NoResultError``.
    This middleware relies on that marker to skip failures that will be retried.
    """

    def __init__(self, queue_name: str) -> None:
        """Initialize the middleware with the target dead-letter queue.

        Args:
            queue_name (str): The name of the RabbitMQ dead-letter queue. Messages
                are published to it through the default exchange.
        """
        super().__init__()
        self.queue_name = queue_name

    async def on_error(
        self,
        message: TaskiqMessage,
        result: TaskiqResult[Any],
        exception: BaseException,
    ) -> None:
        """Publish the failed task to the dead-letter queue if it will not be retried.

        Errors raised while publishing are logged and suppressed, so a broker
        outage never masks the original task failure.

        Args:
            message (TaskiqMessage): The message of the failed task.
            result (TaskiqResult[Any]): The execution result of the failed task.
            exception (BaseException): The exception raised by the task.
        """
        if isinstance(result.error, NoResultError):
            return

        broker = self.broker
        if not isinstance(broker, AioPikaBroker) or broker.write_channel is None:
            logger.error(
                f"[dlq] Cannot dead-letter task '{message.task_name}': "
                "broker is not a started AioPikaBroker."
            )
            return

        dead_message = Message(
            body=broker.formatter.dumps(message).message,
            headers={
                "task_id": message.task_id,
                "task_name": message.task_name,
                **message.labels,
                "x-exception-type": type(exception).__name__,
                "x-exception-message": str(exception)[:MAX_ERROR_HEADER_LENGTH],
            },
            delivery_mode=DeliveryMode.PERSISTENT,
        )

        try:
            await broker.write_channel.default_exchange.publish(
                dead_message, routing_key=self.queue_name
            )
        except Exception:
            logger.exception(
                f"[dlq] Failed to dead-letter task '{message.task_name}' "
                f"(task_id={message.task_id})."
            )
            return

        WorkerMetrics.TASKS_DEAD_LETTERED.labels(task_name=message.task_name).inc()
        logger.warning(
            f"[dlq] Task '{message.task_name}' (task_id={message.task_id}) moved to "
            f"'{self.queue_name}' after {type(exception).__name__}."
        )
