from typing import Any

import pytest
from taskiq import TaskiqMessage, TaskiqResult

from core.middleware import MetricsMiddleware
from tests.helpers import metric_value


@pytest.mark.parametrize(("is_err", "status"), [(False, "success"), (True, "error")])
def test_finished_task_is_counted_and_measured(is_err: bool, status: str) -> None:
    """Verifies a task adds to its status counter and duration histogram.

    Args:
        is_err: Whether the task raised.
        status: Label the task should be counted under.
    """
    middleware = MetricsMiddleware()
    message = TaskiqMessage(
        task_id="1", task_name="demo", labels={}, args=[], kwargs={}
    )
    result: TaskiqResult[Any] = TaskiqResult(
        is_err=is_err, return_value=None, execution_time=0.0
    )
    total = {"task_name": "demo", "status": status}
    total_before = metric_value("worker_tasks_total", **total)
    runs = "worker_task_duration_seconds_count"
    runs_before = metric_value(runs, task_name="demo")

    middleware.post_execute(middleware.pre_execute(message), result)

    assert metric_value("worker_tasks_total", **total) == total_before + 1
    assert metric_value(runs, task_name="demo") == runs_before + 1
    assert middleware.start_times == {}
