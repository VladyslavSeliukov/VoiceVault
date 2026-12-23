from prometheus_client import REGISTRY


def metric_value(name: str, **labels: str) -> float:
    """Read a metric the way Prometheus would see it.

    Metrics are global and live for the whole test session, so tests compare the
    value before and after instead of expecting an exact number.

    Args:
        name: Sample name, with its suffix (_total, _count).
        **labels: Labels of the time series.

    Returns:
        The current value, or 0 if the series does not exist yet.
    """
    return REGISTRY.get_sample_value(name, labels) or 0.0
