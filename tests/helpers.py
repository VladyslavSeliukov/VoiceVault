from prometheus_client import REGISTRY

from modules.obsidian.schemas import NoteMeta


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


def raw_filename(meta: NoteMeta) -> str:
    """Take the raw transcript's filename out of a note's 'source' link.

    Args:
        meta: Metadata of a processed note.

    Returns:
        The filename without the Obsidian link brackets.
    """
    assert meta.source is not None, "the note has no source link"
    return meta.source.removeprefix("[[").removesuffix("]]")
