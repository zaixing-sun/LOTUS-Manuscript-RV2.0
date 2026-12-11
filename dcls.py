"""Dual-stage collaborative layer sequencing (DCLS), Section IV-B."""

from lotus_data import PRECISION


def rank_tasks(downloads, layer_rate):
    """Rank waiting tasks by estimated time to download their remaining layers."""
    estimates = {}
    for layer_id, remaining_bytes, waiters in downloads:
        duration = round(float(remaining_bytes) / float(layer_rate(layer_id)), PRECISION)
        for task_id in waiters:
            estimates[task_id] = estimates.get(task_id, 0.0) + duration
    ordered = sorted(estimates, key=estimates.__getitem__)
    return {task_id: rank for rank, task_id in enumerate(ordered, 1)}


def sequence_layers(downloads, task_ranks, cached_at):
    """Sort by best task rank, cached copy, and decreasing dependency count."""

    def priority(layer):
        layer_id, _, waiters = layer
        return (min(task_ranks[task_id] for task_id in waiters), not cached_at[layer_id], -len(waiters))

    downloads.sort(key=priority)
