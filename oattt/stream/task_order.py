"""Seeded stream orders, fixed probe set, held-out split."""
from __future__ import annotations

import random


def make_stream(tasks: list, n: int, order_seed: int) -> list:
    """Deterministic subset+order. The subset is fixed by sorting on task_id with seed 0, so
    different orders (order_seed) permute the SAME N tasks - orders are comparable."""
    pool = sorted(tasks, key=lambda t: t.task_id)
    random.Random(0).shuffle(pool)
    subset = pool[:n]
    order = list(subset)
    random.Random(1000 + order_seed).shuffle(order)
    return order


def probe_set(stream: list, size: int) -> list:
    """Fixed probe set = the first `size` tasks of the stream (forgetting re-evals)."""
    return stream[:size]
