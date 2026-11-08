"""Confidence gating and conservative truncation (pure functions, unit-tested)."""
from __future__ import annotations

import math
from typing import Optional


def normalize(p: list[float]) -> list[float]:
    s = sum(p)
    return [x / s for x in p] if s > 0 else [1.0 / len(p)] * len(p)


def conservative_cut(p: list[float], q: float) -> int:
    """t_cut = earliest turn whose cumulative probability >= q (not the argmax).
    Training uses turns t < t_cut only."""
    p = normalize(p)
    c = 0.0
    for t, x in enumerate(p):
        c += x
        if c >= q - 1e-12:
            return t
    return len(p) - 1


def argmax(p: list[float]) -> int:
    return max(range(len(p)), key=lambda i: p[i])


def confidence(p: list[float]) -> float:
    return max(normalize(p)) if p else 0.0


def entropy(p: list[float]) -> float:
    return -sum(x * math.log(x) for x in normalize(p) if x > 0)


def prefix_weights(T: int, t_cut: int) -> dict[int, float]:
    return {t: 1.0 if t < t_cut else 0.0 for t in range(T)}


def consistent_margin(per_hint: list[dict[str, float]], taken: str, gamma: float) -> Optional[str]:
    """Correction target only if every hint-conditioned teacher prefers the same alternative
    action over the taken one by a log-prob margin >= gamma. Else None."""
    picks = []
    for lp in per_hint:
        best = max(lp, key=lp.get)
        if best == taken or lp[best] - lp.get(taken, -math.inf) < gamma:
            return None
        picks.append(best)
    return picks[0] if picks and all(p == picks[0] for p in picks) else None
