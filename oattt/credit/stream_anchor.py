"""RQ1: cross-task anchor-state groups -> step advantages (extends GiGPO to a G=1 stream).

Buffer: key -> list of (discounted return R_t, task_id), accumulated across the stream.
A_t = (R_t - mean_key) / (std_key + eps) when the key has >= m entries (and, optionally,
at least one from another task); else fall back to the episode weight v.
w_t = sigmoid(A_t / tau).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from oattt.credit.base import CreditModule
from oattt.data.trajectory import TurnWeights


def discounted_returns(T: int, v: float, gamma: float) -> list[float]:
    return [v * gamma ** (T - 1 - t) for t in range(T)]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


class StreamAnchor(CreditModule):
    name = "stream_anchor"

    def __init__(self, cfg, sub=None):
        super().__init__(cfg, sub)
        s = self.sub
        self.m = int(s.get("m", 3))
        self.tau = float(s.get("tau", 1.0))
        self.gamma = float(s.get("gamma", 0.95))
        self.eps = float(s.get("eps", 1e-6))
        self.cross = bool(s.get("require_cross_task", True))
        self.clip_negative = bool(s.get("clip_negative", False))
        self.buffer: dict[str, list[tuple[float, str]]] = defaultdict(list)

    def assign(self, traj, ctx):
        T, v = len(traj), float(traj.success)
        R = discounted_returns(T, v, self.gamma)
        for turn, r in zip(traj.turns, R):          # add current episode first (GiGPO-style)
            self.buffer[turn.state_key].append((r, traj.task_id))
        w, adv, hits = {}, {}, 0
        for turn, r in zip(traj.turns, R):
            entries = self.buffer[turn.state_key]
            other = any(tid != traj.task_id for _, tid in entries)
            if len(entries) >= self.m and (other or not self.cross):
                vals = [e[0] for e in entries]
                mu = sum(vals) / len(vals)
                sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))
                a = (r - mu) / (sd + self.eps)
                adv[turn.t] = a
                w[turn.t] = 0.0 if (self.clip_negative and a <= 0) else sigmoid(a / self.tau)
                hits += 1
            else:
                w[turn.t] = v
        return TurnWeights(w, info={"hit_rate": hits / T if T else 0.0, "hits": hits,
                                    "advantages": adv, "buffer_keys": len(self.buffer)})


def anchor_hit_rate(key_streams: list[list[str]], m: int = 3) -> float:
    """Pilot metric 4: share of turns whose state key occurs >= m times across the stream."""
    cnt = Counter(k for ks in key_streams for k in ks)
    n = sum(len(ks) for ks in key_streams)
    return sum(1 for ks in key_streams for k in ks if cnt[k] >= m) / n if n else 0.0
