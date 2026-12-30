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
        self.dedup_episode = bool(s.get("dedup_episode", False))
        self.buffer: dict[str, list[tuple[float, str]]] = defaultdict(list)

    def state_value(self, key: str | None) -> tuple[float | None, int]:
        """Historical mean return V_hat(key) and cluster count across unique tasks."""
        if key is None or key not in self.buffer:
            return None, 0
        entries = self.buffer[key]
        n_tasks = len({tid for _, tid in entries})
        if len(entries) < self.m or (self.cross and n_tasks < 2):
            return None, len(entries)
        vals = [e[0] for e in entries]
        return sum(vals) / len(vals), len(entries)

    def potential_weights(self, traj, active_mask: list[float]) -> tuple[list[float], dict]:
        """1-step bootstrapped TD progress weighting (motivated by PBRS) for rescued prefixes:
        Uses td_adv = gamma * V_hat(s_{t+1}) - V_hat(s_t) instead of plugging corrupted terminal
        return R_t = 0 into R_t - V_hat(s_t), and does NOT pollute buffer with post-pivot 0s.
        Note: Not static-MDP policy-invariant (Ng et al., 1999) because V_hat updates online and
        weights truncated NLL; outputs strictly non-negative bounded weights in [0, 1]."""
        T = len(traj)
        out = list(active_mask)
        shaped_adv = {}
        hits = 0
        for idx, turn in enumerate(traj.turns):
            if out[idx] <= 0:
                continue
            next_key = traj.turns[idx + 1].state_key if idx + 1 < T else None
            v_cur, _ = self.state_value(turn.state_key)
            v_nxt, _ = self.state_value(next_key)
            if v_cur is not None and v_nxt is not None:
                td_adv = self.gamma * v_nxt - v_cur
                shaped_adv[turn.t] = td_adv
                # Strictly non-negative weight in [0, 1] (never negative unlikelihood on rescued prefixes)
                w_td = 0.0 if (self.clip_negative and td_adv <= 0) else sigmoid(td_adv / self.tau)
                out[idx] = max(0.0, out[idx] * w_td)
                hits += 1
        return out, {"td_progress_hits": hits, "td_advantages": shaped_adv, "buffer_keys": len(self.buffer)}

    def assign(self, traj, ctx):
        T, v = len(traj), float(traj.success)
        R = discounted_returns(T, v, self.gamma)
        if self.dedup_episode:
            # First-visit Monte Carlo per (task_id, state_key) so within-episode loops
            # cannot artificially inflate cluster size >= m or bias mean/std.
            seen_keys: set[str | None] = set()
            for turn, r in zip(traj.turns, R):
                if turn.state_key not in seen_keys:
                    seen_keys.add(turn.state_key)
                    self.buffer[turn.state_key].append((r, traj.task_id))
        else:
            for turn, r in zip(traj.turns, R):      # legacy GiGPO-style all-visit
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
