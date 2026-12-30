"""B2b: Online Trajectory-Level REINFORCE with running-mean scalar return baseline.

Tests whether simple outcome-level policy gradient (without step-level credit or prefix
cut) suffices under G=1. Every step in trajectory i receives uniform signed advantage:
    w_t = v_i - b_i
where b_i is the running mean of prior episode outcomes (initialized to 0.5).
Successful episodes receive positive weight (1 - b_i > 0); failed episodes receive
uniform negative weight (-b_i < 0) across ALL turns (including valid early steps).
"""
from __future__ import annotations

from oattt.credit.base import CreditModule
from oattt.data.trajectory import TurnWeights


class EpisodeReinforce(CreditModule):
    name = "episode_reinforce"

    def __init__(self, cfg, sub=None):
        super().__init__(cfg, sub)
        self.init_baseline = float(self.sub.get("init_baseline", 0.5))
        self.ema_alpha = float(self.sub.get("ema_alpha", 0.1))
        self.neg_scale = float(self.sub.get("neg_scale", 0.5))
        self.baseline = self.init_baseline
        self.n_seen = 0

    def assign(self, traj, ctx):
        T = len(traj)
        v = float(traj.success)
        adv = v - self.baseline
        weight = adv if adv >= 0 else self.neg_scale * adv
        # Update running baseline AFTER computing unbiased advantage for current episode
        if self.n_seen == 0:
            self.baseline = (1.0 - self.ema_alpha) * self.init_baseline + self.ema_alpha * v
        else:
            self.baseline = (1.0 - self.ema_alpha) * self.baseline + self.ema_alpha * v
        self.n_seen += 1
        return TurnWeights(
            {t: weight for t in range(T)},
            info={"v": v, "baseline_after": round(self.baseline, 4), "advantage": round(adv, 4)},
        )
