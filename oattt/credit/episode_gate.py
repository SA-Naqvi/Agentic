"""Baseline: w_t = v (filtered behaviour cloning)."""
from oattt.credit.base import CreditModule
from oattt.data.trajectory import TurnWeights


class EpisodeGate(CreditModule):
    name = "episode_gate"

    def assign(self, traj, ctx):
        v = float(traj.success)
        return TurnWeights({t: v for t in range(len(traj))}, info={"v": v})
