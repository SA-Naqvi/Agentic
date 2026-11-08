"""Drop invalid-action turns (w_t = 0 when the action was not admissible)."""
from oattt.credit.base import CreditModule
from oattt.data.trajectory import TurnWeights


class InvalidFilter(CreditModule):
    name = "invalid_filter"

    def assign(self, traj, ctx):
        w = {t.t: 1.0 if t.valid else 0.0 for t in traj.turns}
        return TurnWeights(w, info={"n_invalid": traj.n_invalid})
