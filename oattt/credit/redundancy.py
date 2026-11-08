"""RQ2a: hindsight information-use. On successful episodes w_t = P(yes: used later).
On failed episodes this module is a no-op (w=1) so it composes with other modules."""
from oattt.credit.base import CreditModule
from oattt.data.trajectory import TurnWeights


class Redundancy(CreditModule):
    name = "redundancy"

    def assign(self, traj, ctx):
        T = len(traj)
        if not traj.success or T == 0:
            return TurnWeights({t: 1.0 for t in range(T)}, info={"skipped": True})
        floor = float(self.sub.get("floor", 0.0))
        p = ctx.teacher.redundancy_probs(traj)
        w = {t: max(floor, p[t]) for t in range(T)}
        return TurnWeights(w, info={"p_yes": p})
