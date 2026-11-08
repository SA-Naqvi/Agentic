"""B4 diagnostic: HinT-SD-style selector without safety.
Failed episodes: argmax t-hat, train on t < t-hat, and always add a hint-conditioned
correction at t-hat (no margin / consistency gate)."""
from oattt.credit.base import CreditModule
from oattt.credit.gate import argmax, prefix_weights
from oattt.data.trajectory import TurnWeights


class NaiveDropIn(CreditModule):
    name = "naive_dropin"

    def assign(self, traj, ctx):
        T = len(traj)
        if traj.success or T == 0:
            return TurnWeights({t: 1.0 for t in range(T)}, info={"skipped": True})
        p = ctx.teacher.pivot_distribution(traj)
        t_hat = argmax(p)
        turn = traj.turns[t_hat]
        hint = ctx.teacher.hints(traj, t_hat, 1)[0]
        lp = ctx.teacher.action_logprobs_with_hint(turn, hint)
        target = max(lp, key=lp.get)
        return TurnWeights(prefix_weights(T, t_hat),
                           correction={"t": t_hat, "hint": hint, "target_action": target},
                           info={"p": p, "t_hat": t_hat})
