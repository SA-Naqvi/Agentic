"""RQ2b: prefix rescue on failed episodes.

Teacher gives a distribution over the pivotal turn t-hat. Conservative cut:
t_cut = earliest turn with cumulative prob >= q; w_t = 1 for t < t_cut.
Optional correction at t-hat only if hint-conditioned teacher prefers a different action
by margin >= gamma consistently across paraphrased hints.
Successful episodes: w = 1 (compose with redundancy for M-full).
"""
from oattt.credit.base import CreditModule
from oattt.credit.gate import argmax, confidence, consistent_margin, conservative_cut, prefix_weights
from oattt.data.trajectory import TurnWeights


class PrefixRescue(CreditModule):
    name = "prefix_rescue"

    def assign(self, traj, ctx):
        T = len(traj)
        if traj.success or T == 0:
            return TurnWeights({t: 1.0 for t in range(T)}, info={"skipped": True})
        s = self.sub
        p = ctx.teacher.pivot_distribution(traj)
        conf = confidence(p)
        if conf < float(s.get("min_confidence", 0.0)):
            return TurnWeights({t: 0.0 for t in range(T)}, info={"p": p, "gated": True, "conf": conf})
        t_cut = conservative_cut(p, float(s.get("q", 0.3)))
        info = {"p": p, "t_cut": t_cut, "t_hat_argmax": argmax(p), "conf": conf}
        correction = None
        if s.get("correction", False):
            t_hat = argmax(p)
            turn = traj.turns[t_hat]
            hints = ctx.teacher.hints(traj, t_hat, int(s.get("n_hint_paraphrases", 3)))
            per = [ctx.teacher.action_logprobs_with_hint(turn, h) for h in hints]
            target = consistent_margin(per, turn.action, float(s.get("gamma", 0.5)))
            info["hints"], info["correction_target"] = hints, target
            if target is not None:
                correction = {"t": t_hat, "hint": hints[0], "target_action": target}
        return TurnWeights(prefix_weights(T, t_cut), correction=correction, info=info)
