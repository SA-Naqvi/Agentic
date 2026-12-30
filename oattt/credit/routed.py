"""Outcome-routed credit composition (`routed`).

Resolves the multiplicative Chain bug noted in configs/method/mfull.yaml:
StreamAnchor falls back to w_t = v = 0 on unanchored failed-episode steps, which
previously wiped out PrefixRescue / ExecPivot weights when chained multiplicatively.

`RoutedCredit` routes by terminal reward v in {0, 1}:
  - Success (v = 1): multiplies `success_modules` (e.g. [stream_anchor, exec_redundancy, invalid_filter])
  - Failure (v = 0): multiplies `failure_modules` (e.g. [exec_pivot, exec_redundancy, invalid_filter])
    and optionally modulates active prefix turns with `stream_anchor` advantages when an anchor
    cluster hit exists (falling back to 1.0 instead of 0.0 on unanchored rescued prefix steps).
"""
from __future__ import annotations

from oattt.credit.base import CreditModule
from oattt.data.trajectory import TurnWeights


class RoutedCredit(CreditModule):
    name = "routed"

    def __init__(self, cfg: dict, sub: dict | None, reg: dict[str, type[CreditModule]]):
        super().__init__(cfg, sub)
        c = cfg["credit"]
        s = self.sub
        succ_names = s.get("success_modules", ["stream_anchor", "exec_redundancy", "invalid_filter"])
        fail_names = s.get("failure_modules", ["exec_pivot", "exec_redundancy", "invalid_filter"])
        self.anchor_on_failure = bool(s.get("anchor_on_failure", True))

        # Share stateful modules (especially stream_anchor's cross-task buffer) across branches
        shared: dict[str, CreditModule] = {}
        for name in list(succ_names) + list(fail_names):
            if name not in shared:
                shared[name] = reg[name](cfg, c.get(name, s.get(name, {})))
        self.shared = shared
        self.succ_mods = [shared[n] for n in succ_names]
        self.fail_mods = [shared[n] for n in fail_names]

    def assign(self, traj, ctx):
        T = len(traj)
        w = [1.0] * T
        correction = None
        info: dict = {"branch": "success" if traj.success else "failure"}

        active_mods = self.succ_mods if traj.success else self.fail_mods
        for m in active_mods:
            tw = m.assign(traj, ctx)
            w = [a * b for a, b in zip(w, tw.as_list(T))]
            correction = correction or tw.correction
            info[m.name] = tw.info

        # On failed episodes, do NOT pollute StreamAnchor's return buffer with post-pivot
        # terminal R_t = 0 on valid prefix states (which would penalize high-value states).
        # Instead, apply 1-step bootstrapped TD progress weighting (gamma * V_hat(s_{t+1}) - V_hat(s_t),
        # bounded to [0, 1]) on rescued prefix turns, and record terminal 0 only on failing states.
        anchor = self.shared.get("stream_anchor")
        if not traj.success and anchor is not None and anchor not in self.fail_mods:
            if self.anchor_on_failure and hasattr(anchor, "potential_weights"):
                w, pot_info = anchor.potential_weights(traj, w)
                info["stream_anchor_potential"] = pot_info
            # Record failure return (0.0) ONLY on post-pivot states (t >= raw_t_cut),
            # never on valid pre-pivot states or pre-pivot masked empty-container detours!
            piv_info = info.get("exec_pivot") or info.get("prefix_rescue") or {}
            fail_start = piv_info.get("raw_t_cut", piv_info.get("t_cut", 0))
            seen_fail_keys: set[str | None] = set()
            for idx in range(max(0, int(fail_start)), T):
                k = traj.turns[idx].state_key
                if k not in seen_fail_keys:
                    seen_fail_keys.add(k)
                    anchor.buffer[k].append((0.0, traj.task_id))

        return TurnWeights(weights=dict(enumerate(w)), correction=correction, info=info)
