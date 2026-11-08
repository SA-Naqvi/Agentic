"""Oracle cost-to-go for ALFWorld - EVALUATION ONLY.

C(s_t) = number of expert steps needed to win from the state reached after replaying the
agent's first t actions in a fresh env. Replay is deterministic in TextWorld, so this works
whether or not the expert can be queried mid-episode (plan §4, verify in Phase 0).

    progress: dC = -1     detour: dC >= 0
    true t*: first step with dC >= jump, or goal unreachable within the remaining budget.
"""
from __future__ import annotations

import math
from typing import Optional

INF = math.inf


def _scalar(x):
    return x[0] if isinstance(x, (list, tuple)) and len(x) == 1 and not isinstance(x[0], str) else x


def _plan(infos) -> list[str]:
    p = infos.get("extra.expert_plan")
    if p is None:
        return []
    if isinstance(p, (list, tuple)) and p and isinstance(p[0], (list, tuple)):
        p = p[0]                      # batched shape [[...]]
    return list(p) if isinstance(p, (list, tuple)) else [p]


class AlfworldOracle:
    def __init__(self, cfg: dict):
        o = cfg.get("oracle", {})
        self.expert_type = cfg["env"].get("expert_type", "handcoded")
        self.mode = o.get("mode", "replay")
        self.max_expert = int(o.get("max_expert_steps", 60))
        self.jump = int(o.get("tstar_jump", 2))
        self.budget = int(cfg["agent"]["max_steps"])

    def _env(self, gamefile):
        from oattt.envs.alfworld_env import make_tw_env
        return make_tw_env(gamefile, with_expert=True, expert_type=self.expert_type)

    def _cost_from_current(self, env, infos) -> float:
        if bool(_scalar(infos.get("won", False))):
            return 0
        if self.mode == "plan_length":
            plan = _plan(infos)
            return len(plan) if plan else INF
        for k in range(self.max_expert):
            plan = _plan(infos)
            if not plan:
                return INF
            _, _, done, infos = env.step(plan[0])
            if bool(_scalar(infos.get("won", False))):
                return k + 1
            if bool(_scalar(done)):
                return INF
        return INF

    def cost_to_go_sequence(self, gamefile: str, actions: list[str]) -> list[float]:
        """[C(s_0), ..., C(s_T)] for a trajectory with T actions. O(T^2) env steps."""
        env = self._env(gamefile)
        costs = []
        try:
            for t in range(len(actions) + 1):
                _, infos = env.reset()
                won = False
                for a in actions[:t]:
                    _, _, _, infos = env.step(a)
                    won = bool(_scalar(infos.get("won", False)))
                    if won:
                        break
                costs.append(0 if won else self._cost_from_current(env, infos))
        finally:
            env.close()
        return costs

    def annotate(self, traj) -> dict:
        actions = [t.action for t in traj.turns]
        C = self.cost_to_go_sequence(traj.meta.get("gamefile") or traj.meta["task_path"], actions)
        return summarize_costs(C, self.jump, self.budget, traj.success)


# --------------------------------------------------------------- pure functions (unit-tested)
def deltas(C: list[float]) -> list[float]:
    out = []
    for a, b in zip(C[:-1], C[1:]):
        out.append(math.nan if (a == INF and b == INF) else b - a)
    return out


def redundant_turns(C: list[float]) -> list[bool]:
    """Turn t is redundant iff it did not decrease cost-to-go (dC >= 0)."""
    return [not (d < 0) for d in deltas(C)]


def true_tstar(C: list[float], jump: int = 2, budget: Optional[int] = None) -> Optional[int]:
    """First turn t whose action makes dC >= jump, or after which the goal is unreachable
    within the remaining step budget. None if no such turn."""
    for t, d in enumerate(deltas(C)):
        nxt = C[t + 1]
        unreachable = nxt == INF or (budget is not None and nxt > budget - (t + 1))
        if unreachable and C[t] != INF and not (budget is not None and C[t] > budget - t):
            return t
        if not math.isnan(d) and d != INF and d >= jump:
            return t
    return None


def summarize_costs(C, jump, budget, success) -> dict:
    d = deltas(C)
    return {
        "C": [None if c == INF else c for c in C],
        "dC": [None if (math.isnan(x) or abs(x) == INF) else x for x in d],
        "redundant": redundant_turns(C),
        "tstar": None if success else true_tstar(C, jump, budget),
    }
