"""CreditModule interface. Every method = a CreditModule + a loss config (design rule §3).

Modules see only the trajectory and method-visible context (teacher, stream state).
They must never import oattt.oracle (tests/test_leakage.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from oattt.data.trajectory import Trajectory, TurnWeights


@dataclass
class CreditContext:
    cfg: dict
    teacher: Any = None             # SelfTeacher
    task_index: int = 0
    stream_state: dict = field(default_factory=dict)


class CreditModule:
    name = "base"

    def __init__(self, cfg: dict, sub: Optional[dict] = None):
        self.cfg = cfg
        self.sub = sub or {}

    def assign(self, traj: Trajectory, ctx: CreditContext) -> TurnWeights:
        raise NotImplementedError


class Chain(CreditModule):
    """Multiplicative composition: w_t = prod_m w_t^(m). First correction found wins."""
    name = "chain"

    def __init__(self, cfg, modules: list[CreditModule]):
        super().__init__(cfg)
        self.modules = modules

    def assign(self, traj, ctx):
        T = len(traj)
        w = [1.0] * T
        correction, info = None, {}
        for m in self.modules:
            tw = m.assign(traj, ctx)
            w = [a * b for a, b in zip(w, tw.as_list(T))]
            correction = correction or tw.correction
            info[m.name] = tw.info
        return TurnWeights(weights=dict(enumerate(w)), correction=correction, info=info)


def _registry():
    from oattt.credit.episode_gate import EpisodeGate
    from oattt.credit.episode_reinforce import EpisodeReinforce
    from oattt.credit.exec_credit import ExecPivot, ExecRedundancy
    from oattt.credit.invalid_filter import InvalidFilter
    from oattt.credit.naive_dropin import NaiveDropIn
    from oattt.credit.prefix_rescue import PrefixRescue
    from oattt.credit.redundancy import Redundancy
    from oattt.credit.stream_anchor import StreamAnchor
    return {c.name: c for c in [EpisodeGate, EpisodeReinforce, InvalidFilter, Redundancy,
                                StreamAnchor, PrefixRescue, NaiveDropIn, ExecRedundancy, ExecPivot]}


def make_credit(cfg: dict) -> CreditModule:
    c = cfg["credit"]
    reg = _registry()
    if c["name"] == "chain":
        return Chain(cfg, [reg[n](cfg, c.get(n, {})) for n in c["modules"]])
    if c["name"] == "routed":
        from oattt.credit.routed import RoutedCredit
        return RoutedCredit(cfg, c.get("routed", c), reg)
    return reg[c["name"]](cfg, c.get(c["name"], {}))
