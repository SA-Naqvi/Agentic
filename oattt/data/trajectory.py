"""Trajectory dataclasses.

Each Turn stores the exact chat messages the policy saw and the raw completion it produced.
Training re-tokenizes (prompt, completion) with the same chat template, so the completion
is the turn's token span by construction (no fragile offset bookkeeping).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Turn:
    t: int
    obs: str                       # observation the agent saw before acting (s_t)
    messages: list[dict]           # chat messages given to the policy at this turn
    completion: str                # raw model output (Thought + Action), thinking stripped
    action: str                    # parsed action sent to the env
    valid: bool                    # action was in the admissible set
    admissible: list[str] = field(default_factory=list)
    next_obs: str = ""
    n_tokens: Optional[int] = None # completion token count, if known
    state_key: Optional[str] = None  # filled by the env's state tracker (method-visible)
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    task_id: str
    task_type: str
    goal: str
    turns: list[Turn] = field(default_factory=list)
    success: int = 0               # v in {0,1}
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.turns)

    @property
    def n_invalid(self) -> int:
        return sum(1 for t in self.turns if not t.valid)

    def to_dict(self, include_messages: bool = False) -> dict:
        d = {
            "task_id": self.task_id, "task_type": self.task_type, "goal": self.goal,
            "success": self.success, "steps": len(self.turns), "n_invalid": self.n_invalid,
            "meta": self.meta,
            "turns": [
                {k: v for k, v in t.__dict__.items() if include_messages or k != "messages"}
                for t in self.turns
            ],
        }
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        turns = [Turn(**{**{"messages": []}, **t}) for t in d["turns"]]
        return cls(task_id=d["task_id"], task_type=d["task_type"], goal=d["goal"],
                   turns=turns, success=d["success"], meta=d.get("meta", {}))


@dataclass
class TurnWeights:
    """w_t in [0,1] per turn, plus an optional correction (t*, hint_text, target_action)."""
    weights: dict[int, float]
    correction: Optional[dict] = None
    info: dict[str, Any] = field(default_factory=dict)   # diagnostics for logging

    def total(self) -> float:
        return float(sum(self.weights.values()))

    def as_list(self, T: int) -> list[float]:
        return [float(self.weights.get(t, 0.0)) for t in range(T)]
