"""Env interface: reset(task) / step(action) / success()."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Task:
    task_id: str
    task_type: str
    path: str                      # e.g. ALFWorld game.tw-pddl file
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepOut:
    obs: str
    done: bool
    won: bool
    admissible: list[str]
    info: dict[str, Any] = field(default_factory=dict)


class Env(Protocol):
    def reset(self, task: Task) -> StepOut: ...
    def step(self, action: str) -> StepOut: ...
    def success(self) -> bool: ...
    def goal(self) -> str: ...
    def state_key(self) -> str: ...     # method-visible abstract state (RQ1)
    def close(self) -> None: ...
