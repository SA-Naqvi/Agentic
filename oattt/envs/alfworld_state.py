"""Text-only state tracker for ALFWorld, used for anchor-state keys (RQ1).

Built from (action, observation) text only, so it is method-visible (no oracle, no PDDL).
state_key = hash(canonical(location, holding, open containers seen)) + goal type.
"""
from __future__ import annotations

import hashlib
import re

ARRIVE_RE = re.compile(r"you arrive at (?:loc \d+\. )?(?:the )?([a-z]+(?: [a-z]+)*? \d+)", re.I)
PICK_RE = re.compile(r"you pick up the ([a-z]+(?: [a-z]+)*? \d+) from", re.I)
PUT_RE = re.compile(r"you (?:put|move) the ([a-z]+(?: [a-z]+)*? \d+) (?:in|on|to)", re.I)
OPEN_RE = re.compile(r"you open the ([a-z]+(?: [a-z]+)*? \d+)", re.I)
CLOSE_RE = re.compile(r"you close the ([a-z]+(?: [a-z]+)*? \d+)", re.I)
USE_RE = re.compile(r"you turn on the ([a-z]+(?: [a-z]+)*? \d+)", re.I)
STATE_VERB_RE =re.compile(r"you (heat|cool|clean) the ([a-z]+(?: [a-z]+)*? \d+)", re.I)

TASK_TYPES = [
    "pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_two_obj_and_place",
]


def strip_id(name: str) -> str:
    return re.sub(r"\s*\d+$", "", name.strip().lower())


class AlfworldStateTracker:
    def __init__(self, goal_type: str, abstraction: str = "coarse"):
        self.goal_type = goal_type
        self.abstraction = abstraction
        self.location = "start"
        self.holding: list[str] = []
        self.opened: set[str] = set()
        self.modified: set[str] = set()   # "heated:apple" etc. - progress markers

    def _c(self, name: str) -> str:
        return strip_id(name) if self.abstraction == "coarse" else name.strip().lower()

    def update(self, action: str, obs: str) -> None:
        o = obs or ""
        a = (action or "").strip().lower()
        failed = o.strip().lower().startswith("nothing happens")
        if a.startswith("go to ") and not failed:
            self.location = a[len("go to "):].strip()
        elif (m := ARRIVE_RE.search(o)) and not m.group(1).lower().startswith("loc "):
            self.location = m.group(1).lower()
        if m := USE_RE.search(o):
            self.modified.add(f"use:{self._c(m.group(1))}")
        if m := PICK_RE.search(o):
            self.holding.append(m.group(1).lower())
        if m := PUT_RE.search(o):
            obj = m.group(1).lower()
            if obj in self.holding:
                self.holding.remove(obj)
        if m := OPEN_RE.search(o):
            self.opened.add(m.group(1).lower())
        if m := CLOSE_RE.search(o):
            self.opened.discard(m.group(1).lower())
        if m := STATE_VERB_RE.search(o):
            self.modified.add(f"{m.group(1).lower()}:{self._c(m.group(2))}")

    def canonical(self) -> tuple:
        return (
            self.goal_type,
            self._c(self.location),
            tuple(sorted(self._c(h) for h in self.holding)),
            tuple(sorted({self._c(x) for x in self.opened})),
            tuple(sorted(self.modified)),
        )

    def key(self) -> str:
        return hashlib.sha1(repr(self.canonical()).encode()).hexdigest()[:16]
