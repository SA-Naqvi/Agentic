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

    def fine_canonical(self) -> tuple:
        return (
            self.goal_type,
            self.location.strip().lower(),
            tuple(sorted(h.strip().lower() for h in self.holding)),
            tuple(sorted(x.strip().lower() for x in self.opened)),
            tuple(sorted(self.modified)),
        )

    def fine_key(self) -> str:
        return hashlib.sha1(repr(self.fine_canonical()).encode()).hexdigest()[:16]


# Universal execution-signal extractor for ALFWorld turns (keeps oattt/credit/ domain-agnostic)
_NOOP_PHRASES = ("nothing happens", "you can't", "you cannot", "not open", "already open", "already closed")
_EMPTY_PHRASES = ("in it, you see nothing", "on it, you see nothing", "is empty")
_RECEP_ACT_RE = re.compile(r"^(go to|open|close)\s+([a-z]+(?:\s+[a-z]+)*\s+\d+)\s*$", re.I)
_MANIP_ACT_RE = re.compile(r"^(?:take|put|move|clean|heat|cool|use|examine|slice|toggle)\s+(.+)$", re.I)
_ENTITY_ID_RE = re.compile(r"\b([a-z]+(?:\s+[a-z]+)*\s+\d+)\b", re.I)


_GOAL_STOPWORDS = {
    "a", "an", "the", "some", "two", "put", "place", "move", "in", "on", "to", "into",
    "onto", "and", "it", "them", "with", "under", "clean", "cleaned", "hot", "heat",
    "heated", "cool", "cooled", "cold", "examine", "look", "at", "find", "take", "from",
}


def goal_keywords(goal: str) -> set[str]:
    """Extract target object/receptacle base nouns from an ALFWorld goal string."""
    words = re.findall(r"[a-z]+", (goal or "").lower())
    return {w for w in words if w not in _GOAL_STOPWORDS and len(w) > 1}


_PREP_SPLIT_RE = re.compile(
    r"\b(?:take|put|move|clean|heat|cool|use|examine|slice|toggle|from|to|in/on|into|onto|in|on|with)\b",
    re.I,
)


def _extract_entities(act_norm: str) -> list[str]:
    out = []
    for chunk in _PREP_SPLIT_RE.split(act_norm):
        for m in _ENTITY_ID_RE.finditer(chunk.strip()):
            out.append(m.group(1).lower())
    return out


def _strip_num(entity: str) -> str:
    return re.sub(r"\s*\d+$", "", (entity or "").strip().lower())


def extract_alfworld_turn_signals(action: str, obs: str, next_obs: str, valid: bool,
                                  goal: str = "") -> dict:
    """Domain parser mapping an ALFWorld step into two-tier execution signals consumed by
    `oattt/credit/exec_credit.py`:
      - Tier (a) universal signals: `exec_noop`, `is_inspect`
      - Tier (b) structured milestone hooks: `subgoal_achieved` (strictly goal-object verified!),
        `wrong_object_manip` (picked up / modified a non-goal distractor), `empty_container`.
    """
    act_norm = re.sub(r"\s+", " ", (action or "").strip().lower())
    obs_norm = re.sub(r"\s+", " ", (obs or "").strip().lower())
    nobs_norm = re.sub(r"\s+", " ", (next_obs or "").strip().lower())

    exec_noop = (not valid) or any(p in nobs_norm for p in _NOOP_PHRASES) or (bool(obs_norm) and obs_norm == nobs_norm)
    is_inspect = any(act_norm == p or act_norm.startswith(p + " ") for p in ("look", "examine", "inventory"))

    nav_verb, nav_target = None, None
    m_rec = _RECEP_ACT_RE.match(act_norm)
    if m_rec:
        nav_verb, nav_target = m_rec.group(1).lower(), m_rec.group(2).lower()

    is_manip = bool(_MANIP_ACT_RE.match(act_norm)) and not exec_noop
    manip_entities = _extract_entities(act_norm) if is_manip else []
    empty_container = (nav_verb == "open") and any(p in nobs_norm for p in _EMPTY_PHRASES)

    # Strict goal-alignment check on object manipulation (prevents rescuing `take spoon 1` when goal is `plate`)
    g_kw = goal_keywords(goal)
    wrong_object_manip = False
    goal_aligned_manip = True
    if is_manip and g_kw and manip_entities:
        # First entity in take/clean/heat/cool/put/move is the manipulated object (or desklamp in `use desklamp 1`)
        primary_base = _strip_num(manip_entities[0])
        if primary_base != "desklamp":
            goal_aligned_manip = any(primary_base == kw or kw in primary_base or primary_base in kw for kw in g_kw)
            if not goal_aligned_manip and (act_norm.startswith("take ") or act_norm.startswith("clean ")
                                           or act_norm.startswith("heat ") or act_norm.startswith("cool ")):
                wrong_object_manip = True

    # Note: merely opening a non-empty container (`in it, you see a pencil 1`) is NOT a subgoal milestone!
    raw_milestone = (not exec_noop) and (
        "you pick up " in nobs_norm
        or "you heat " in nobs_norm
        or "you cool " in nobs_norm
        or "you clean " in nobs_norm
        or "you turn on " in nobs_norm
        or "you put " in nobs_norm
        or "you move " in nobs_norm
    )
    subgoal_achieved = bool(raw_milestone and goal_aligned_manip and not wrong_object_manip)

    return {
        "exec_noop": exec_noop,
        "is_inspect": is_inspect,
        "nav_verb": nav_verb,
        "nav_target": nav_target,
        "is_productive_manip": bool(is_manip and not wrong_object_manip),
        "wrong_object_manip": wrong_object_manip,
        "manip_entities": manip_entities,
        "empty_container": empty_container,
        "subgoal_achieved": subgoal_achieved,
    }
