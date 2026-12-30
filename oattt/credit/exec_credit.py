"""Zero-token execution-grounded credit modules.

Explicitly separates environment signals (`turn.info`) into two tiers:
  (a) Universal execution signals (available in ALFWorld, InterCode Bash, Terminal-Bench, AppWorld):
      - `exec_noop`: bool (command rejected / exit_code != 0 / fine state unchanged)
      - `fine_state_key`: str (fine-grained state hash; distinct from coarse cross-task `state_key`)
      - `is_inspect`: bool (read-only inspection such as `look`, `ls`, `cat`, `pwd`)
  (b) Optional domain milestone hooks (structured environments like ALFWorld / API sandboxes;
      gracefully disabled via `require_subgoal: false` and `prune_empty_detours: false` in raw CLI):
      - `nav_verb`, `nav_target`, `is_productive_manip`, `wrong_object_manip`,
        `manip_entities`, `empty_container`, `subgoal_achieved`

Fixes NR-11 (failed-prefix detour pollution):
  1. `ExecRedundancy` prunes empty-container / unused-target detours on BOTH successful episodes
     AND rescued failed prefixes (`prune_on_failure: true`), so empty drawer searches (`open drawer 1 -> nothing`)
     never receive positive weight when rescuing a failure prefix.
  2. `ExecPivot` treats `wrong_object_manip` (e.g. picking up `spoon` when goal says `plate`) as an
     immediate failure pivot, and scales rescued prefix turns by `prefix_scale` (default `0.5`,
     matching Paper Section IV.C pseudo-advantage kappa = 0.5).
Never imports `oattt.oracle`.
"""
from __future__ import annotations

import re

from oattt.credit.base import CreditModule
from oattt.data.trajectory import TurnWeights
from oattt.envs.alfworld_state import extract_alfworld_turn_signals


def _signals(turn, goal: str = "") -> dict:
    info = turn.info or {}
    if "exec_noop" in info and "wrong_object_manip" in info:
        sig = dict(info)
        if not turn.valid:
            sig["exec_noop"] = True
        return sig
    return extract_alfworld_turn_signals(turn.action, turn.obs, turn.next_obs, turn.valid, goal=goal)


def _causally_used_targets(turns, goal: str = "") -> set[str]:
    used: set[str] = set()
    cur_ctx = "start"
    for t in turns:
        sig = _signals(t, goal=goal)
        if not t.valid or sig["exec_noop"]:
            continue
        if sig.get("nav_verb") == "go to" and sig.get("nav_target"):
            cur_ctx = sig["nav_target"]
            continue
        if sig.get("is_productive_manip"):
            ents = sig.get("manip_entities", [])
            if cur_ctx != "start" and len(ents) <= 1:
                used.add(cur_ctx)
            for ent in ents:
                used.add(ent)
    return used


def _empty_receptacles(turns, goal: str = "") -> set[str]:
    """Receptacles opened during the trajectory that were observed to be empty."""
    empty: set[str] = set()
    for t in turns:
        sig = _signals(t, goal=goal)
        if sig.get("empty_container") and sig.get("nav_target"):
            empty.add(sig["nav_target"])
    return empty


class ExecRedundancy(CreditModule):
    """Domain-agnostic execution-grounded causal state-invariance filter (0 LLM tokens)."""
    name = "exec_redundancy"

    def assign(self, traj, ctx):
        T = len(traj)
        if T == 0:
            return TurnWeights({}, info={"n_masked": 0, "redundant_rate": 0.0, "teacher_tokens": 0})
        floor = float(self.sub.get("floor", 0.0))
        prune_empty_detours = bool(self.sub.get("prune_empty_detours", True))
        prune_on_failure = bool(self.sub.get("prune_on_failure", True))
        mask_empty_revisits = bool(self.sub.get("mask_empty_revisits", True))
        allow_first_inspect = bool(self.sub.get("allow_first_inspect", True))

        used_targets = (
            _causally_used_targets(traj.turns, goal=traj.goal)
            if (prune_empty_detours or mask_empty_revisits)
            else set()
        )
        empty_targets = _empty_receptacles(traj.turns, goal=traj.goal) if (prune_empty_detours and (traj.success or prune_on_failure)) else set()
        known_empty_so_far: set[str] = set()
        seen_inspect: set[tuple[str, str]] = set()
        seen_fine_actions: set[tuple[str, str]] = set()
        cur_ctx = "start"

        w: dict[int, float] = {}
        masked: list[int] = []

        for turn in traj.turns:
            act_norm = re.sub(r"\s+", " ", (turn.action or "").strip().lower())
            sig = _signals(turn, goal=traj.goal)
            fine_ctx = sig.get("fine_state_key") or cur_ctx

            if not turn.valid or sig["exec_noop"] or sig.get("wrong_object_manip"):
                w[turn.t] = floor
                masked.append(turn.t)
                continue

            if sig.get("is_inspect"):
                if not traj.success and prune_on_failure and prune_empty_detours:
                    w[turn.t] = floor
                    masked.append(turn.t)
                    continue
                isig = (fine_ctx, act_norm)
                if allow_first_inspect and isig not in seen_inspect:
                    seen_inspect.add(isig)
                    w[turn.t] = 1.0
                else:
                    w[turn.t] = floor
                    masked.append(turn.t)
                continue

            fine_sa = (cur_ctx, act_norm)
            nav_target = sig.get("nav_target")
            if nav_target:
                if sig.get("nav_verb") == "go to":
                    cur_ctx = nav_target
                # Epistemic-safe revisit check: once a container was opened and observed empty
                # earlier in this episode, any LATER revisit to it is genuinely redundant!
                if mask_empty_revisits and (nav_target in known_empty_so_far) and (nav_target not in used_targets):
                    w[turn.t] = floor
                    masked.append(turn.t)
                    continue
                if sig.get("empty_container"):
                    known_empty_so_far.add(nav_target)
                # Aggressive hindsight empty pruning (only active when prune_empty_detours=True)
                if prune_empty_detours:
                    if sig.get("empty_container") or (nav_target in empty_targets and nav_target not in used_targets):
                        w[turn.t] = floor
                        masked.append(turn.t)
                        continue
                    if traj.success and (nav_target not in used_targets):
                        w[turn.t] = floor
                        masked.append(turn.t)
                        continue

            if fine_sa in seen_fine_actions:
                w[turn.t] = floor
                masked.append(turn.t)
                continue
            seen_fine_actions.add(fine_sa)
            w[turn.t] = 1.0

        return TurnWeights(
            w,
            info={
                "n_masked": len(masked),
                "redundant_rate": len(masked) / T,
                "masked_turns": masked,
                "teacher_tokens": 0,
            },
        )


class ExecPivot(CreditModule):
    """Domain-agnostic execution-grounded failure pivot detector & prefix rescue (0 LLM tokens)."""
    name = "exec_pivot"

    def assign(self, traj, ctx):
        T = len(traj)
        if T == 0:
            return TurnWeights({}, info={"skipped": True, "teacher_tokens": 0})
        if traj.success:
            return TurnWeights({t: 1.0 for t in range(T)}, info={"skipped": True, "teacher_tokens": 0})

        min_prefix = int(self.sub.get("min_prefix", 1))
        max_stall = int(self.sub.get("max_stall", 3))
        require_subgoal = bool(self.sub.get("require_subgoal", False))
        prefix_scale = float(self.sub.get("prefix_scale", 1.0))

        seen_fine_sa: set[tuple[str, str]] = set()
        cur_ctx = "start"
        noop_streak = 0
        t_cut = T
        reason = "end_of_episode"
        last_milestone = -1

        for idx, turn in enumerate(traj.turns):
            act_norm = re.sub(r"\s+", " ", (turn.action or "").strip().lower())
            sig = _signals(turn, goal=traj.goal)

            if not turn.valid:
                t_cut = idx
                reason = "invalid_action"
                break

            if sig.get("wrong_object_manip"):
                t_cut = idx
                reason = "wrong_object_manip"
                break

            fine_sa = (cur_ctx, act_norm)
            if fine_sa in seen_fine_sa:
                t_cut = idx
                reason = "fine_state_action_loop"
                break
            seen_fine_sa.add(fine_sa)

            if sig["exec_noop"]:
                noop_streak += 1
                if noop_streak >= max_stall:
                    t_cut = idx - noop_streak + 1
                    reason = "noop_stall_streak"
                    break
            else:
                noop_streak = 0
                if sig.get("nav_verb") == "go to" and sig.get("nav_target"):
                    cur_ctx = sig["nav_target"]
                if sig.get("subgoal_achieved"):
                    last_milestone = idx + 1

        if require_subgoal:
            if last_milestone > 0:
                t_cut = min(t_cut, last_milestone)
            else:
                t_cut = 0
                reason = "no_verified_subgoal"

        made_progress = any(
            traj.turns[idx].valid and not _signals(traj.turns[idx], goal=traj.goal)["exec_noop"]
            for idx in range(t_cut)
        )
        if t_cut < min_prefix or not made_progress:
            return TurnWeights(
                {t: 0.0 for t in range(T)},
                info={"t_cut": 0, "raw_t_cut": t_cut, "reason": reason, "rescued": False, "teacher_tokens": 0},
            )

        w = {t: (prefix_scale if t < t_cut else 0.0) for t in range(T)}
        return TurnWeights(
            w,
            info={
                "t_cut": t_cut,
                "last_milestone": last_milestone,
                "reason": reason,
                "prefix_scale": prefix_scale,
                "rescued": True,
                "teacher_tokens": 0,
            },
        )
