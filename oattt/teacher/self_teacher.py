"""Frozen self-teacher: the base model (adapter disabled) answering hindsight questions.

With HFPeftBackend every call runs inside `backend.teacher()` (adapter off). With the
server backend the weights are frozen anyway.
"""
from __future__ import annotations

import contextlib
import copy
import math

from oattt.agent.prompts import render_trajectory_for_teacher

TEACHER_SYSTEM = ("You are an expert reviewer of agent trajectories in a text-based household "
                  "environment. Answer exactly in the requested format.")

REDUNDANCY_Q = ("Consider Step {i}: > {action}\n"
                "Was any information revealed or any item obtained at Step {i} actually used later "
                "to complete the task? Answer with one word: yes or no.")

PIVOT_Q = ("The agent did NOT complete the task. Which step was the first mistake after which "
           "success became impossible or much harder? Answer with just the step number (1-{T}).")

HINT_QS = [
    "The agent failed. In one sentence, what should it have done differently at Step {i}?",
    "Give a one-sentence hint the agent should have followed at Step {i} to succeed.",
    "Briefly (one sentence): what was wrong with Step {i}, and what is the better move?",
]


class SelfTeacher:
    def __init__(self, backend, cfg: dict):
        self.backend = backend
        self.cfg = cfg

    @contextlib.contextmanager
    def _frozen(self):
        if hasattr(self.backend, "teacher"):
            with self.backend.teacher():
                yield
        else:
            yield

    def _transcript(self, traj) -> str:
        return render_trajectory_for_teacher(traj.goal, traj.meta.get("task_desc", ""), traj.turns)

    def _msgs(self, traj, question: str) -> list[dict]:
        return [{"role": "system", "content": TEACHER_SYSTEM},
                {"role": "user", "content": self._transcript(traj) + "\n\n" + question}]

    # ---------------------------------------------------------------- RQ2a
    def redundancy_probs(self, traj) -> list[float]:
        """P(yes: this turn was used later), one per turn."""
        out = []
        with self._frozen():
            for t in traj.turns:
                lp = self.backend.choice_logprobs(
                    self._msgs(traj, REDUNDANCY_Q.format(i=t.t + 1, action=t.action)), ["yes", "no"])
                out.append(math.exp(lp["yes"]))
        return out

    # ---------------------------------------------------------------- RQ2b
    def pivot_distribution(self, traj) -> list[float]:
        """Distribution over turns (0-based) of the first mistake t-hat."""
        T = len(traj.turns)
        if T == 0:
            return []
        opts = [str(i + 1) for i in range(T)]
        with self._frozen():
            lp = self.backend.choice_logprobs(self._msgs(traj, PIVOT_Q.format(T=T)), opts)
        return [math.exp(lp[o]) for o in opts]

    def hints(self, traj, t: int, n: int = 3) -> list[str]:
        L = self.cfg["llm"]
        out = []
        with self._frozen():
            for k, q in enumerate(HINT_QS[:n]):
                g = self.backend.chat(self._msgs(traj, q.format(i=t + 1)), max_tokens=64,
                                      temperature=0.0, seed=k)
                out.append(g.text.strip().split("\n")[0])
        return out

    def action_logprobs_with_hint(self, turn, hint: str) -> dict[str, float]:
        """Teacher preference over admissible actions at a turn, conditioned on a hint."""
        msgs = with_hindsight(turn.messages, f"Hint from a reviewer: {hint}")
        opts = [f"Action: {a}" for a in turn.admissible]
        with self._frozen():
            lp = self.backend.choice_logprobs(msgs, opts)
        return {a: lp[f"Action: {a}"] for a in turn.admissible}


def with_hindsight(messages: list[dict], note: str) -> list[dict]:
    """Insert a hindsight note into the last user message (teacher context for KL-SD)."""
    msgs = copy.deepcopy(messages)
    for m in reversed(msgs):
        if m["role"] == "user":
            m["content"] = f"{note}\n\n{m['content']}"
            break
    return msgs


def hindsight_note(traj, hint: str | None = None) -> str:
    acts = "; ".join(t.action for t in traj.turns)
    outcome = "SUCCEEDED" if traj.success else "FAILED"
    note = f"Hindsight (a completed attempt at this same task {outcome} with actions): {acts}"
    if hint:
        note += f"\nReviewer hint: {hint}"
    return note
