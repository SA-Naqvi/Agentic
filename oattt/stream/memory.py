"""B1: Reflexion-style in-context memory (no weight updates)."""
from __future__ import annotations

from collections import defaultdict, deque

from oattt.agent.prompts import render_trajectory_for_teacher

REFLECT_Q = ("The agent {outcome} this task. In one sentence, state a general lesson that would "
             "help on future tasks of the same kind.")


class ReflectionMemory:
    def __init__(self, backend, max_per_type: int = 5):
        self.backend = backend
        self.mem: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_per_type))

    def text_for(self, task_type: str) -> str | None:
        m = self.mem.get(task_type)
        if not m:
            return None
        return "Lessons from earlier tasks:\n" + "\n".join(f"- {x}" for x in m)

    def update(self, traj) -> str:
        msgs = [{"role": "user", "content":
                 render_trajectory_for_teacher(traj.goal, traj.meta.get("task_desc", ""), traj.turns)
                 + "\n\n" + REFLECT_Q.format(outcome="completed" if traj.success else "failed")}]
        lesson = self.backend.chat(msgs, max_tokens=80, temperature=0.0, seed=0).text.split("\n")[0]
        self.mem[traj.task_type].append(lesson)
        return lesson
