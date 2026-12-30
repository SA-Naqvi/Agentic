"""B1: Non-parametric in-context memory baselines (no weight updates).

Supports two modes so reviewers cannot dismiss B1 as a weak FIFO strawman:
  - `mode: fifo`      -> per-task-type sliding deque (`max_per_type` lessons)
  - `mode: retrieved` -> TF-IDF / BM25 lexical similarity top-k retrieval across ALL
                         past episode lessons + goal signatures (`top_k` lessons).
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import math
import re

from oattt.agent.prompts import render_trajectory_for_teacher

REFLECT_Q = ("The agent {outcome} this task. In one sentence, state a general lesson that would "
             "help on future tasks of the same kind.")
TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _bow(text: str) -> Counter:
    return Counter(TOKEN_RE.findall((text or "").lower()))


class ReflectionMemory:
    def __init__(self, backend, max_per_type: int = 5, mode: str = "fifo", top_k: int = 5):
        self.backend = backend
        self.mode = mode
        self.top_k = top_k
        self.mem: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_per_type))
        self.corpus: list[dict] = []   # for `retrieved` mode: {task_type, query_bow, lesson}
        self.df: Counter = Counter()

    def text_for(self, task_type: str, query_text: str = "") -> str | None:
        if self.mode == "retrieved":
            if not self.corpus:
                return None
            q_bow = _bow(f"{task_type} {query_text}")
            n_docs = len(self.corpus)
            scored = []
            for idx, item in enumerate(self.corpus):
                # BM25-lite IDF cosine/overlap + slight task_type prior
                score = 0.25 if item["task_type"] == task_type else 0.0
                for term, q_cnt in q_bow.items():
                    d_cnt = item["bow"].get(term, 0)
                    if d_cnt > 0:
                        idf = math.log(1.0 + (n_docs + 1.0) / (self.df[term] + 1.0))
                        score += q_cnt * (1.0 + math.log(d_cnt)) * idf
                scored.append((score, idx, item["lesson"]))
            scored.sort(key=lambda x: (-x[0], -x[1]))
            picked = [lesson for _, _, lesson in scored[: self.top_k]]
            return "Lessons from earlier tasks:\n" + "\n".join(f"- {x}" for x in picked)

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
        bow = _bow(f"{traj.task_type} {traj.goal} {traj.meta.get('task_desc', '')}")
        for term in bow:
            self.df[term] += 1
        self.corpus.append({"task_type": traj.task_type, "bow": bow, "lesson": lesson})
        return lesson
