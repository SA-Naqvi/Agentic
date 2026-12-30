"""ReAct-style prompt with history truncation (task description + last K turns)."""
from __future__ import annotations

SYSTEM_REACT = (
    "You are an agent in a text-based household environment. Each turn you get the task, "
    "recent history, the current observation and the list of admissible actions.\n"
    "Reply in exactly this format:\n"
    "Thought: <one short sentence of reasoning>\n"
    "Action: <one admissible action, copied verbatim>"
)

SYSTEM_ACT = (
    "You are an agent in a text-based household environment. Each turn you get the task, "
    "recent history, the current observation and the list of admissible actions.\n"
    "Reply with exactly one line:\n"
    "Action: <one admissible action, copied verbatim>"
)


# Fixed, task-agnostic game rules (same for every method). Without them a small model keeps trying
# impossible actions (e.g. heating on a stoveburner) and burns the step budget.
RULES_HINT = (
    "\nGame rules:\n"
    "- To see inside a closed container (cabinet, drawer, fridge, microwave, safe, ...) you must "
    "go to it and open it. Opening is only needed once; do not re-check places you already searched.\n"
    "- To pick something up: 'take <obj> from <place>'. To put it down: 'put <obj> in/on <place>'. "
    "You can carry one object at a time.\n"
    "- Cool an object with the fridge: 'cool <obj> with fridgeN' (go to the fridge first).\n"
    "- Heat an object with the microwave: 'heat <obj> with microwaveN' (go to the microwave first).\n"
    "- Clean an object with the sink: 'clean <obj> with sinkbasinN' (go to the sink first).\n"
    "- To examine something under light, use the desklamp: 'use desklampN' while holding or next to the object.\n"
    "- Stay on task and prefer actions that make progress; do not repeat an action that had no effect."
)


def _compress_obs(obs: str, max_chars: int = 80) -> str:
    o = " ".join((obs or "").strip().split())
    if not o:
        return "(no output)"
    low = o.lower()
    if "nothing happens" in low:
        return "Nothing happens."
    if "is open. in it, you see nothing" in low or "you see nothing" in low:
        return "Empty."
    if len(o) > max_chars:
        return o[:max_chars] + " ..."
    return o


def build_messages(task_desc: str, history: list[tuple[str, str]], obs: str,
                   admissible: list[str], history_k: int = 8, react: bool = True,
                   show_admissible: bool = True, rules_hint: bool = False,
                   compact_admissible: bool = False, compress_history: bool = False) -> list[dict]:
    """history: list of (action, resulting observation) for previous turns."""
    lines = [f"Task description:\n{task_desc}"]
    recent = history[-history_k:] if history_k > 0 else []
    if recent:
        start = len(history) - len(recent)
        n_rec = len(recent)
        h = []
        for i, (a, o) in enumerate(recent):
            # Keep last observation full; compress older ones when compress_history=True
            obs_str = _compress_obs(o) if (compress_history and i < n_rec - 1) else o
            if compress_history and i < n_rec - 1:
                h.append(f"[{start + i + 1}] {a} -> {obs_str}")
            else:
                h.append(f"[Step {start + i + 1}] > {a}\n{obs_str}")
        if start > 0:
            h.insert(0, f"({start} earlier steps omitted)")
        lines.append("Recent history:\n" + "\n".join(h))
    lines.append(f"Current observation (step {len(history) + 1}):\n{obs}")
    if show_admissible and admissible:
        if compact_admissible:
            lines.append("Admissible: " + "; ".join(admissible))
        else:
            lines.append("Admissible actions:\n" + "\n".join(f"- {a}" for a in admissible))
    return [
        {"role": "system", "content": (SYSTEM_REACT if react else SYSTEM_ACT) + (RULES_HINT if rules_hint else "")},
        {"role": "user", "content": "\n\n".join(lines)},
    ]


def render_trajectory_for_teacher(goal: str, task_desc: str, turns, max_obs_chars: int = 300) -> str:
    """Compact numbered transcript used in hindsight prompts (1-based step numbers)."""
    out = [f"Task: {goal}", f"Initial observation:\n{task_desc}", "Trajectory:"]
    for t in turns:
        o = t.next_obs.strip().replace("\n", " ")
        if len(o) > max_obs_chars:
            o = o[:max_obs_chars] + " ..."
        out.append(f"Step {t.t + 1}: > {t.action}\n   -> {o}")
    return "\n".join(out)
