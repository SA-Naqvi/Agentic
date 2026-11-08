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


def build_messages(task_desc: str, history: list[tuple[str, str]], obs: str,
                   admissible: list[str], history_k: int = 8, react: bool = True,
                   show_admissible: bool = True) -> list[dict]:
    """history: list of (action, resulting observation) for previous turns."""
    lines = [f"Task description:\n{task_desc}"]
    recent = history[-history_k:] if history_k > 0 else []
    if recent:
        start = len(history) - len(recent)
        h = [f"[Step {start + i + 1}] > {a}\n{o}" for i, (a, o) in enumerate(recent)]
        if start > 0:
            h.insert(0, f"({start} earlier steps omitted)")
        lines.append("Recent history:\n" + "\n".join(h))
    lines.append(f"Current observation (step {len(history) + 1}):\n{obs}")
    if show_admissible and admissible:
        lines.append("Admissible actions:\n" + "\n".join(f"- {a}" for a in admissible))
    return [
        {"role": "system", "content": SYSTEM_REACT if react else SYSTEM_ACT},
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
