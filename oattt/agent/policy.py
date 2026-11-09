"""Roll out one episode (G = 1) and return a Trajectory."""
from __future__ import annotations

import time

from oattt.agent.parsing import match_admissible, parse_action
from oattt.agent.prompts import build_messages
from oattt.data.trajectory import Trajectory, Turn
from oattt.envs.base import Task
from oattt.utils.seed import derive_seed


def run_episode(env, backend, task: Task, cfg: dict, seed: int,
                memory_text: str | None = None) -> Trajectory:
    a = cfg["agent"]
    L = cfg["llm"]
    t0 = time.time()
    so = env.reset(task)
    task_desc = so.obs
    if memory_text:   # B1: in-context reflection memory
        task_desc = f"{memory_text}\n\n{task_desc}"
    traj = Trajectory(task_id=task.task_id, task_type=task.task_type, goal=env.goal(),
                      meta={"task_path": task.path})
    history: list[tuple[str, str]] = []
    obs, admissible = so.obs, so.admissible
    key = env.state_key()
    for t in range(a["max_steps"]):
        msgs = build_messages(task_desc, history, obs if t > 0 else "(see task description)",
                              admissible, a["history_k"], a["react"], a["show_admissible"],
                              a.get("rules_hint", False))
        out = backend.chat(msgs, max_tokens=L["max_new_tokens"], temperature=L["temperature"],
                           seed=derive_seed(seed, task.task_id, t))
        action, valid = match_admissible(parse_action(out.text), admissible)
        so = env.step(action)
        traj.turns.append(Turn(
            t=t, obs=obs, messages=msgs, completion=out.text, action=action, valid=valid,
            admissible=list(admissible), next_obs=so.obs,
            n_tokens=len(out.token_ids) if out.token_ids is not None else None,
            state_key=key))
        history.append((action, so.obs))
        obs, admissible = so.obs, so.admissible
        key = env.state_key()
        if so.done:
            break
    traj.success = int(env.success())
    traj.meta.update({"wall_time_s": round(time.time() - t0, 2), "task_desc": task_desc})
    return traj
