"""ALFWorld (TextWorld) wrapper.

The method-facing env never requests `expert_plan`; only `oattt/oracle/` builds an env with
the expert wrapper. That keeps the oracle evaluation-only by construction.

Requires `pip install alfworld` and `alfworld-download` (sets up $ALFWORLD_DATA).
TextWorld does not run natively on Windows: use WSL2 (see README).
"""
from __future__ import annotations

import glob
import os
from typing import Optional

from oattt.envs.alfworld_state import TASK_TYPES, AlfworldStateTracker, extract_alfworld_turn_signals
from oattt.envs.base import StepOut, Task


def data_dir(cfg_dir: Optional[str] = None) -> str:
    d = cfg_dir or os.environ.get("ALFWORLD_DATA")
    if not d:
        raise RuntimeError("Set env.data_dir or $ALFWORLD_DATA (run `alfworld-download`).")
    return os.path.expanduser(d)


def task_type_of(path: str) -> str:
    trial_dir = os.path.basename(os.path.dirname(os.path.dirname(path)))
    return trial_dir.split("-")[0]


def list_tasks(cfg_dir: Optional[str], split: str = "train", task_types="all") -> list[Task]:
    root = data_dir(cfg_dir)
    pattern = os.path.join(root, "json_2.1.1", split, "*", "*", "game.tw-pddl")
    files = sorted(glob.glob(pattern))
    keep = TASK_TYPES if task_types == "all" else list(task_types)
    tasks = []
    for f in files:
        if not os.path.exists(os.path.join(os.path.dirname(f), "traj_data.json")):
            continue
        tt = task_type_of(f)
        if tt not in keep:
            continue
        rel = os.path.relpath(os.path.dirname(f), os.path.join(root, "json_2.1.1"))
        tasks.append(Task(task_id=rel.replace(os.sep, "/"), task_type=tt, path=f))
    if not tasks:
        raise RuntimeError(f"No ALFWorld games found under {pattern}")
    return tasks


def make_tw_env(gamefile: str, with_expert: bool = False, expert_type: str = "handcoded",
                max_steps: int = 1000):
    """Single (non-batched) TextWorld gym env with ALFWorld wrappers."""
    import textworld
    import textworld.gym
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

    extras = ["gamefile"]
    wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
    if with_expert:
        from alfworld.agents.environment.alfred_tw_env import AlfredExpert
        try:
            from alfworld.agents.environment.alfred_tw_env import AlfredExpertType
            et = AlfredExpertType.PLANNER if expert_type == "planner" else AlfredExpertType.HANDCODED
        except ImportError:
            et = expert_type
        wrappers.append(AlfredExpert(expert_type=et))
        extras.append("expert_plan")
    infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=extras)
    env_id = textworld.gym.register_game(gamefile, infos, max_episode_steps=max_steps, wrappers=wrappers)
    return textworld.gym.make(env_id)


def _scalar(x):
    """Unwrap a batch-of-one value (obs/won/done). Non-batched values pass through."""
    if isinstance(x, (list, tuple)) and len(x) == 1 and not isinstance(x, str):
        return x[0]
    return x


def _adm(x) -> list[str]:
    """admissible_commands: list[str] (non-batched) or [list[str]] (batched)."""
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], (list, tuple)):
        x = x[0]
    return list(x)


def clean_initial_obs(obs: str) -> str:
    parts = obs.split("\n\n")
    if parts and "Welcome to TextWorld" in parts[0]:
        parts = parts[1:]
    return "\n\n".join(parts).strip()


def parse_goal(obs: str) -> str:
    key = "Your task is to:"
    i = obs.find(key)
    return obs[i + len(key):].strip().split("\n")[0] if i >= 0 else ""


class AlfworldEnv:
    def __init__(self, cfg: dict):
        e = cfg["env"]
        self.abstraction = e.get("state_abstraction", "coarse")
        self._env = None
        self._task: Optional[Task] = None
        self._won = False
        self._goal = ""
        self.tracker: Optional[AlfworldStateTracker] = None

    def reset(self, task: Task) -> StepOut:
        self.close()
        self._task = task
        self._env = make_tw_env(task.path, with_expert=False)
        obs, infos = self._env.reset()
        obs = clean_initial_obs(_scalar(obs))
        self._goal = parse_goal(obs)
        self._won = False
        self.tracker = AlfworldStateTracker(task.task_type, self.abstraction)
        return StepOut(obs=obs, done=False, won=False,
                       admissible=_adm(infos["admissible_commands"]))

    def step(self, action: str) -> StepOut:
        prev_obs = getattr(self, "_last_obs", "")
        obs, _score, done, infos = self._env.step(action)
        obs, done = _scalar(obs), bool(_scalar(done))
        self._won = bool(_scalar(infos.get("won", False)))
        self.tracker.update(action, obs)
        self._last_obs = obs
        adm = _adm(infos["admissible_commands"])
        step_info = {
            "fine_state_key": self.tracker.fine_key(),
            **extract_alfworld_turn_signals(action, prev_obs, obs, valid=True, goal=self._goal),
        }
        return StepOut(obs=obs, done=done or self._won, won=self._won,
                       admissible=adm, info=step_info)

    def success(self) -> bool:
        return self._won

    def goal(self) -> str:
        return self._goal

    def state_key(self) -> str:
        return self.tracker.key()

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None
