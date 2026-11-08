"""Phase 0: validate the eval-only oracle on expert trajectories (dC must be -1 every step)
and time it (cost-to-go by replay is O(T^2) env steps).

    python scripts/check_oracle.py --config configs/alfworld_pilot.yaml --n 10
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oattt.envs.alfworld_env import make_tw_env  # noqa: E402
from oattt.oracle.alfworld_oracle import AlfworldOracle, _plan, _scalar, deltas  # noqa: E402
from oattt.stream.runner import load_tasks  # noqa: E402
from oattt.stream.task_order import make_stream  # noqa: E402
from oattt.utils.config import load_config  # noqa: E402


def expert_rollout(gamefile, expert_type, max_steps=60):
    env = make_tw_env(gamefile, with_expert=True, expert_type=expert_type)
    _, infos = env.reset()
    first_plan = _plan(infos)
    acts = []
    for _ in range(max_steps):
        plan = _plan(infos)
        if not plan:
            break
        acts.append(plan[0])
        _, _, done, infos = env.step(plan[0])
        if bool(_scalar(infos.get("won", False))):
            break
    won = bool(_scalar(infos.get("won", False)))
    env.close()
    return acts, won, first_plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/alfworld_pilot.yaml")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    oracle = AlfworldOracle(cfg)
    ok = 0
    for task in make_stream(load_tasks(cfg), a.n, 0):
        acts, won, first_plan = expert_rollout(task.path, oracle.expert_type)
        t0 = time.time()
        C = oracle.cost_to_go_sequence(task.path, acts)
        dt = time.time() - t0
        d = deltas(C)
        good = won and all(x == -1 for x in d) and C[-1] == 0
        ok += good
        print(f"{task.task_type:32s} won={won} T={len(acts)} first_plan_len={len(first_plan)} "
              f"C0={C[0]} all_dC=-1:{good} replay={dt:.1f}s")
        if not good:
            print("   C =", C)
    print(f"\n{ok}/{a.n} expert trajectories pass.  first_plan_len == T means oracle.mode=plan_length "
          f"is valid (much faster than replay).")


if __name__ == "__main__":
    main()
