"""Phase 0: run N episodes with the frozen model; check base success is ~20-60%.

    python scripts/smoke_episodes.py --config configs/method/b0_frozen.yaml --n 20
    python scripts/smoke_episodes.py --config configs/method/b0_frozen.yaml --n 20 llm.backend=hf_peft
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oattt.agent.policy import run_episode  # noqa: E402
from oattt.envs.factory import make_env  # noqa: E402
from oattt.llm import make_backend  # noqa: E402
from oattt.stream.runner import load_tasks  # noqa: E402
from oattt.stream.task_order import make_stream  # noqa: E402
from oattt.utils.config import load_config  # noqa: E402
from oattt.utils.logging import JsonlLogger  # noqa: E402
from oattt.utils.seed import derive_seed, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/method/b0_frozen.yaml")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    set_seed(cfg["seed"])
    backend, env = make_backend(cfg), make_env(cfg)
    tasks = make_stream(load_tasks(cfg), a.n, 0)
    log = JsonlLogger(os.path.join(cfg["out_dir"], f"smoke_{cfg['llm']['backend']}_{int(time.time())}"),
                      cfg, {"backend": backend.info()})
    succ, steps, inv, times = [], [], [], []
    for i, task in enumerate(tasks):
        tr = run_episode(env, backend, task, cfg, seed=derive_seed(cfg["seed"], "smoke", i))
        log.log("tasks", {"i": i, **tr.to_dict(include_messages=False)})
        succ.append(tr.success); steps.append(len(tr)); inv.append(tr.n_invalid)
        times.append(tr.meta["wall_time_s"])
        print(f"[{i + 1}/{len(tasks)}] {task.task_type:32s} success={tr.success} steps={len(tr)} "
              f"invalid={tr.n_invalid} {tr.meta['wall_time_s']:.0f}s", flush=True)
    n = len(succ)
    rate = sum(succ) / n
    print(f"\nsuccess {sum(succ)}/{n} = {rate:.2f} | mean steps {sum(steps) / n:.1f} | "
          f"invalid/step {sum(inv) / max(1, sum(steps)):.3f} | mean episode time {sum(times) / n:.0f}s")
    if not 0.2 <= rate <= 0.6:
        print("WARNING: success outside 20-60%. Adjust split / step budget (risk table §8).")
    log.close()


if __name__ == "__main__":
    main()
