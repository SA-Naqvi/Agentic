"""Phase 1 pilot: frozen model, ~300 tasks, collect everything for the five measurements.
Resumable: tasks already in <out>/pilot.jsonl are skipped.

    python scripts/pilot_measure.py --config configs/alfworld_pilot.yaml --out runs/pilot
    python scripts/analyze_pilot.py --run runs/pilot
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oattt.agent.policy import run_episode  # noqa: E402
from oattt.envs.factory import make_env  # noqa: E402
from oattt.llm import make_backend  # noqa: E402
from oattt.oracle.alfworld_oracle import AlfworldOracle  # noqa: E402  (eval-only script)
from oattt.stream.runner import load_tasks  # noqa: E402
from oattt.stream.task_order import make_stream  # noqa: E402
from oattt.teacher.self_teacher import SelfTeacher  # noqa: E402
from oattt.utils.config import load_config  # noqa: E402
from oattt.utils.logging import JsonlLogger, read_jsonl  # noqa: E402
from oattt.utils.seed import derive_seed, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/alfworld_pilot.yaml")
    ap.add_argument("--out", default="runs/pilot")
    ap.add_argument("--no-teacher", action="store_true", help="skip teacher judgments (metrics 2, 5)")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    set_seed(cfg["seed"])
    path = os.path.join(a.out, "pilot.jsonl")
    done = {r["task_id"] for r in read_jsonl(path)} if os.path.exists(path) else set()
    backend, env = make_backend(cfg), make_env(cfg)
    teacher, oracle = SelfTeacher(backend, cfg), AlfworldOracle(cfg)
    log = JsonlLogger(a.out, cfg, {"backend": backend.info(), "phase": "pilot"})
    stream = make_stream(load_tasks(cfg), cfg["pilot"]["n_tasks"], cfg["stream"]["order_seed"])
    for i, task in enumerate(stream):
        if task.task_id in done:
            continue
        t0 = time.time()
        tr = run_episode(env, backend, task, cfg, seed=derive_seed(cfg["seed"], "pilot", i))
        t_ep = time.time() - t0
        rec = {"i": i, **tr.to_dict(), "t_episode": round(t_ep, 1)}
        if not a.no_teacher:
            t1 = time.time()
            if tr.success:
                rec["teacher_p_yes"] = teacher.redundancy_probs(tr)
            else:
                rec["teacher_pivot_p"] = teacher.pivot_distribution(tr)
            rec["t_teacher"] = round(time.time() - t1, 1)
        t2 = time.time()
        rec["oracle"] = oracle.annotate(tr)
        rec["t_oracle"] = round(time.time() - t2, 1)
        log.log("pilot", rec)
        o = rec["oracle"]
        print(f"[{i + 1}/{len(stream)}] {task.task_type:32s} success={tr.success} T={len(tr)} "
              f"t*={o['tstar']} redundant={sum(o['redundant'])}  "
              f"(ep {t_ep:.0f}s, teacher {rec.get('t_teacher', 0)}s, oracle {rec['t_oracle']}s)", flush=True)
    log.close()
    print(json.dumps({"done": True, "out": a.out}))


if __name__ == "__main__":
    main()
