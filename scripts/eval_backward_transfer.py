"""Evaluate backward transfer (catastrophic forgetting) on early stream tasks (0..9).

Compares:
1. Base frozen policy theta_0
2. B2 final adapter (runs/b2_sft_stream/adapter_final)
3. M-Full final adapter (runs/mfull_oattt_stream/adapter_final)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oattt.agent.policy import run_episode
from oattt.envs.factory import make_env
from oattt.llm import make_backend
from oattt.stream.runner import load_tasks
from oattt.stream.task_order import make_stream
from oattt.utils.config import load_config
from oattt.utils.seed import derive_seed, set_seed


def main():
    ap = argparse.ArgumentParser(description="Evaluate backward or held-out transfer on adapted checkpoints.")
    ap.add_argument("--config", default="configs/method/mfull.yaml")
    ap.add_argument("--n-tasks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="0 matches stream early-task replay; !=0 tests fresh sampling")
    ap.add_argument("--order-seed", type=int, default=0, help="0 replays T_0..T_{n-1} of stream; !=0 tests unseen order")
    ap.add_argument("--split", default=None, help="Optional env.split override (e.g. valid_unseen)")
    ap.add_argument("--out", default="runs/backward_transfer/summary.json")
    args = ap.parse_args()

    overrides = [
        f"stream.n_tasks={args.n_tasks}",
        f"seed={args.seed}",
        f"stream.order_seed={args.order_seed}",
        "train.enabled=false",
        "oracle.enabled=false",
    ]
    if args.split:
        overrides.append(f"env.split={args.split}")
    cfg = load_config(args.config, overrides)
    set_seed(cfg["seed"])
    
    tasks = make_stream(load_tasks(cfg), args.n_tasks, cfg["stream"]["order_seed"])
    env = make_env(cfg)
    backend = make_backend(cfg)
    
    models_to_test = [
        ("Base (Theta_0)", None),
        ("B2 Final (Episode-Gated)", "runs/b2_sft_stream/adapter_final"),
        ("M-Full Final (OaTTT)", "runs/mfull_oattt_stream/adapter_final"),
    ]
    
    results = {}
    
    for name, adapter_path in models_to_test:
        print(f"\n==========================================")
        print(f"Evaluating {name} on Tasks 0..9...")
        print(f"==========================================")
        
        if adapter_path is None:
            # Disable adapter for base
            with backend.teacher():
                model_results = run_tasks_eval(env, backend, tasks, cfg, name, is_base=True)
        else:
            backend.load_adapter(adapter_path)
            model_results = run_tasks_eval(env, backend, tasks, cfg, name, is_base=False)
            
        results[name] = model_results
        
    env.close()
    
    # Save results
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out_file = args.out
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
        
    print("\n\n==========================================")
    print("BACKWARD TRANSFER EVALUATION COMPLETE")
    print("==========================================")
    for name, r in results.items():
        print(f"  {name:25s} | Success: {r['success_count']}/10 ({r['success_rate']:.1f}%) | "
              f"Mean Steps: {r['mean_steps']:.2f} | Invalids: {r['invalid_count']} ({r['invalid_rate']:.1f}%)")
        
def run_tasks_eval(env, backend, tasks, cfg, name, is_base=False):
    successes = []
    steps_list = []
    invalids_list = []
    records = []
    
    for i, task in enumerate(tasks):
        t0 = time.time()
        # Seed matches stream seed
        seed = derive_seed(cfg["seed"], "stream", i)
        
        if is_base:
            with backend.teacher():
                traj = run_episode(env, backend, task, cfg, seed=seed)
        else:
            traj = run_episode(env, backend, task, cfg, seed=seed)
            
        dt = time.time() - t0
        successes.append(traj.success)
        steps_list.append(len(traj))
        invalids_list.append(traj.n_invalid)
        
        print(f"  [{i+1}/10] {task.task_type:32s} | success={traj.success} | steps={len(traj):2d} | "
              f"invalids={traj.n_invalid} | {dt:.1f}s", flush=True)
        records.append({
            "i": i,
            "task_id": task.task_id,
            "task_type": task.task_type,
            "success": traj.success,
            "steps": len(traj),
            "n_invalid": traj.n_invalid,
            "wall_time_s": round(dt, 2)
        })
        
    total_steps = sum(steps_list)
    total_inval = sum(invalids_list)
    return {
        "success_count": sum(successes),
        "success_rate": (sum(successes) / len(successes)) * 100,
        "mean_steps": float(sum(steps_list) / len(steps_list)),
        "invalid_count": total_inval,
        "invalid_rate": (total_inval / total_steps * 100) if total_steps else 0.0,
        "records": records
    }

if __name__ == "__main__":
    main()
