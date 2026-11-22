import json
import glob
import sys
import os

def eval_run(run_dir):
    task_file = os.path.join(run_dir, "tasks.jsonl")
    if not os.path.exists(task_file):
        print(f"File not found: {task_file}")
        return
    recs = [json.loads(line) for line in open(task_file, "r", encoding="utf-8") if json.loads(line).get("type") == "task"]
    if not recs:
        print("No task records found.")
        return
    
    succ = [r for r in recs if r["success"]]
    fail = [r for r in recs if not r["success"]]
    
    n = len(recs)
    n_succ = len(succ)
    tsr = (n_succ / n) * 100
    mean_steps_all = sum(r["steps"] for r in recs) / n
    mean_steps_succ = sum(r["steps"] for r in succ) / max(1, n_succ)
    total_invalids = sum(r["n_invalid"] for r in recs)
    total_steps = sum(r["steps"] for r in recs)
    inv_per_step = total_invalids / max(1, total_steps)
    
    # Running mean in windows of 10
    w = 10
    running = []
    for i in range(len(recs)):
        sub = recs[max(0, i - w + 1): i + 1]
        running.append(sum(r["success"] for r in sub) / len(sub))
        
    print(f"\n=======================================================")
    print(f"Run Directory: {run_dir}")
    print(f"Total Stream Tasks: {n}")
    print(f"Task Success Rate (TSR): {n_succ}/{n} ({tsr:.2f}%)")
    print(f"Mean Steps (All Episodes): {mean_steps_all:.2f}")
    print(f"Mean Steps (Successful Episodes): {mean_steps_succ:.2f}")
    print(f"Invalid Actions / Step: {inv_per_step:.4f}")
    print(f"Final Window-10 TSR: {running[-1]*100:.1f}%")
    print(f"=======================================================\n")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "runs/b0_frozen_stream"
    eval_run(path)
