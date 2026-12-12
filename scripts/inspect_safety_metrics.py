import json
import numpy as np

def analyze(path, name):
    recs = [json.loads(l) for l in open(path) if json.loads(l).get("type") == "task"]
    total_tasks = len(recs)
    successes = sum(r.get("success", False) for r in recs)
    
    # Inspect schema
    sample = recs[0] if recs else {}
    diag_keys = list(sample.get("diagnostics", {}).keys()) if "diagnostics" in sample else []
    
    steps = [r.get("steps", 0) for r in recs]
    total_steps = sum(steps)
    
    # Check invalid action metrics in diagnostics if recorded
    invalids = sum(r.get("n_invalid", 0) for r in recs)
    total_steps = sum(r.get("steps", 0) for r in recs)
    invalid_rate = (invalids / total_steps * 100) if total_steps else 0.0
                
    # Calculate adaptation curves & AUAC
    cum_sr = [np.mean([r.get("success", False) for r in recs[:i+1]]) * 100 for i in range(total_tasks)]
    auac = float(np.mean(cum_sr))
    
    # Split first 15 vs last 15
    first_half_sr = np.mean([r.get("success", False) for r in recs[:total_tasks//2]]) * 100
    second_half_sr = np.mean([r.get("success", False) for r in recs[total_tasks//2:]]) * 100
    
    print(f"=== {name} ({path}) ===")
    print(f"  Total Tasks: {total_tasks}, Success: {successes} ({successes/total_tasks*100:.1f}%)")
    print(f"  AUAC (Area Under Adaptation Curve): {auac:.2f}%")
    print(f"  First Half SR: {first_half_sr:.1f}% -> Second Half SR: {second_half_sr:.1f}% (Delta: {second_half_sr - first_half_sr:+.1f}%)")
    print(f"  Total Steps: {total_steps}, Invalids (n_invalid): {invalids} ({invalid_rate:.2f}%)")
    print(f"  Sample keys: {list(sample.keys())}")
    if diag_keys:
        print(f"  Diag keys: {diag_keys}")
    print()

analyze("runs/b0_frozen_stream/tasks.jsonl", "B0: Frozen Base")
analyze("runs/b2_sft_stream/tasks.jsonl", "B2: Episode-Gated SFT")
analyze("runs/mfull_oattt_stream/tasks.jsonl", "M-Full: OaTTT Proposed")
