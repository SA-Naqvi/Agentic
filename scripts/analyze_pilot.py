"""Compute the five pilot measurements + the pre-registered decision gate from pilot.jsonl.

    python scripts/analyze_pilot.py --run runs/pilot [--m 3] [--q 0.3]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oattt.credit.gate import argmax, conservative_cut  # noqa: E402
from oattt.credit.stream_anchor import anchor_hit_rate  # noqa: E402
from oattt.metrics.credit_quality import (decision_gate, redundancy_judge_quality,  # noqa: E402
                                          redundant_fraction, tstar_accuracy, valid_prefix_yield)
from oattt.utils.logging import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/pilot")
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--q", type=float, default=0.3)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    g = cfg.get("pilot", {}).get("gate", {})
    recs = sorted(read_jsonl(os.path.join(a.run, "pilot.jsonl")), key=lambda r: r["i"])
    succ = [r for r in recs if r["success"]]
    fail = [r for r in recs if not r["success"]]

    m: dict = {"n": len(recs), "base_success": len(succ) / max(1, len(recs))}
    # 1. valid-prefix yield
    m["valid_prefix_yield"] = valid_prefix_yield([(r["oracle"]["tstar"], r["steps"]) for r in fail])
    # 2. teacher t* accuracy (argmax and conservative cut)
    pairs_arg, pairs_cut = [], []
    for r in fail:
        ts, p = r["oracle"]["tstar"], r.get("teacher_pivot_p")
        if ts is None or not p:
            continue
        pairs_arg.append((argmax(p), ts))
        pairs_cut.append((conservative_cut(p, a.q), ts))
    m["tstar_accuracy"] = tstar_accuracy(pairs_arg)
    m["tstar_accuracy_conservative_cut"] = tstar_accuracy(pairs_cut)
    # 3. redundant fraction
    m["redundant_fraction"] = redundant_fraction([r["oracle"]["redundant"] for r in succ])
    # 4. anchor hit rate (stream order = r["i"])
    keys = [[t["state_key"] for t in r["turns"]] for r in recs]
    m["anchor_hit_rate"] = anchor_hit_rate(keys, a.m)
    m["anchor_hit_rate_by_m"] = {k: anchor_hit_rate(keys, k) for k in (2, 3, 5)}
    # 5. redundancy-judge quality
    py, orc = [], []
    for r in succ:
        if r.get("teacher_p_yes"):
            py += r["teacher_p_yes"]
            orc += r["oracle"]["redundant"]
    m["redundancy_judge"] = redundancy_judge_quality(py, orc)
    m["oracle_tstar_found"] = sum(r["oracle"]["tstar"] is not None for r in fail) / max(1, len(fail))
    m["decision_gate"] = decision_gate(m, g.get("anchor_min", 0.2), g.get("safe_min", 0.6),
                                       g.get("motivation_min", 0.15))
    out = os.path.join(a.run, "pilot_summary.json")
    json.dump(m, open(out, "w"), indent=2)
    print(json.dumps(m, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
