"""Figures and tables from logged JSONL only (§5 Phase 5).

    python scripts/make_figures.py --runs runs/* --out figures
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oattt.metrics.stream_metrics import forgetting, running_mean, stream_summary  # noqa: E402
from oattt.utils.logging import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=glob.glob("runs/*"))
    ap.add_argument("--out", default="figures")
    ap.add_argument("--window", type=int, default=50)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    by_method = defaultdict(list)
    rows = []
    for rd in a.runs:
        tp = os.path.join(rd, "tasks.jsonl")
        if not os.path.exists(tp):
            continue
        cfg = json.load(open(os.path.join(rd, "config.json")))
        recs = [r for r in read_jsonl(tp) if r.get("type") == "task"]
        pp = os.path.join(rd, "probes.jsonl")
        probes = [r for r in read_jsonl(pp) if r.get("type") == "probe"] if os.path.exists(pp) else []
        s = {"run": os.path.basename(rd), "method": cfg.get("method"), "seed": cfg["seed"],
             "order": cfg["stream"]["order_seed"], **stream_summary(recs, a.window), **forgetting(probes)}
        rows.append(s)
        by_method[cfg.get("method")].append(running_mean([r["success"] for r in recs], a.window))
    json.dump(rows, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    for r in rows:
        print(r)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: wrote summary.json only")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, curves in sorted(by_method.items()):
        n = min(len(c) for c in curves)
        mean = [sum(c[i] for c in curves) / len(curves) for i in range(n)]
        ax.plot(range(1, n + 1), mean, label=f"{m} (n={len(curves)})")
    ax.set_xlabel("task index in stream")
    ax.set_ylabel(f"success (running mean, w={a.window})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "stream_success.png"), dpi=150)
    print(f"wrote {a.out}/stream_success.png")


if __name__ == "__main__":
    main()
