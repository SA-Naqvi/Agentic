"""Synchronize `docs/RUNS_ARCHIVE.md` automated telemetry table across all `runs/*`.

Enforces AGENTS.md Rule 1: run after every experiment (positive or negative) so every
run directory under `runs/` has an up-to-date flame-graph profile and Markdown row.
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.profile_flamegraph import profile_run

START_TAG = "<!-- AUTO_RUN_SUMMARY_START -->"
END_TAG = "<!-- AUTO_RUN_SUMMARY_END -->"
ARCHIVE_PATH = os.path.join("docs", "RUNS_ARCHIVE.md")


def sync() -> int:
    rows = []
    for d in sorted(glob.glob("runs/*")):
        if not os.path.isdir(d):
            continue
        audit_p = os.path.join(d, "profile", "token_audit.json")
        audit = json.load(open(audit_p, encoding="utf-8")) if os.path.exists(audit_p) else profile_run(d)
        if audit is None:
            continue
        wd = audit["waste_diagnostics"]
        wc = audit["wall_clock_sec"]
        rname = audit["run_name"]
        fg_link = f"[tokens](../runs/{rname}/profile/flamegraph_tokens.html) / [time](../runs/{rname}/profile/flamegraph_time.html)"
        rows.append(
            f"| `{rname}` | {audit['n_tasks']} | {audit['tsr_pct']:.2f}% | "
            f"{audit['grand_total_tokens']:,} ({audit['tokens_per_task']:,}/task) | "
            f"{wd['teacher_credit_overhead_pct']:.1f}% | {wd['rollout_detour_or_invalid_pct']:.1f}% | "
            f"{wc['total_sec']:.1f}s | {fg_link} |"
        )

    table_md = "\n".join([
        START_TAG,
        "| Run Directory | $N$ | TSR (%) | Est. Total Tokens (Per Task) | Teacher Credit Overhead | Detour/Invalid Rollout Share | Total Wall Time | Interactive Flame Graphs |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *rows,
        END_TAG,
    ])

    if os.path.exists(ARCHIVE_PATH):
        content = open(ARCHIVE_PATH, encoding="utf-8").read()
        if START_TAG in content and END_TAG in content:
            pre = content.split(START_TAG)[0]
            post = content.split(END_TAG)[1]
            new_content = pre + table_md + post
        else:
            new_content = content.rstrip() + "\n\n" + table_md + "\n"
        with open(ARCHIVE_PATH, "w", encoding="utf-8") as f:
            f.write(new_content)
    return len(rows)


if __name__ == "__main__":
    n = sync()
    print(f"Synchronized {n} profiled runs into {ARCHIVE_PATH}")
