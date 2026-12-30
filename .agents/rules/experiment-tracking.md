---
description: Mandatory post-run experiment logging, negative-result archiving, and token flame-graph profiling rule for OaTTT.
---

# Post-Run Tracking & Flame Graph Rule

1. **Every Run Must Be Logged:** Whenever any script produces or updates data under `runs/`, immediately run:
   ```powershell
   python scripts/profile_flamegraph.py --run <run_path>
   python scripts/sync_run_docs.py
   ```
   and update both `progress.md` and `docs/RUNS_ARCHIVE.md` with interpretation notes.
2. **Preserve Negative Results:** Never discard or hide negative experimental results (e.g., `TSR` drops, `0%` pivot accuracy, early-stream AUAC dips, or context saturation). Record them in `docs/RUNS_ARCHIVE.md` under **Negative Results & Diagnostic Lessons**—they provide critical evidence for ablations and boundary conditions.
3. **Run Unit Tests After Code Edits:** Always verify `pytest -q` passes after modifying `oattt/` or `scripts/`.
4. **Mandatory Git Commit & Push:** Every time you make a code/config/doc change or an experimental run finishes, create a meaningful, scoped Git commit (`feat(...)`, `fix(...)`, `docs(...)`, `exp(runs): ...`) and run `git push` so the repository maintains a clean, complete version history.
