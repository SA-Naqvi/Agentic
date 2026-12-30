#!/usr/bin/env bash
# Reusable post-run hook enforcing AGENTS.md Rule 1 (Flame Graph + Doc Sync + Git Commit & Push)
set -euo pipefail

RUN_DIR="$1"
RNAME="$(basename "${RUN_DIR}")"

cd /mnt/c/Agentic/project
python scripts/profile_flamegraph.py --run "${RUN_DIR}"
python scripts/sync_run_docs.py

TSR="$(python -c "import json; a=json.load(open('${RUN_DIR}/profile/token_audit.json')); print(f\"{a['tsr_pct']}% ({a['n_success']}/{a['n_tasks']})\")" 2>/dev/null || echo "done")"

git add "${RUN_DIR}" docs/RUNS_ARCHIVE.md runs/token_comparison.json 2>/dev/null || git add "${RUN_DIR}" docs/RUNS_ARCHIVE.md
if ! git diff --cached --quiet; then
  git commit -m "exp(runs): archive ${RNAME} [TSR ${TSR}] with token/time flame graphs"
  git push || echo "[WARN] git push failed (check network/credentials); commit saved locally."
fi
