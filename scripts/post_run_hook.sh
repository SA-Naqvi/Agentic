#!/usr/bin/env bash
# Reusable post-run hook enforcing AGENTS.md Rule 1 (Flame Graph + Doc Sync + Git Commit & Push).
# Never aborts the outer multi-run training script if git push/auth encounters a transient issue,
# and uses Windows git.exe when inside WSL2 so Windows Git Credential Manager authenticates seamlessly.
set -uo pipefail

RUN_DIR="$1"
RNAME="$(basename "${RUN_DIR}")"

cd /mnt/c/Agentic/project || exit 0
python scripts/profile_flamegraph.py --run "${RUN_DIR}" || echo "[WARN] profile_flamegraph failed on ${RUN_DIR}"
python scripts/sync_run_docs.py || echo "[WARN] sync_run_docs failed"

TSR="$(python -c "import json; a=json.load(open('${RUN_DIR}/profile/token_audit.json')); print(f\"{a['tsr_pct']}% ({a['n_success']}/{a['n_tasks']})\")" 2>/dev/null || echo "done")"

if command -v git.exe >/dev/null 2>&1; then
  GIT_BIN="git.exe"
else
  GIT_BIN="git"
fi

${GIT_BIN} add "${RUN_DIR}" docs/RUNS_ARCHIVE.md runs/token_comparison.json 2>/dev/null || ${GIT_BIN} add "${RUN_DIR}" docs/RUNS_ARCHIVE.md || true
if ! ${GIT_BIN} diff --cached --quiet 2>/dev/null; then
  ${GIT_BIN} commit -m "exp(runs): archive ${RNAME} [TSR ${TSR}] with token/time flame graphs" || echo "[WARN] git commit skipped"
  GIT_TERMINAL_PROMPT=0 ${GIT_BIN} push origin main || echo "[WARN] git push skipped (commit saved locally)"
fi
exit 0
