#!/usr/bin/env bash
# Deterministic Greedy (llm.temperature=0.0) Matched G=1 NF4 Benchmark (Resumable)
# Eliminates temperature=0.7 PRNG desynchronization noise (NR-14) so 100% of trajectory differences
# come strictly from memory or online LoRA weight updates.
# Auto-profiles flame graphs, updates docs/RUNS_ARCHIVE.md, commits, and pushes to Git after EACH run.
set -euo pipefail

cd /mnt/c/Agentic/project
source ~/oattt-venv/bin/activate
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

N_TASKS="${1:-30}"
MODEL="${2:-Qwen/Qwen3-4B}"

COMMON=(
  "seed=0"
  "stream.order_seed=0"
  "stream.n_tasks=${N_TASKS}"
  "llm.backend=hf_peft"
  "llm.model_name=${MODEL}"
  "llm.temperature=0.0"
  "oracle.enabled=false"
  "env.data_dir=${ALFWORLD_DATA}"
)

run_and_log() {
  local cfg="$1"
  local rname="$2"
  shift 2
  local tfile="runs/${rname}/tasks.jsonl"
  if [[ -f "${tfile}" ]]; then
    local done_n
    done_n=$(wc -l < "${tfile}" | tr -d ' ')
    if [[ "${done_n}" -ge "${N_TASKS}" ]]; then
      echo "[SKIP] runs/${rname} already completed (${done_n}/${N_TASKS} tasks)."
      return 0
    else
      echo "[CLEAN] Incomplete runs/${rname} (${done_n}/${N_TASKS} tasks) -> restarting cleanly."
      rm -rf "runs/${rname}"
    fi
  fi
  echo "=================================================================="
  echo "[START] $(date -Iseconds) | run_name=${rname} | cfg=${cfg} | temperature=0.0"
  echo "=================================================================="
  python scripts/run_stream.py --config "${cfg}" "run_name=${rname}" "${COMMON[@]}" "$@"
  bash scripts/post_run_hook.sh "runs/${rname}"
  echo "[DONE]  $(date -Iseconds) | Profiled, archived & pushed runs/${rname}"
}

# 1. Deterministic Greedy Frozen Base (ReAct, t=0.0)
run_and_log configs/method/b0_frozen.yaml "b0_frozen_t0_hf_s0_n${N_TASKS}"

# 2. Deterministic Greedy BM25 Retrieved Episodic Memory (ExpeL/Reflexion, t=0.0)
run_and_log configs/method/b1_retrieved.yaml "b1_retrieved_t0_hf_s0_n${N_TASKS}"

# 3. Deterministic Greedy OaTTT v3 (Action-Only KL-SD + Epistemic-Safe Filter + High-KL Gate, t=0.0)
run_and_log configs/method/mfull_exec_v3.yaml "mfull_exec_v3_t0_hf_s0_n${N_TASKS}"

echo "=================================================================="
echo "ALL DETERMINISTIC (TEMPERATURE=0.0) MATCHED HF_PEFT RUNS COMPLETE"
echo "=================================================================="
