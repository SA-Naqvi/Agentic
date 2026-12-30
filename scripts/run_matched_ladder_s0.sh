#!/usr/bin/env bash
# Matched 1-Seed (seed=0, order_seed=0) hf_peft NF4 ALFWorld Ladder (Resumable!)
# Skips any run that already completed N_TASKS records in tasks.jsonl.
# Enforces AGENTS.md: profiles token/time flame graphs and syncs docs/RUNS_ARCHIVE.md after EVERY run.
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
  echo "[START] $(date -Iseconds) | run_name=${rname} | cfg=${cfg}"
  echo "=================================================================="
  python scripts/run_stream.py --config "${cfg}" "run_name=${rname}" "${COMMON[@]}" "$@"
  bash scripts/post_run_hook.sh "runs/${rname}"
  echo "[DONE]  $(date -Iseconds) | Profiled, archived & pushed runs/${rname}"
}

# 1. Matched NF4 B0 Frozen
run_and_log configs/method/b0_frozen.yaml "b0_frozen_hf_s0_n${N_TASKS}"

# 2. Matched NF4 B1b Similarity-Retrieved Memory
run_and_log configs/method/b1_retrieved.yaml "b1_retrieved_hf_s0_n${N_TASKS}"

# 3. Matched NF4 B2 Episode-Gated SFT
if [[ "${N_TASKS}" == "30" && -f "runs/b2_sft_stream/tasks.jsonl" ]]; then
  echo "[SKIP] runs/b2_sft_stream already exists on identical hf_peft Qwen/Qwen3-4B seed=0 order_seed=0 N=30"
else
  run_and_log configs/method/b2_episode_gate.yaml "b2_sft_hf_s0_n${N_TASKS}" "train.steps_per_task=1"
fi

# 4. Matched NF4 B2b Trajectory-Level Online REINFORCE
run_and_log configs/method/b2_reinforce.yaml "b2_reinforce_hf_s0_n${N_TASKS}"

# 5. Matched NF4 M-Full Execution-Grounded OaTTT (stream_anchor + exec_pivot + exec_redundancy + KL)
run_and_log configs/method/mfull_exec.yaml "mfull_exec_hf_s0_n${N_TASKS}"

echo "=================================================================="
echo "ALL 1-SEED MATCHED HF_PEFT LADDER RUNS COMPLETE"
echo "=================================================================="
