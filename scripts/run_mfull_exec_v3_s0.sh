#!/usr/bin/env bash
# Matched 1-Seed (seed=0, order_seed=0, N=30) hf_peft NF4 Verification for mfull_exec_v3
# Tests Epistemic-Safe Action-Boundary Selective TTT against B0_Frozen_NF4 (56.67%) & B1_Retrieved (53.33%).
set -euo pipefail

cd /mnt/c/Agentic/project
source ~/oattt-venv/bin/activate
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

N_TASKS="${1:-30}"
MODEL="${2:-Qwen/Qwen3-4B}"
RNAME="mfull_exec_v3_hf_s0_n${N_TASKS}"

echo "=================================================================="
echo "[START] $(date -Iseconds) | run_name=${RNAME} | cfg=configs/method/mfull_exec_v3.yaml"
echo "=================================================================="

python scripts/run_stream.py \
  --config configs/method/mfull_exec_v3.yaml \
  "run_name=${RNAME}" \
  "seed=0" \
  "stream.order_seed=0" \
  "stream.n_tasks=${N_TASKS}" \
  "llm.backend=hf_peft" \
  "llm.model_name=${MODEL}" \
  "oracle.enabled=false" \
  "env.data_dir=${ALFWORLD_DATA}"

bash scripts/post_run_hook.sh "runs/${RNAME}"

echo "=================================================================="
echo "[DONE]  $(date -Iseconds) | Profiled & archived runs/${RNAME}"
echo "=================================================================="
