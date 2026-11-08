#!/usr/bin/env bash
# Phase 4: methods x 3 seeds x 3 stream orders (sequential: one GPU).
# usage: bash scripts/sweep.sh b2_episode_gate b3_sd_invalid m2_prefix_rescue
set -euo pipefail
METHODS=("$@")
for m in "${METHODS[@]}"; do
  for seed in 0 1 2; do
    for order in 0 1 2; do
      echo "=== $m seed=$seed order=$order ==="
      python scripts/run_stream.py --config "configs/method/$m.yaml" seed=$seed stream.order_seed=$order
    done
  done
done
