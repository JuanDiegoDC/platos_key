#!/bin/bash
# Milestone 3 (Registration 3), step 5: 02 (recall) for the four models, 02b (pair counts), 03 (keys). Stops at the
# first failure. Times go to results/m3_logs/gpu_time.log through scripts/m3_step.sh.
cd "$(dirname "$0")/.."
S=scripts/m3_step.sh
MODELS="llama-3.1-8b olmo-2-7b deepseek-7b qwen3-8b"
for m in $MODELS; do
  $S 5_02_$m python scripts/02_recall_filter.py --config configs/m3_recall.yaml --model $m --device cuda || exit 1
done
$S 5_02b python scripts/02b_pair_counts.py --config configs/m3_recall.yaml || exit 1
for m in $MODELS; do
  $S 5_03_$m python scripts/03_extract_keys.py --config configs/m3_keys.yaml --model $m --device cuda || exit 1
done
echo "MODELS_DONE $(date -Is)" >> results/m3_logs/gpu_time.log
