#!/bin/bash
# Milestone 2, steps 02 -> 02b -> 03 -> 03b for the four models (Registration 2, confirmatory). Stops at the first failure.
# Times go to results/m2_logs/gpu_time.log (START/END lines, seconds).
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
L=results/m2_logs; mkdir -p $L
MODELS="qwen2.5-7b mistral-7b-v0.3 gemma-2-9b falcon3-7b"
step() {  # name logfile cmd...
  local t=$(date +%s); echo "START $1 $(date -Is)" >> $L/gpu_time.log
  "${@:3}" > "$2" 2>&1; local rc=$?
  echo "END $1 rc=$rc seconds=$(( $(date +%s) - t ))" >> $L/gpu_time.log
  [ $rc -eq 0 ] || { echo "FAILED $1, see $2" | tee -a $L/gpu_time.log; exit 1; }
}
for m in $MODELS; do
  step "02 $m" $L/log_02_$m.txt .venv/bin/python scripts/02_recall_filter.py --config configs/m2_recall.yaml --model $m --device cuda
done
step "02b pair counts" $L/log_02b.txt .venv/bin/python scripts/02b_pair_counts.py --config configs/m2_recall.yaml
for m in $MODELS; do
  step "03 $m" $L/log_03_$m.txt .venv/bin/python scripts/03_extract_keys.py --config configs/m2_keys.yaml --model $m --device cuda
  step "03b $m" $L/log_03b_$m.txt .venv/bin/python scripts/03b_unembed.py --config configs/m2_keys.yaml --model $m --out-root results/m2_unembed
done
echo "MODELS_DONE $(date -Is)" >> $L/gpu_time.log
