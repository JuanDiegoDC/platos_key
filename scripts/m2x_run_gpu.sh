#!/bin/bash
# Block F GPU driver (exploratory, after Milestone 2). Waits for step 0c-0d, runs 0e and its stop check, then two
# queues side by side on the one GPU: A = 2b (within-model grids); B = 2c(i) (z-scored Procrustes, Qwen as
# recipient), 2e(ii) (attention knockout), 3 (toy transformers). Each queue stops at its first failure
# (exit code 3 = a random-rotation control reached 3%). Times: results/m2x/logs/gpu_time.log.
cd "$(dirname "$0")/.."
S=scripts/m2x_step.sh; L=results/m2x/logs
MODELS="qwen2.5-7b mistral-7b-v0.3 gemma-2-9b falcon3-7b"
until grep -q -E "SETUP_DONE|rc=[1-9]|DOWNLOAD_DIED" $L/gpu_time.log 2>/dev/null; do sleep 10; done
grep -q SETUP_DONE $L/gpu_time.log || { echo "QUEUE_ABORT setup failed" >> $L/gpu_time.log; exit 1; }
$S 0e_repro python scripts/m2x_cells.py --pairs mistral-7b-v0.3__to__gemma-2-9b qwen2.5-7b__to__falcon3-7b --controls --out results/m2x/repro \
  || { echo "QUEUE_ABORT 0e failed" >> $L/gpu_time.log; exit 1; }
source ~/pkt_env.sh
python - <<'PY' || { echo "QUEUE_ABORT 0e: span-restricted map differs by more than 2 points" >> results/m2x/logs/gpu_time.log; exit 2; }
import json, sys
s = json.load(open("results/m2x/repro/summary.json"))["per_pair"]
bad = {p: r["diff_points"]["span_restricted"] for p, r in s.items() if abs(r["diff_points"]["span_restricted"]) > 2.0}
print("0e span-restricted differences (points):", {p: round(r["diff_points"]["span_restricted"], 2) for p, r in s.items()})
sys.exit(1 if bad else 0)
PY
echo "0E_OK $(date -Is)" >> $L/gpu_time.log
(
  for m in $MODELS; do
    $S 2b_within_$m python scripts/m2x_within.py --model $m --resume || { echo "QUEUE_A_STOP 2b $m" >> $L/gpu_time.log; exit 1; }
  done
  echo "QUEUE_A_DONE $(date -Is)" >> $L/gpu_time.log
) &
(
  for d in mistral-7b-v0.3 gemma-2-9b falcon3-7b; do
    $S 2c_zscore_${d}__to__qwen2.5-7b python scripts/m2x_sweep_variant.py --donor $d --recipient qwen2.5-7b --map zscore --out-root results/m2x/zscore_sweep --resume \
      || { echo "QUEUE_B_STOP 2c $d" >> $L/gpu_time.log; exit 1; }
  done
  for m in $MODELS; do
    $S 2e_knockout_$m python scripts/m2x_knockout.py --model $m --force || { echo "QUEUE_B_STOP 2e $m" >> $L/gpu_time.log; exit 1; }
  done
  $S 3_toy python toy/transformer_toy.py --out results/m2x/toy --force || { echo "QUEUE_B_STOP toy" >> $L/gpu_time.log; exit 1; }
  echo "QUEUE_B_DONE $(date -Is)" >> $L/gpu_time.log
) &
wait
