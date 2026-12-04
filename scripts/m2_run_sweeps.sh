#!/bin/bash
# Milestone 2, step 04 for the given directed pairs ("donor__to__recipient" ...), in order (Registration 2,
# confirmatory). After each pair the pipeline stop checks run (scripts/m2_check_sweep.py: random-rotation control
# reaching 3%, or self-swap under 10% at every recipient layer); a failure or a stop ends the loop.
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
L=results/m2_logs; mkdir -p $L
for p in "$@"; do
  d=${p%%__to__*}; r=${p##*__to__}; t=$(date +%s)
  echo "START 04 $p $(date -Is)" >> $L/gpu_time.log
  .venv/bin/python scripts/04_sweep.py --config configs/m2_sweep.yaml --donor $d --recipient $r --device cuda --resume >> $L/log_04_$p.txt 2>&1
  rc=$?
  echo "END 04 $p rc=$rc seconds=$(( $(date +%s) - t ))" >> $L/gpu_time.log
  [ $rc -eq 0 ] || { echo "FAILED 04 $p, see $L/log_04_$p.txt" | tee -a $L/gpu_time.log; exit 1; }
  .venv/bin/python scripts/m2_check_sweep.py $p >> $L/gpu_time.log 2>&1 || { echo "STOPPED after $p" | tee -a $L/gpu_time.log; exit 3; }
done
echo "SWEEPS_DONE $* $(date -Is)" >> $L/gpu_time.log
