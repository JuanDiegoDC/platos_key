#!/bin/bash
# Dress rehearsal steps 06-11 on the four M1 pairs (exploratory). Run after scripts/m1x_run_sweeps.sh.
# Usage: scripts/m1x_run_analyses.sh [pair ...]   (default: all four)
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
L=results/m1_exploratory
CFG=configs/m1x_sweep.yaml
UE=$L/unembed
PAIRS=${@:-"qwen2.5-1.5b__to__llama-3.2-3b granite-3.1-2b__to__llama-3.2-3b llama-3.2-3b__to__qwen2.5-1.5b llama-3.2-3b__to__granite-3.1-2b"}
step() {  # name logfile cmd...
  local t=$(date +%s); echo "START $1 $(date -Is)" >> $L/gpu_time.log
  "${@:3}" > "$2" 2>&1; local rc=$?
  echo "END $1 rc=$rc seconds=$(( $(date +%s) - t ))" >> $L/gpu_time.log
  [ $rc -eq 0 ] || { echo "FAILED $1, see $2"; exit 1; }
}
for p in $PAIRS; do
  d=${p%%__to__*}; r=${p##*__to__}
  step "06 $p" $L/log_06_$p.txt .venv/bin/python scripts/06_p1_profiles.py --config $CFG --donor $d --recipient $r --out-root $L/p1 --force
  step "07 $p" $L/log_07_$p.txt .venv/bin/python scripts/07_p2_predictors.py --config $CFG --donor $d --recipient $r --out-root $L/p2 --unembed-run $UE --force
  step "08 $p" $L/log_08_$p.txt .venv/bin/python scripts/08_p3_tail.py --config $CFG --donor $d --recipient $r --out-root $L/p3 --unembed-run $UE --force
  step "09 $p" $L/log_09_$p.txt .venv/bin/python scripts/09_p4_rotation.py --config $CFG --donor $d --recipient $r --out-root $L/p4 --force
  step "10 $p" $L/log_10_$p.txt .venv/bin/python scripts/10_p5_peaks.py --config $CFG --donor $d --recipient $r --out-root $L/p5 --force
done
step "11 decisions" $L/log_11.txt .venv/bin/python scripts/11_decisions.py --config $CFG --pairs $PAIRS --analysis-root $L --out $L/decisions --force
