#!/bin/bash
# Milestone 2, steps 06-10 on the included pairs and step 11 over all 12 (Registration 2). Run after
# scripts/05b_gate1b.py: the label (confirmatory if Gate 1b passed, exploratory if it failed) and the included
# pairs are read from results/m2_gate1b/gate1b.json. Maps are refitted on the GPU with the sweep's completion seed.
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
L=results/m2_logs; A=results/m2_analysis; CFG=configs/m2_sweep.yaml; UE=results/m2_unembed; G=results/m2_gate1b/gate1b.json
PY=.venv/bin/python
LABEL=$($PY -c "import json; print(json.load(open('$G'))['label_for_P1_to_P5'])") || exit 1
PAIRS=$($PY -c "import json; print(' '.join(json.load(open('$G'))['included']['included']))") || exit 1
ALL=$($PY -c "import sys; sys.path.insert(0, 'src'); from pkt.evaluate import milestone2_pair_names as f; print(' '.join(f()))") || exit 1
echo "ANALYSES label=$LABEL included: $PAIRS" >> $L/gpu_time.log
step() {  # name logfile cmd...
  local t=$(date +%s); echo "START $1 $(date -Is)" >> $L/gpu_time.log
  "${@:3}" > "$2" 2>&1; local rc=$?
  echo "END $1 rc=$rc seconds=$(( $(date +%s) - t ))" >> $L/gpu_time.log
  [ $rc -eq 0 ] || { echo "FAILED $1, see $2" | tee -a $L/gpu_time.log; exit 1; }
}
for p in $PAIRS; do
  d=${p%%__to__*}; r=${p##*__to__}
  step "06 $p" $L/log_06_$p.txt $PY scripts/06_p1_profiles.py --config $CFG --label $LABEL --donor $d --recipient $r --out-root $A/p1
  step "07 $p" $L/log_07_$p.txt $PY scripts/07_p2_predictors.py --config $CFG --label $LABEL --donor $d --recipient $r --out-root $A/p2 --unembed-run $UE --device cuda
  step "08 $p" $L/log_08_$p.txt $PY scripts/08_p3_tail.py --config $CFG --label $LABEL --donor $d --recipient $r --out-root $A/p3 --unembed-run $UE --device cuda
  step "09 $p" $L/log_09_$p.txt $PY scripts/09_p4_rotation.py --config $CFG --label $LABEL --donor $d --recipient $r --out-root $A/p4 --device cuda
  step "10 $p" $L/log_10_$p.txt $PY scripts/10_p5_peaks.py --config $CFG --label $LABEL --donor $d --recipient $r --out-root $A/p5
done
step "11 decisions" $L/log_11.txt $PY scripts/11_decisions.py --config $CFG --label $LABEL --pairs $ALL --analysis-root $A --out results/m2_decisions
echo "ANALYSES_DONE $(date -Is)" >> $L/gpu_time.log
