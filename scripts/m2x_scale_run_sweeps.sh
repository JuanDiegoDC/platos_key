#!/bin/bash
# Block G GPU driver (exploratory, after Milestone 2): the 12 directed pairs under both scale variants, two workers
# on the one GPU (pairs are claimed with a directory, as in Block F). A worker starts no new pair once more than
# $CAP_START seconds of wall clock have passed since the first GPU step of the block (cap: 6 GPU-hours).
cd "$(dirname "$0")/.."
S=scripts/m2x_scale_step.sh; L=results/m2x/scale/logs; CAP_START=${CAP_START:-17400}   # 4 h 50 min
# pairs into Qwen first (hypothesis 1), then Qwen and Falcon as donors (hypothesis 2), then the rest
ALL="mistral-7b-v0.3__to__qwen2.5-7b gemma-2-9b__to__qwen2.5-7b falcon3-7b__to__qwen2.5-7b qwen2.5-7b__to__mistral-7b-v0.3 qwen2.5-7b__to__gemma-2-9b qwen2.5-7b__to__falcon3-7b falcon3-7b__to__mistral-7b-v0.3 falcon3-7b__to__gemma-2-9b mistral-7b-v0.3__to__falcon3-7b gemma-2-9b__to__falcon3-7b mistral-7b-v0.3__to__gemma-2-9b gemma-2-9b__to__mistral-7b-v0.3"
T0=$(date -d "$(grep -m1 '^START 0_repro' $L/gpu_time.log | awk '{print $3}')" +%s)
mkdir -p $L/claims
worker() {
  for p in $ALL; do
    [ -e results/m2x/scale/B_median_scale/$p/summary.json ] && continue
    if [ $(( $(date +%s) - T0 )) -gt $CAP_START ]; then echo "CAP worker stops before $p $(date -Is)" >> $L/gpu_time.log; return 0; fi
    mkdir $L/claims/$p 2>/dev/null || continue
    d=${p%%__to__*}; r=${p##*__to__}
    $S 2_sweep_$p python scripts/m2x_scale_sweep.py --donor $d --recipient $r --resume \
      || { echo "STOP 2 $p" >> $L/gpu_time.log; return 1; }
  done
}
worker & sleep 20; worker &
wait
n=$(ls results/m2x/scale/B_median_scale/*/summary.json 2>/dev/null | wc -l)
echo "SWEEPS_DONE pairs=$n $(date -Is)" >> $L/gpu_time.log
