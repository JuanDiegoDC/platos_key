#!/bin/bash
# Block G GPU driver, second part (exploratory, after Milestone 2). The first driver stopped a worker when
# qwen→falcon ran out of GPU memory next to qwen→gemma (Gemma as recipient needs about 26 GB with the map caches).
# This driver waits for the running qwen→gemma sweep, then runs the pairs whose recipient is not Gemma two at a
# time and the two remaining pairs into Gemma one at a time. Same cap guard as the first driver.
cd "$(dirname "$0")/.."
S=scripts/m2x_scale_step.sh; L=results/m2x/scale/logs; CAP_START=${CAP_START:-17400}
PAR="qwen2.5-7b__to__falcon3-7b falcon3-7b__to__mistral-7b-v0.3 mistral-7b-v0.3__to__falcon3-7b gemma-2-9b__to__falcon3-7b gemma-2-9b__to__mistral-7b-v0.3"
SEQ="falcon3-7b__to__gemma-2-9b mistral-7b-v0.3__to__gemma-2-9b"
T0=$(date -d "$(grep -m1 '^START 0_repro' $L/gpu_time.log | awk '{print $3}')" +%s)
mkdir -p $L/claims2
worker() {
  for p in $1; do
    [ -e results/m2x/scale/B_median_scale/$p/summary.json ] && continue
    if [ $(( $(date +%s) - T0 )) -gt $CAP_START ]; then echo "CAP worker stops before $p $(date -Is)" >> $L/gpu_time.log; return 0; fi
    mkdir $L/claims2/$p 2>/dev/null || continue
    d=${p%%__to__*}; r=${p##*__to__}
    $S 2_sweep_$p python scripts/m2x_scale_sweep.py --donor $d --recipient $r --resume \
      || { echo "STOP 2 $p" >> $L/gpu_time.log; return 1; }
  done
}
until grep -q "^END 2_sweep_qwen2.5-7b__to__gemma-2-9b" $L/gpu_time.log; do sleep 15; done
worker "$PAR" & sleep 20; worker "$PAR" &
wait
worker "$SEQ"
n=$(ls results/m2x/scale/B_median_scale/*/summary.json 2>/dev/null | wc -l)
echo "SWEEPS2_DONE pairs=$n $(date -Is)" >> $L/gpu_time.log
