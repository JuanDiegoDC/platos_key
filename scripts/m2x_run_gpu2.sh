#!/bin/bash
# Block F GPU driver, second part (exploratory, after Milestone 2). Two workers share the one GPU:
#   worker 1 waits for queue A of m2x_run_gpu.sh (2b), runs 2a (selection test, needs 1d's cells), then takes 2d pairs;
#   worker 2 waits for queue B (2c, 2e, toy), then takes 2d pairs.
# 2d = span-restricted map over the full grid, lowest priority: a worker starts no new pair once the GPU has been
# busy for more than $CAP_START seconds of wall clock since the first GPU step of the block (cap: 10 GPU-hours).
# When all 12 pairs are done, 1c and 1d are repeated on those surfaces.
cd "$(dirname "$0")/.."
S=scripts/m2x_step.sh; L=results/m2x/logs; CAP_START=${CAP_START:-30600}   # 8.5 h
ALL=$(.venv/bin/python -c "import sys; sys.path.insert(0, 'src'); from pkt.evaluate import milestone2_pair_names as f; print(' '.join(f()))")
T0=$(date -d "$(grep -m1 '^START 0c_tests_realmodel' $L/gpu_time.log | awk '{print $3}')" +%s)
mkdir -p $L/claims
worker() {  # $1 = marker to wait for
  until grep -q "$1" $L/gpu_time.log; do sleep 15; done
  if [ "$2" = with2a ]; then
    $S 2a_selection python scripts/m2x_cells.py --pairs $ALL --cells-json results/m2x/templates/selected_cells.json --out results/m2x/selection --force \
      || { echo "STOP 2a" >> $L/gpu_time.log; return 1; }
    echo "2A_DONE $(date -Is)" >> $L/gpu_time.log
  fi
  for p in $ALL; do
    [ -e results/m2x/span_sweep/$p/summary.json ] && continue
    if [ $(( $(date +%s) - T0 )) -gt $CAP_START ]; then echo "2D_CAP worker stops before $p $(date -Is)" >> $L/gpu_time.log; return 0; fi
    mkdir $L/claims/$p 2>/dev/null || continue
    d=${p%%__to__*}; r=${p##*__to__}
    $S 2d_span_$p python scripts/m2x_sweep_variant.py --donor $d --recipient $r --map span --out-root results/m2x/span_sweep --resume \
      || { echo "STOP 2d $p" >> $L/gpu_time.log; return 1; }
  done
}
worker QUEUE_A_DONE with2a & worker QUEUE_B_DONE no2a &
wait
n=$(ls results/m2x/span_sweep/*/summary.json 2>/dev/null | wc -l)
if [ "$n" = 12 ]; then
  $S cpu_step1_span python scripts/m2x_cpu.py symmetry --sweep-root results/m2x/span_sweep --name symmetry_span
  $S cpu_step1_span python scripts/m2x_cpu.py templates --sweep-root results/m2x/span_sweep --name templates_span
fi
echo "GPU2_DONE span_pairs=$n $(date -Is)" >> $L/gpu_time.log
