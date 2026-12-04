#!/bin/bash
# Block F GPU driver, second part (exploratory, after Milestone 2): 2a (selection test, needs 1d's cells), then
# 2d (span-restricted map over the full grid, 12 pairs in two queues side by side), then 1c and 1d on those
# surfaces. Start after scripts/m2x_run_gpu.sh has finished. Usage: m2x_run_gpu2.sh [2a] [2d]
cd "$(dirname "$0")/.."
S=scripts/m2x_step.sh; L=results/m2x/logs
ALL=$(.venv/bin/python -c "import sys; sys.path.insert(0, 'src'); from pkt.evaluate import milestone2_pair_names as f; print(' '.join(f()))")
for part in "$@"; do
  if [ "$part" = 2a ]; then
    $S 2a_selection python scripts/m2x_cells.py --pairs $ALL --cells-json results/m2x/templates/selected_cells.json --out results/m2x/selection --force \
      || { echo "STOP 2a" >> $L/gpu_time.log; exit 1; }
    echo "2A_DONE $(date -Is)" >> $L/gpu_time.log
  fi
  if [ "$part" = 2d ]; then
    q() {  # one queue: pairs in order, stop at the first failure
      for p in "$@"; do
        d=${p%%__to__*}; r=${p##*__to__}
        $S 2d_span_$p python scripts/m2x_sweep_variant.py --donor $d --recipient $r --map span --out-root results/m2x/span_sweep --resume \
          || { echo "STOP 2d $p" >> $L/gpu_time.log; return 1; }
      done
    }
    set -- $ALL
    q $1 $2 $3 $4 $5 $6 & q $7 $8 $9 ${10} ${11} ${12} &
    wait
    n=$(ls results/m2x/span_sweep/*/summary.json 2>/dev/null | wc -l)
    if [ "$n" = 12 ]; then
      $S cpu_step1_span python scripts/m2x_cpu.py symmetry --sweep-root results/m2x/span_sweep --name symmetry_span
      $S cpu_step1_span python scripts/m2x_cpu.py templates --sweep-root results/m2x/span_sweep --name templates_span
    fi
    echo "2D_DONE pairs=$n $(date -Is)" >> $L/gpu_time.log
  fi
done
