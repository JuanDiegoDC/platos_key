#!/bin/bash
# Milestone 3 (Registration 3), step 6: scripts/m3_sweep.py for the directed pairs given as arguments (default: all
# 12), one at a time. A pair with a finished map-A summary is skipped. Stops at the first non-zero exit code
# (3 = a random-map control reached 3%; 4 = self-swap under 10% at every recipient layer; anything else = a crash).
cd "$(dirname "$0")/.."
S=scripts/m3_step.sh; L=results/m3_logs
PAIRS="$@"
[ -n "$PAIRS" ] || PAIRS=$(source ~/pkt_env.sh; python -c "import sys; sys.path.insert(0,'src'); from pkt.m3 import milestone3_pair_names as f; print(' '.join(f()))")
for p in $PAIRS; do
  [ -e results/m3_sweep/A_outlier_excluded/$p/summary.json ] && continue
  d=${p%%__to__*}; r=${p##*__to__}
  $S 6_sweep_$p python scripts/m3_sweep.py --donor $d --recipient $r --resume || { echo "STOP 6 $p" >> $L/gpu_time.log; exit 1; }
done
echo "SWEEPS_DONE $(date -Is) pairs: $PAIRS" >> $L/gpu_time.log
