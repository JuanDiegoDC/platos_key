#!/bin/bash
# Milestone 3 (Block H): run one named step, log START/END with wall seconds to results/m3_logs/gpu_time.log and
# its output to results/m3_logs/<name>.txt. Usage: m3_step.sh <name> <cmd...>
cd "$(dirname "$0")/.."
source ~/pkt_env.sh
L=results/m3_logs; mkdir -p $L
name=$1; shift
t=$(date +%s); echo "START $name $(date -Is)" >> $L/gpu_time.log
"$@" >> "$L/$name.txt" 2>&1; rc=$?
echo "END $name rc=$rc seconds=$(( $(date +%s) - t ))" >> $L/gpu_time.log
exit $rc
