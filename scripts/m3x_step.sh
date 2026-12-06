#!/bin/bash
# Block I: run one named step, log START/END with wall seconds to results/m3x_logs/gpu_time.log and its output to
# results/m3x_logs/<name>.txt. Usage: m3x_step.sh <name> <cmd...>   (same as scripts/m3_step.sh, other log directory)
cd "$(dirname "$0")/.."
source ~/pkt_env.sh
L=results/m3x_logs; mkdir -p $L
name=$1; shift
t=$(date +%s); echo "START $name $(date -Is)" >> $L/gpu_time.log
"$@" >> "$L/$name.txt" 2>&1; rc=$?
echo "END $name rc=$rc seconds=$(( $(date +%s) - t ))" >> $L/gpu_time.log
exit $rc
