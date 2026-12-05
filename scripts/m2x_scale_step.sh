#!/bin/bash
# Block G (exploratory, after Milestone 2): run one named step, log START/END with wall seconds to
# results/m2x/scale/logs/gpu_time.log and its output to results/m2x/scale/logs/<name>.txt.
# Usage: m2x_scale_step.sh <name> <cmd...>
cd "$(dirname "$0")/.."
source ~/pkt_env.sh
L=results/m2x/scale/logs; mkdir -p $L
name=$1; shift
t=$(date +%s); echo "START $name $(date -Is)" >> $L/gpu_time.log
"$@" >> "$L/$name.txt" 2>&1; rc=$?
echo "END $name rc=$rc seconds=$(( $(date +%s) - t ))" >> $L/gpu_time.log
exit $rc
