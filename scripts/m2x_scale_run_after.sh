#!/bin/bash
# Block G (exploratory, after Milestone 2): everything after the sweeps. CPU: tables (criteria, P5, role depths),
# symmetry and templates on each variant's surfaces, position-0 description with all maps. GPU: the selection test.
set -e
cd "$(dirname "$0")/.."
source ~/pkt_env.sh
L=results/m2x/scale/logs
python scripts/m2x_scale_cpu.py tables > $L/cpu_tables.txt 2>&1
for v in A B; do
  python scripts/m2x_scale_cpu.py symmetry --variant $v > $L/cpu_symmetry_$v.txt 2>&1
  python scripts/m2x_scale_cpu.py templates --variant $v > $L/cpu_templates_$v.txt 2>&1
done
python scripts/m2x_scale_cpu.py position0 > $L/cpu_position0.txt 2>&1
python scripts/m2x_scale_cpu.py stackcheck > $L/cpu_stackcheck.txt 2>&1
scripts/m2x_scale_step.sh 3_selection python scripts/m2x_scale_cells.py --force
echo "AFTER_DONE $(date -Is)" >> $L/gpu_time.log
