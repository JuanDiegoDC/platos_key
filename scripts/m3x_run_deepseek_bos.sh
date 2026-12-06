#!/bin/bash
# Block I step 3 (exploratory): DeepSeek with its configured start token. Identity-patch check, recall, keys, then the
# two sweeps with Llama. Stops at the first failure. Times go to results/m3x_logs/gpu_time.log.
cd "$(dirname "$0")/.."
S=scripts/m3x_step.sh; W="python scripts/m3x_bos_run.py"; R=results/m3x_deepseek_bos; L=results/m3x_logs
mkdir -p cache/keys_m3x_bos
[ -e cache/keys_m3x_bos/llama-3.1-8b ] || ln -s ../keys/llama-3.1-8b cache/keys_m3x_bos/llama-3.1-8b   # Llama's Block H keys, reused
$S 3_identity $W scripts/m3_identity_check.py --model deepseek-7b --out-root $R/identity || { echo "STOP 3 identity" >> $L/gpu_time.log; exit 1; }
$S 3_recall $W scripts/02_recall_filter.py --config configs/m3x_bos_recall.yaml --model deepseek-7b --device cuda || exit 1
$S 3_keys $W scripts/03_extract_keys.py --config configs/m3x_bos_keys.yaml --model deepseek-7b --device cuda || exit 1
for p in llama-3.1-8b__to__deepseek-7b deepseek-7b__to__llama-3.1-8b; do
  d=${p%%__to__*}; r=${p##*__to__}
  $S 3_sweep_$p $W scripts/m3_sweep.py --config configs/m3x_bos_sweep.yaml --donor $d --recipient $r --resume || { echo "STOP 3 $p" >> $L/gpu_time.log; exit 1; }
done
echo "STEP3_DONE $(date -Is)" >> $L/gpu_time.log
