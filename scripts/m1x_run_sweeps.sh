#!/bin/bash
# Dress rehearsal step 04 on the four M1 pairs meeting Registration 2's inclusion rule (exploratory).
cd /root/platos_key
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
L=results/m1_exploratory
run() {  # donor recipient extra-args
  local name="$1__to__$2"; local t=$(date +%s)
  echo "START $name $(date -Is)" >> $L/gpu_time.log
  .venv/bin/python scripts/04_sweep.py --config configs/m1x_sweep.yaml --donor $1 --recipient $2 --device cuda --noise-batch-size 1 --resume ${@:3} > $L/log_04_$name.txt 2>&1
  echo "END $name rc=$? seconds=$(( $(date +%s) - t ))" >> $L/gpu_time.log
}
run qwen2.5-1.5b llama-3.2-3b
run granite-3.1-2b llama-3.2-3b
run llama-3.2-3b qwen2.5-1.5b --max-depth-A 1.0
run llama-3.2-3b granite-3.1-2b --max-depth-A 1.0
echo ALLDONE >> $L/gpu_time.log
