#!/bin/bash
# Block F step 0c-0d: tests, then keys and unembeddings for the four Milestone 2 models (steps 03 and 03b with the
# Milestone 2 configs; outputs under results/m2x/ so that results/m2_* stay untouched). Stops at the first failure.
cd "$(dirname "$0")/.."
S=scripts/m2x_step.sh
MODELS="qwen2.5-7b mistral-7b-v0.3 gemma-2-9b falcon3-7b"
$S 0c_tests_nongpu pytest -q -m "not realmodel and not gpu" || exit 1
PKT_REAL_MODEL_TESTS=1 PKT_TEST_DEVICE=cuda $S 0c_tests_realmodel pytest -q -s tests/test_real_models.py -k "Qwen2.5-7B or Mistral or gemma or Falcon3" || exit 1
for m in $MODELS; do
  $S 0d_keys_$m python scripts/03_extract_keys.py --config configs/m2_keys.yaml --model $m --device cuda --out-root results/m2x/keys || exit 1
  $S 0d_unembed_$m python scripts/03b_unembed.py --config configs/m2_keys.yaml --model $m --out-root results/m2x/unembed || exit 1
done
echo "SETUP_DONE $(date -Is)" >> results/m2x/logs/gpu_time.log
