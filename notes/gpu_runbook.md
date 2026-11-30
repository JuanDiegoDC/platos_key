# GPU runbook: Milestone 1 (steps 02 → 03 → 04)

Written 2026-11-30, before any GPU run. Time estimates are estimates, not measurements; every run records
its own wall time in `results/<run>/meta.json` (`elapsed_seconds`) and `summary.json`. Replace them here with
measured values after the first run.

## 1. Machine

- One GPU with 48–80 GB (A100 80 GB, H100, or L40S 48 GB). Milestone 1 models are 1.5B–3B in bfloat16
  (3–6 GB of weights); a 24 GB card would also work for Milestone 1 but not for the 7B–9B models of Milestone 2.
- Disk: 30 GB free (weights ~15 GB for three models, caches under 3 GB, Hub cache).
- Ubuntu 22.04 or later, CUDA 12.x driver, Python 3.11 or 3.12 (x86_64 Linux wheels exist for torch 2.15.0).
- Run everything inside `tmux` so a dropped SSH session does not kill a run; step 04 is resumable (`--resume`).

## 2. Environment

```bash
git clone <repo-url> platos_key && cd platos_key
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # pinned: torch 2.15.0, transformers 5.24.1, numpy 2.4.6, pandas 3.1.1 ...
pip install -e .
scripts/00_download_data.sh              # LRE relations at commit 1b9ec3cf (checked by step 01)
```

If the pinned `torch==2.15.0` wheel in `requirements.txt` was resolved for macOS arm64 and does not install on
Linux, install torch first from the official index for the machine's CUDA version, then the rest:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu128   # adjust cu* to the driver
pip install -r requirements.txt --no-deps
```

Record what actually got installed: `pip freeze > results/env_gpu_$(date +%Y%m%d).txt`.

Environment variables (put them in `~/.bashrc` or export in the tmux session):

```bash
export HF_TOKEN=hf_...            # account with granted access to meta-llama/Llama-3.2-3B (and google/gemma-2-9b for M2)
export HF_HOME=/path/with/space/hf_cache   # optional; default ~/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8      # reduces run-to-run nondeterminism in cuBLAS
```

Sanity checks before any run (all CPU/cheap):

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest -q -m "not realmodel and not gpu"                       # expect: all pass, Llama cases no longer skipped
PKT_REAL_MODEL_TESTS=1 PKT_TEST_DEVICE=cuda pytest -q -s tests/test_real_models.py   # identity patch on all 3 real models, ~2 min
python scripts/01_build_facts.py --force                      # must reproduce results/m1_facts/summary.json: 6565 facts, 5576 subjects
git status                                                    # commit anything new before GPU runs so meta.json records a clean commit
```

Step 01 is deterministic (seed 0 over sorted subjects), so re-running it on the GPU machine must give the same
split assignment as the committed `results/m1_facts/split_assignment.json`; verify with
`git diff --stat results/m1_facts/` (no changes expected besides `meta.json`).

## 3. Runs

Model short names (`configs/models.yaml`): `qwen2.5-1.5b`, `granite-3.1-2b`, `llama-3.2-3b`.

### Step 02: recall filter (one run per model)

```bash
for m in qwen2.5-1.5b granite-3.1-2b llama-3.2-3b; do
  python scripts/02_recall_filter.py --model $m --device cuda 2>&1 | tee results/log_02_$m.txt
done
cat results/m1_recall/pair_counts.md
```

- Work: 6,565 prompts × 8 greedy tokens, batch 32 → 206 batches per model.
- Estimated time: 1–3 minutes per model on an A100 (estimate), under 10 minutes for all three.
- Output: `results/m1_recall/<model>/recall.parquet`, `summary.json`; after each model the pair report
  `results/m1_recall/pair_counts.{json,md}` is rewritten over all finished models. Read the flags: any pair with
  fewer than 1,500 shared facts or fewer than 200 test facts triggers the CLAUDE.md fallback discussion
  (CounterFact facts, recorded in DEVIATIONS.md). Do not proceed to step 04 for a flagged pair without a decision.
- Spot-check 20 random rows of each `recall.parquet` by eye (continuation vs object) before moving on.

### Step 03: key extraction (one run per model)

```bash
for m in qwen2.5-1.5b granite-3.1-2b llama-3.2-3b; do
  python scripts/03_extract_keys.py --model $m --device cuda 2>&1 | tee results/log_03_$m.txt
done
du -sh cache/keys/*
```

- Work: one prefill (generate with 1 new token) per recalled fact, batch 16; only facts the model recalls.
- Estimated time: 1–2 minutes per model (estimate).
- Output: `cache/keys/<model>/<relation>.npy` float16 `[n, n_layers, d]` + `<relation>.index.parquet`;
  `results/m1_keys/<model>/summary.json` with shapes and `max_abs` per relation. If a run stops with
  "exceeds float16 range", report it; do not clip.
- Size: Qwen 28×1536, Granite 40×2048, Llama 28×3072 → roughly 0.09, 0.16, 0.17 MB per fact; under 1 GB per model.
- Back up `cache/keys/` off the GPU machine (rsync) — it is gitignored and is the expensive artifact.

### Step 04: layer sweep, selection, test, self-swap, controls (one run per directed pair)

```bash
PAIRS="qwen2.5-1.5b:granite-3.1-2b granite-3.1-2b:qwen2.5-1.5b qwen2.5-1.5b:llama-3.2-3b llama-3.2-3b:qwen2.5-1.5b granite-3.1-2b:llama-3.2-3b llama-3.2-3b:granite-3.1-2b"
for p in $PAIRS; do
  d=${p%%:*}; r=${p##*:}
  python scripts/04_sweep.py --donor $d --recipient $r --device cuda --resume 2>&1 | tee -a results/log_04_${d}__to__${r}.txt
done
```

- Grid per pair: Qwen 19 layers (0–18), Llama 19 layers (0–18), Granite 14 layers (0,2,…,26); 266–361 cells.
- Work per cell: one patched generation over the validation pairs (≈ n_val, expected 300–600 after the recall
  filter) with 8 new tokens, batch 64 → 5–10 batches per cell.
- Estimated time: 0.3–0.6 s per batch on an A100 for a 1.5B–3B model → 2–6 s per cell → 10–35 minutes per
  pair for the sweep; self-swap (14–19 cells) and controls (8 test evaluations) add a few minutes. Total for
  six pairs: about 1.5–4 GPU-hours (estimate). This exceeds the 1 GPU-hour threshold in CLAUDE.md, so it needs
  explicit approval before launching all six; start with one pair and read its `sweep_seconds` to calibrate.
- `--resume` makes a killed run continue from `val_grid.parquet` (saved every 5 cells).
- Output per pair in `results/m1_sweep/<donor>__to__<recipient>/`: `val_grid.parquet`, `selected.json`,
  `test_outcomes.parquet`, `self_swap.json`, `controls.json`, `summary.json` (with the per-pair Gate 1 flags).
- GPU test afterwards: `pytest -q -m gpu tests/test_controls.py` (random-rotation control < 3%, one pair).

### After the runs

- Copy `results/` (small JSON/parquet) and `cache/keys/` off the machine; commit `results/`.
- Fill the measured times into this file and into `notes/milestone_1.md`.
- Step 05 (`05_report_m1.py`, CPU) produces the replication table and heatmaps from `results/m1_sweep/`.
- Gate 1 decision is read from the six `summary.json` files; report the outcome either way.

## 4. Known pitfalls

- Keys must be extracted with the generate prefill path (as `pkt.keys.extract_keys` does); a plain forward pass
  differs by bfloat16 rounding for Granite and breaks the identity-patch check. Never swap in `output_hidden_states`.
- Apple MPS crashes in torch 2.15.0 on macOS 14.6 inside `linear`; local real-model tests use `PKT_TEST_DEVICE=cpu`.
- `start_run` refuses to overwrite a non-empty run directory; use `--force` deliberately (or `--resume` for step 04).
- When n_train < min(d_A, d_B), the Procrustes rotation is not unique on the complement of the training span
  (documented in `pkt.maps.fit_procrustes`). With roughly 1,000–2,500 shared training facts and d = 1536–3072
  this will be the case in Milestone 1; it is the method as described in the post, and it is reported as is.
