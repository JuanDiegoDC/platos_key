# GPU runbook: Milestone 1 (steps 02 → 03 → 04)

Written 2026-11-30 (revised the same day), before any GPU run. Time estimates are estimates, not measurements; every run records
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

Sanity checks before any run:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "from huggingface_hub import whoami; print(whoami()['name'])"     # token saved via `huggingface-cli login`

# 1. data and facts must reproduce the committed run (seed 0 over sorted subjects is deterministic)
scripts/00_download_data.sh                                    # prints the LRE commit; must be 1b9ec3cf...
#    (since 2026-12-01 also fetches CounterFact and checks its sha256 d0170561...; DEVIATIONS.md 2026-12-01)
sha256sum results/m1_facts_v2/facts.parquet > /tmp/facts_before.sha
python scripts/01_build_facts.py --force
sha256sum -c /tmp/facts_before.sha                             # must print OK; if not, STOP and report
git diff --stat results/m1_facts_v2/                           # only meta.json may change (timestamp, host)
# expected: results/m1_facts_v2/facts.parquet sha256 = 5e1c225fa3e5035e533d32587add553722593e6a28de0d7d97c8c176243a0087
#           (11,684 facts: 9,032 primary, 2,652 exploratory; LRE + CounterFact). The LRE-only run
#           results/m1_facts (sha256 ff40bd5c...) is kept as the record and no longer used downstream.

# 2. unit tests, then real-model identity-patch checks on the GPU
pytest -q -m "not realmodel and not gpu"                       # expect all pass; Llama and Gemma tokenizer cases included
PKT_REAL_MODEL_TESTS=1 PKT_TEST_DEVICE=cuda pytest -q -s tests/test_real_models.py
#   covers Qwen2.5-1.5B, Granite-3.1-2B, Llama-3.2-3B and Gemma-2-9B (eager attention), 3 prompts x 3 layers each:
#   the model's own key patched at its own layer must leave the greedy output identical; keys must round-trip
#   through float16 and match hidden_states; batched == single. ~5 minutes including Gemma's download (18 GB).
git status                                                     # commit anything new so meta.json records a clean commit
```

If the identity-patch check fails for any model, stop: keys and patches are not reading the same tensor on this
hardware/software and no downstream number is valid.

## 3. Runs (in this order, inside tmux)

```bash
tmux new -s pkt            # reattach later with: tmux attach -t pkt
source .venv/bin/activate
```

Model short names (`configs/models.yaml`): `qwen2.5-1.5b`, `granite-3.1-2b`, `llama-3.2-3b`.

### Step 02: recall filter, three models

```bash
for m in qwen2.5-1.5b granite-3.1-2b llama-3.2-3b; do
  python scripts/02_recall_filter.py --model $m --device cuda 2>&1 | tee results/log_02_$m.txt
done
```

- Work: 11,684 prompts × 8 greedy tokens, batch 32 → 366 batches per model (LRE-only run: 6,565 prompts).
- Estimated time: 1–3 minutes per model on an A100 (estimate; record the measured `generation_seconds`).
- Output: `results/m1_recall_v2/<model>/recall.parquet` (the LRE-only run stays in `results/m1_recall/`), `summary.json`, and `meta.json` with the runtime block
  (batch size, dtype, attention implementation, padding side, device, GPU model).
- Spot-check 20 random rows of each `recall.parquet` by eye (continuation vs object) before moving on.

### Step 02b: pair counts

```bash
python scripts/02b_pair_counts.py && cat results/m1_recall_v2/pair_counts.md
```

Read the flags. Any pair with fewer than 1,500 shared facts or fewer than 200 test facts triggers the
CLAUDE.md fallback discussion (CounterFact facts, recorded in DEVIATIONS.md) — report before running step 04
for that pair.

### Step 03: key extraction, three models

```bash
for m in qwen2.5-1.5b granite-3.1-2b llama-3.2-3b; do
  python scripts/03_extract_keys.py --model $m --device cuda 2>&1 | tee results/log_03_$m.txt
done
du -sh cache/keys/*
```

- Work: one prefill (generate with 1 new token) per recalled fact, batch 16, only facts the model recalls.
- Estimated time: 1–2 minutes per model (estimate).
- Output: `cache/keys/<model>/<relation>.npy` float16 `[n, n_layers, d]` + `<relation>.index.parquet`;
  `results/m1_keys/<model>/summary.json` with shapes and `max_abs` per relation. "exceeds float16 range" is a
  stop-and-report, not something to clip.
- Back up `cache/keys/` off the machine (rsync); it is gitignored and is the expensive artifact.

### Step 04: one pair only — Qwen2.5-1.5B → Granite-3.1-2B

```bash
python scripts/04_sweep.py --donor qwen2.5-1.5b --recipient granite-3.1-2b --device cuda \
  --noise-batch-size 48 --resume 2>&1 | tee -a results/log_04_qwen2.5-1.5b__to__granite-3.1-2b.txt
```

- Grid: Qwen 19 layers (0–18) × Granite 14 layers (0, 2, …, 26) = 266 cells; each cell is one patched
  generation over the validation pairs (expected 300–600) with 8 new tokens, batch 64.
- Estimated time: 2–6 s per cell → 10–30 minutes for the sweep; self-swap (14 layers), the exploratory
  span-restricted map, the noise-floor re-evaluation and the 8 control evaluations add about 5 minutes.
  Under 1 GPU-hour (estimate). Record `sweep_seconds` from `summary.json` before planning the other five pairs.
- `--resume` continues from `val_grid.parquet` (saved every 5 cells) after a kill.
- Output in `results/m1_sweep/qwen2.5-1.5b__to__granite-3.1-2b/`: `val_grid.parquet`, `selected.json`,
  `test_outcomes.parquet`, `map_procrustes.{npz,json}` and `map_span_restricted.{npz,json}` (R, s, both means,
  float64), `exploratory.json`, `noise_floor.json`, `self_swap.json`, `controls.json`, `summary.json` with the
  Gate 1 flags and the run flags (noise floor above 2%, small pair).
- Then the GPU test: `pytest -q -m gpu tests/test_controls.py` (random-rotation control < 3% on this pair).

The remaining five directed pairs need a separate go-ahead (together they are 1–3 GPU-hours, estimate).

### After the runs

- Copy `results/` (small JSON/parquet; the `.npz` maps are gitignored) and `cache/keys/` off the machine; commit `results/`.
- Fill the measured times into this file and into `notes/milestone_1.md`.
- Step 05 (`05_report_m1.py`, CPU) produces the replication table and heatmaps from `results/m1_sweep/`.

## 4. Known pitfalls

- Keys must be extracted with the generate prefill path (as `pkt.keys.extract_keys` does); a plain forward pass
  differs by bfloat16 rounding for Granite and breaks the identity-patch check. Never swap in `output_hidden_states`.
- Apple MPS crashes in torch 2.15.0 on macOS 14.6 inside `linear`; local real-model tests use `PKT_TEST_DEVICE=cpu`.
- `start_run` refuses to overwrite a non-empty run directory; use `--force` deliberately (or `--resume` for step 04).
- When n_train < min(d_A, d_B), the Procrustes rotation is not unique on the complement of the training span
  (documented in `pkt.maps.fit_procrustes`). With roughly 1,000–2,500 shared training facts and d = 1536–3072
  this will be the case in Milestone 1; it is the method as described in the post, and it is reported as is.

## Measured (L40S, 2026-12-01/02; replaces the estimates above)

Step 02: 55–72 s per model. Step 03: 27 s (qwen), 32 s (granite), 255 s (llama). Step 04 per directed pair,
including model load, self-swap, controls and the batch-1 noise floor: qwen→granite 1,888 s (266 cells),
granite→qwen 2,217 s (266), qwen→llama 3,310 s (361), llama→qwen 4,447 s (361), llama→granite 4,401 s (266),
granite→llama 3,321 s over three processes (266; see the SVD incident in notes/milestone_1.md). About 7–17 s per
cell, mostly the float64 CPU SVD of Z_Bᵀ Z_A, so the estimate of 2–6 s per cell was too low. Milestone 1 total:
20,904 s (5.81 GPU-hours). Step 05 is CPU only (seconds).

---

# Milestone 2 (Registration 2): runbook draft, written 2026-12-03 before any Milestone 2 run

Not to be started until the human has decided the Procrustes completion question (notes/m2_prep.md) and approved
the projected GPU-hours. Pipeline and commands were rehearsed on Milestone 1 pairs (`scripts/m1x_run_sweeps.sh`,
`scripts/m1x_run_analyses.sh`, outputs in `results/m1_exploratory/`).

Environment for every step: `OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16` (without a cap, OpenBLAS's 64 threads
thrash on the many small matrices of steps 06-07 and on the worker thread of step 04), plus the variables above.

```bash
CFG=configs/m2_sweep.yaml
for m in qwen2.5-7b mistral-7b-v0.3 gemma-2-9b falcon3-7b; do
  python scripts/02_recall_filter.py --config configs/m2_recall.yaml --model $m      # configs to be written: same facts_run
  python scripts/03_extract_keys.py  --config configs/m2_keys.yaml   --model $m
  python scripts/03b_unembed.py      --config configs/m2_keys.yaml   --model $m --out-root results/m2_unembed
done
python scripts/02b_pair_counts.py ...                                                 # shared/test facts per pair
# 12 directed pairs, each: step 04 (sweep, --noise-batch-size 1), then 06-10; finally 11 over all 12 (Gate 1b)
python scripts/04_sweep.py --config $CFG --donor <d> --recipient <r> --device cuda --noise-batch-size 1 --resume
```

- Step 04 now saves per-fact validation outcomes for every cell (`val_outcomes.parquet`); `--resume` refuses to
  continue if grid and outcomes disagree.
- The map for the next cell is fitted on the CPU (n x n SVD) while the GPU evaluates the current one; per-layer QR
  factors live on the GPU (d² · 8 bytes each: 134 MB at d = 4096; all donor layers are cached, ~3.8 GB worst case).
- Gate 1b is evaluated once, by step 11, on the first complete set of 12 sweeps.
