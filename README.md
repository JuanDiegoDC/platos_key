# Plato's Key: why geometry misses function

Reimplementation of "Plato's Key" (Cheng, Liu, Yau, Ré; Hazy Research, Nov 2026) and a test of one
question: why does geometric similarity between two LLMs' hidden states fail to predict where one model
can use the other's representations, and what does predict it? See `CLAUDE.md` for the full plan and
the two registrations for the fixed hypotheses and thresholds (never edited; departures go in `DEVIATIONS.md`):

- Registration 1, Milestone 1 (`PREREGISTRATION.md`): https://osf.io/zb4pu
- Registration 2, Milestone 2 (`PREREGISTRATION_2.md`): https://osf.io/vw5d4 (embargoed)

## Setup

```bash
/opt/anaconda3/bin/python3.11 -m venv .venv      # any native arm64/x86_64 Python >= 3.11 with torch wheels
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
scripts/00_download_data.sh                       # LRE relations at the pinned commit
export HF_TOKEN=...                               # needed for gated models (Llama-3.2-3B, Gemma-2-9B)
.venv/bin/pytest                                  # everything except GPU tests runs on CPU
```

## Pipeline (Milestone 1)

| step | script | runs on | output |
|---|---|---|---|
| 1 | `scripts/01_build_facts.py` | CPU, seconds | `results/m1_facts/` facts.parquet with subject-level splits |
| 2 | `scripts/02_recall_filter.py --model <short>` | GPU | `results/m1_recall/<short>/recall.parquet` |
| 3 | `scripts/03_extract_keys.py --model <short>` | GPU | `cache/keys/<short>/<relation>.npy` + index |
| 4 | `scripts/04_sweep.py` | GPU | layer sweep, controls, self-swap (not yet written) |
| 5 | `scripts/05_report_m1.py` | CPU | replication table and heatmaps (not yet written) |

Model short names are in `configs/models.yaml`. Every run directory holds `config.yaml`, `meta.json`
(git commit, package versions, seed, device, timing) and `summary.json`.

## Conventions

- Layer ℓ = output of decoder block ℓ (0-indexed), read with a forward hook on `model.model.layers[ℓ]`
  and written with the same hook. `output_hidden_states` is not used (its last entry is post-norm).
- Key = that hidden state at the last token whose character span overlaps the subject (fast-tokenizer
  offsets), computed after tokenization and again after left padding.
- Patching happens during the prefill pass only; the hook removes itself after one call.
- Models run in bfloat16; keys are cached as float16 (lossless for bfloat16 values, overflow fails loudly);
  all linear algebra in float64/float32.
