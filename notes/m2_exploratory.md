# Block F: exploratory analyses after Milestone 2 (4–5 Dec 2026)

Everything here is **exploratory (after Milestone 2)** and prepares Registration 3. No confirmatory number changes; `results/m1_*`, `results/m2_*`, the registrations and existing `DEVIATIONS.md` entries were not modified. Milestone 2's confirmatory state is tagged `m2-confirmatory` (f4754a8). The full report with all tables is `notes/m2x_report.md`.

## Machine and environment

- Vast instance 64135050, one NVIDIA L40S. Python 3.11.18, torch 2.15.0 (cu132), transformers 5.24.1, tokenizers 0.23.3, numpy 2.4.6, scipy 1.17.1, pandas 3.1.1: the versions recorded in `results/m2_sweep/*/meta.json`. Every run's `meta.json` records commit, GPU and package versions.
- Only the four Milestone 2 models were loaded (Qwen2.5-7B, Mistral-7B-v0.3, Gemma-2-9B eager, Falcon3-7B). The toy models are trained from scratch.
- Keys and unembeddings were regenerated here (steps 03, 03b with the Milestone 2 configs); fact counts and maximum absolute values equal the Milestone 2 summaries. The reproduction check (0e) is exact.

## What was built

- `src/pkt/m2x.py` with tests in `tests/test_m2x.py` (written first; 18 tests): chance rate without replacement, surface transposition, symmetric-score bounds, antisymmetric rank share, depth templates (binned mean, rank-1, matched depth, bilinear interpolation), identity-plus-scale map, z-scored Procrustes, key statistics, completion and reading-finished rules, attention knockout hook.
- Scripts: `m2x_cells.py` (0e, 2a), `m2x_cpu.py` (step 1), `m2x_within.py` (2b), `m2x_sweep_variant.py` (2c i, 2d), `m2x_keystats.py` (2c ii), `m2x_knockout.py` (2e ii), `m2x_eager_check.py` (validity check for 2e), `toy/transformer_toy.py` and `m2x_toy_report.py` (3), `m2x_report.py` (report, figures), drivers `m2x_step.sh`, `m2x_run_setup.sh`, `m2x_run_gpu.sh`, `m2x_run_gpu2.sh`.
- Test suite before any GPU run: 617 passed, 7 skipped (non-GPU); the four real-model identity-patch tests passed.

## Run IDs (directory under `results/m2x/`, commit of the code that wrote it)

| step | run directory | commit |
|---|---|---|
| 0d keys, unembeddings | `keys/<model>`, `unembed/<model>` | 87f07eb (keys, Qwen), d5ee2eb |
| 0e reproduction | `repro` | d5ee2eb |
| 1a criteria | `criteria` | 8868ca4 |
| 1b chance | `chance` | 8868ca4 |
| 1c symmetry | `symmetry` (figures `symmetry_<X>_<Y>.png`) | 8868ca4 |
| 1d templates | `templates` (incl. `selected_cells.json` used by 2a) | 8868ca4 |
| 1e P5 by relation | `p5_relation` | 72c2600 |
| 1f mutual kNN highest cell | `mknn_peak` | 8868ca4 |
| 2a selection test | `selection` | f0cca37 |
| 2b within-model grids | `within/<model>` (figure `within_grid.png`) | d5ee2eb (Qwen), 110b64c |
| 2c(i) z-scored Procrustes | `zscore_sweep/<donor>__to__qwen2.5-7b` | d5ee2eb (Mistral), 110b64c |
| 2c(ii) key statistics | `keystats` | 110b64c |
| 2d span-restricted grids | `span_sweep/<pair>` | 110b64c, f0cca37, 8cc4bf7 |
| 2d, 1c and 1d again | `symmetry_span`, `templates_span` | 8cc4bf7 |
| 2e(i) completion layers | `completion` | 8868ca4 |
| 2e(ii) knockout | `knockout/<model>` | 110b64c |
| 2e check, eager vs default recall | `knockout_check/qwen2.5-7b` | 8cc4bf7 |
| 2e per-pair comparison, figure | `mechanism` | report commit |
| 3 toy | `toy` (`results.csv`, `report.md`, `surfaces.png`) | 110b64c |
| GPU time | `logs/gpu_time.log`, `report/gpu_time.json` | – |

The code differences between those commits are additions of later scripts; no script was changed between two runs of the same step, except that the 2a section of the report script was fixed (column access) after the runs.

## Design choices

- **Leave one model out (1d, 2a)** is done as two folds per pair: the donor's model held out, and the recipient's model held out (each removes every included pair involving that model from the fit). Both are reported, and 2a evaluates both cells.
- **Templates** use a 10×10 grid of depth bins on surfaces normalised by their maximum; a pair's prediction is the bilinear interpolation of the template at its own cells. Milestone 1 pairs use templates fitted on all nine included pairs.
- **Within-model map (2b):** identity plus one global scale ‖Z_write‖_F / ‖Z_read‖_F, with the means of the two layers, i.e. the Procrustes map with R = I. On the diagonal it reduces to the self-swap; the check compares continuations fact by fact.
- **Z-scored Procrustes (2c):** both sides z-scored per dimension with training statistics, Procrustes fitted in z-space, result mapped back with the recipient's mean and standard deviation.
- **Key statistics (2c ii):** besides the requested statistics I added the count of keys at sequence position 0, outlier keys (norm > 5× median) and their effect on the centered Frobenius norm, because the requested statistics pointed to a handful of extreme keys rather than to dimensions.
- **Knockout (2e):** a forward pre-hook on each attention module from layer ℓ upward sets the additive mask to the minimum value for (query = any later position, key = last subject token, or all subject tokens); it stays on during the decode steps, where the cached subject positions are still masked. Eager attention for all four models. "Normal recall" is the unblocked recall under the same implementation.
- **Toy (3):** as specified; one added diagnostic (accuracy with relation→name1 attention blocked at every layer), labelled as outside the list.
- **GPU time:** `scripts/m2x_step.sh` logs every job. Jobs ran two at a time on the one GPU. The cap (10 GPU-hours) was judged on wall-clock time with at least one GPU job running: 5.27 h. The sum of job durations is 10.41 h (0.41 h over, if the cap is read that way; the excess is in step 2d).

## Known issues

- **Qwen under eager attention:** unblocked recall on its validation facts is 84.5% with eager attention against 98.9% with the default implementation (83.7% and 98.3% at batch size 1, so padding is not the cause). Probably numerical: Qwen has activations of very large norm at the first position, in bfloat16. Qwen's knockout curve is relative to its own eager baseline; treat its reading-finished layer with care. Not investigated further.
- **Default-attention recall of 98.9% rather than 100%** on facts that passed the recall filter: batch composition differs from the filter run (greedy decoding in bfloat16 is sensitive to padding for a few facts).
- **Toy:** probes at name2 are at chance and swaps at name2 are barely above chance, so the toy's three checks carry little weight (see the report). The design was not changed after seeing this.
- **Template cell selection** fails when Qwen is the held-out donor (it picks Qwen layer 23; Qwen's surface is concentrated in its last layers).
- **2c:** the scale explanation for Qwen as recipient (outlier keys inflate ‖Z_B‖_F) is an inference from key statistics; no outlier-robust map was run.
- A first attempt at the eager check failed with an out-of-memory error while two sweeps were on the GPU (12 s, logged); it was rerun after they finished.
- `results/m1_facts_v2/meta.json` was rewritten by the setup script (`01_build_facts.py --force`) before this block started; it was restored with `git checkout` (facts.parquet sha256 unchanged).
- The HF token in the shell profile carried stray control characters; `~/pkt_env.sh` strips them (the token is never printed or logged).
