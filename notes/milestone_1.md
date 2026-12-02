# Milestone 1 notes (in progress: steps 1–4 built, no GPU run yet)

Dates: 2026-11-29 (steps 1–3), 2026-11-30 (step 4, real-model checks).

## What was built

- Repository scaffold: `pyproject.toml` (package `pkt` under `src/`), pinned `requirements.txt`
  (torch 2.15.0, transformers 5.24.1, Python 3.11 arm64 from Anaconda; the system `python3` is an
  x86_64 Rosetta build with no torch wheels), configs, data download script pinned to LRE commit
  `1b9ec3cf2b8368e42bde7e80fcef384312a6ec07`.
- `pkt.data`: relation loading, prompt + subject span, one Fact per (relation, subject) with duplicates
  dropped (first kept), subject-level split assignment over the global subject set.
- `pkt.positions`: last-subject-token index from offset mappings; batched left-padded encoding.
- `pkt.models`: loading (bf16, eval, left padding, pad=eos if missing), decoder-block access, block output
  as tensor or tuple.
- `pkt.keys`: hook-based key extraction at every block output; checked float16 conversion.
- `pkt.patching`: greedy decoding with an optional one-shot prefill patch hook.
- `pkt.evaluate`: the recall / success criterion.
- `pkt.run`: run directories with config, git commit, package versions, seed, timing.
- Scripts 01–03. Step 1 has been run (`results/m1_facts`, run id = directory).

## Design choices

- **Global subject splits.** Splits are assigned once over all 5,576 subjects (seed 0) rather than per
  pair, so a subject sits in the same split for every pair and for every per-model probe (Milestone 2);
  otherwise a probe fitted on one pair's train subjects could leak into another pair's test set. A pair's
  split is the global assignment restricted to facts both models recall. The 5,000 training-fact cap is
  applied at fit time (`cap_train`); with 3,957 train facts in total it will not bind in Milestone 1.
- **Same subject across relations shares a split** (key = stripped, casefolded subject string).
- **Keys only for recalled facts** in step 3 (facts a model does not recall never enter any pair);
  `--all` extracts everything.
- **Hook bookkeeping.** transformers 5 leaves its own `output_capturing_hook` on decoder blocks after an
  `output_hidden_states=True` call, so "no hooks left" checks compare against our own handle ids, not
  against an empty hook dict.
- **Float16 cache.** bfloat16 values inside the float16 range convert exactly; the conversion raises on
  NaN/Inf or overflow instead of clipping.

## Data facts (results/m1_facts/summary.json)

6,565 facts, 5,576 subjects, splits train 3,957 / val 1,292 / test 1,316 (approximately 60/20/20 by
subject). 38 duplicate (relation, subject) samples dropped, mostly in `product_by_company` (28) and
`superhero_person` (10). Small relations (capital, largest city, currency, food, band singer) have very
few validation/test facts individually; they only matter pooled across relations.

## Step 4 (2026-11-30)

- `pkt.maps`: Procrustes + scale, rescaled ridge (predictions rescaled to ‖Z_B‖_F, undoing shrinkage),
  random semi-orthogonal (Haar via QR; Procrustes means and scale), shuffled-correspondence Procrustes,
  constant μ_B map. `pkt.stats.bootstrap_ci` (percentile, 1,000 resamples).
- `pkt.evaluate`: layer grid (every layer if ≤ 28 layers, else every second; depth fraction
  (ℓ+1)/n_layers ≤ 0.70), seeded donor→recipient pairing within relation and split with o' ≠ o (donors without
  a partner are skipped and counted), `PairData` (memory-mapped caches of both models, intersected on fact_id),
  `run_swap` (one patched generation, success = continuation starts with the donor's answer), the step-2 pair
  count report (per model, per unordered pair, per relation, per split; flags shared < 1,500 and test < 200).
- `scripts/04_sweep.py`: validation sweep (resumable, saved every 5 cells), argmax selection (ties → lowest
  layers), test accuracy with CI and per-fact outcomes, self-swap over ℓB (best-by-validation layer and the
  selected ℓB both reported on test), four controls on test at the selected cell, per-pair Gate 1 flags
  (10× criterion additionally requires transfer > 0 so 0 vs 0 does not pass).
- **Depth definition.** depth(ℓ) = (ℓ+1)/n_layers, the fraction of blocks applied at block ℓ's output.
- **Real-model checks (CPU, bfloat16, 3 prompts, 3 layers).** Qwen2.5-1.5B passed on the first try. Granite-3.1-2B
  failed the identity patch: block outputs captured by a plain forward pass differ from those inside generate's
  prefill in about half of the bfloat16 elements (a rounding step; the continuation diverged after 4 tokens).
  `extract_keys` now captures inside `model.generate(max_new_tokens=1)`, the same path used for patching; the
  check then passes at all layers for both models. Llama-3.2-3B is pending HF_TOKEN.
- **MPS.** torch 2.15.0 on macOS 14.6 crashes (Objective-C exception in `linear`) for bf16 models; local
  real-model tests run on CPU (`PKT_TEST_DEVICE=cpu`).
- **Procrustes rank deficiency.** With n_train below min(d_A, d_B) the rotation is not unique on the complement of
  the training span (SVD picks one). Milestone 1 pairs will likely be in this regime; reported as the post's method.

## 2026-11-30, second pass (before any GPU run)

- **Depth convention (kept).** depth(ℓ) = (ℓ + 1) / n_layers; see `paper/appendix_notes.md` for the paper's
  statement of this and the other conventions.
- **Gated models.** HF access granted; the Llama-3.2-3B tokenizer and the Gemma-2-9B tokenizer are now part of
  the position tests (58 tricky-subject cases each; all pass). The real-model identity-patch check on
  Llama-3.2-3B ran on CPU (see test results in the session report).
- **Procrustes.** Primary = the post's full rotation, float64 on CPU. Each step-4 run saves the fitted map at the
  selected layer pair (`map_procrustes.npz`: R, s, μ_A, μ_B) plus the exploratory span-restricted map
  (`map_span_restricted.npz`, with rank and tolerance). DEVIATIONS.md records the exploratory analysis and the
  Gate 1 "transfer > 0" clarification, both dated before any data exist.
- **Run metadata.** Every model run records batch size, dtype, attention implementation, padding side, pad token,
  device and GPU model in `meta.json` under `runtime`.
- **Noise floor.** `04_sweep.py --noise-batch-size N` re-evaluates the test set at the selected layers with
  batch size N and writes `noise_floor.json`; the run is flagged when more than 2% of per-fact outcomes flip.
- `results/m1_facts` (700 KB) is committed; its `facts.parquet` sha256 is checked on the GPU machine after
  re-running steps 00 and 01 (runbook).

## 2026-12-01/02: data decision before Gate 1 (GPU machine, L40S)

- The LRE-only recall run (`results/m1_recall`) left every pair under 1,500 shared facts (842–1,177), so the
  CLAUDE.md fallback ran: CounterFact facts were added and the relation filter became "at least 20 effective
  answers" (both recorded in DEVIATIONS.md, 2026-12-01, before any key, map, transfer or similarity result).
- With the fallback (`results/m1_recall_v2/pair_counts.md`), shared primary facts per pair are 904 to 1,280:
  granite–llama 1,280 (test 269), llama–qwen 1,038 (test 210), granite–qwen 904 (test 182). All three remain
  below 1,500. The human decided (2026-12-02) to proceed with this data. No further changes to data,
  prompts or matching before Gate 1.
- granite–qwen (both directions) has 182 test facts, fewer than 200. As the pre-registration says, it is
  reported but left out of medians. Gate 1 is reported as pre-registered on all six directed pairs, and
  separately with the two granite–qwen directions excluded.
- Few-shot prompting (which would raise recall) moves to Milestone 3 as an exploratory template-robustness check.
- Chance rate (descriptive, next to the controls; not part of Gate 1): for each relation, over the pair's
  shared primary facts in that relation (all splits), sum over answers of c(c−1) / (n(n−1)), the chance that
  another fact of the same relation has the donor's answer. Relations are weighted by their share of the test set.

## Known issues / open items

- `toy/toy_platos_key.py` is described in CLAUDE.md as already written but is not in the repository.
- The recall rule is a prefix rule as pre-registered (" Parisian" counts for "Paris"); noted for the paper.
- Step 5 (`05_report_m1.py`), `metrics.py`, `probes.py` and Milestone 2 analyses are not written yet.
- `test_controls.py` (GPU) needs the step-3 caches and CUDA; it has not run.

## Run IDs

- Step 1 (LRE only, superseded, kept as the record): `results/m1_facts` (seed 0, LRE commit 1b9ec3c). facts.parquet sha256 = `ff40bd5cee4da033c9e6aceac697aeca4928e8bba7375f473970ad77328ec308`.
- Step 1 (LRE + CounterFact, effective-answers filter; DEVIATIONS.md 2026-12-01): `results/m1_facts_v2` (seed 0, LRE commit 1b9ec3c, CounterFact sha256 `d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f`). facts.parquet sha256 = `5e1c225fa3e5035e533d32587add553722593e6a28de0d7d97c8c176243a0087`. 11,684 facts (9,032 primary, 2,652 exploratory), 10,566 subjects; splits train 7,014 / val 2,331 / test 2,339 (all facts).
