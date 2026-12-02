# Milestone 1 notes (complete: steps 1–5 run on the L40S, 2026-12-02; Gate 1 failed, 1 of 6 pairs)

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

## 2026-12-02: steps 03–05 on the L40S (results)

All numbers below are in `results/m1_report/table.md` (from `table.json`, built by `05_report_m1.py` from the
step-04 runs only). Step 04 ran with batch size 64 and `--noise-batch-size 1` for every pair.

- **Gate 1 (pre-registered, at least 2 of 6 directed pairs): failed, 1/6 pass** (qwen2.5-1.5b → llama-3.2-3b:
  ℓA=10 (0.39), ℓB=9 (0.36), test 41.1% [33.8, 47.4] vs self-swap 58.5%, best control 1.0%).
  Excluding the two granite–qwen directions (182 shared test facts < 200): 1/4 pass, still failed; the outcome
  does not change (`results/m1_report/gate1.json`).
- Every pair passes the 10× control criterion. Four pairs (qwen→llama, llama→qwen, granite→llama, llama→granite)
  pass the ½ self-swap criterion. Five pairs fail the depth criterion; in four of them it is the donor layer that
  lies above 50% depth (llama ℓA=18 at 0.68, granite ℓA=22/24 at 0.57/0.62; granite→qwen also has ℓB=15 at 0.57), in qwen→granite it is ℓA=0 (0.04).
- llama→qwen test transfer (34.3%) is slightly above the self-swap reference at the recipient's validation-best
  layer (32.9%). Reported as measured; no change made.
- Controls: every control is at most 1.1% on test (random rotation max over 5 seeds, shuffled, recipient mean);
  no-swap is 0.0% everywhere. Same-relation chance rate (descriptive) 3.3–3.9%.
- Noise floor (batch 64 vs 1, same test pairs): 0.5–1.9% of outcomes flip; no pair crosses the 2% flag.
- Span-restricted Procrustes (exploratory): within 2 points of the full rotation on every pair (rank 524, 606, 745 of
  1,536–2,048, close to the number of training facts).

### Incidents and known issues

- **SVD non-convergence (granite → llama).** numpy's SVD (LAPACK gesdd) raised "SVD did not converge" at
  (ℓA=8, ℓB=9), cell 131 of 266, on Z_Bᵀ Z_A (3072×2048, rank 745), after 1,543 s. A `--resume` failed at the
  same cell (42 s). Run outside the step-04 process (plain script, with torch and CUDA initialized, with Llama
  loaded, under tmux, and once through the sweep code itself), the same SVD converged every time (8/8 repeats,
  bit-identical U Vᵀ); the trigger was not isolated. Fix (commit 4d74b6f, test first): `pkt.maps._svd` recomputes
  the SVD with LAPACK gesvd when gesdd fails and prints a NOTICE to the run log. It fired once in the resumed run,
  at that cell. This is the same SVD (U Vᵀ is identical on directions with non-zero singular values); the null
  space choice was already arbitrary (see "Procrustes rank deficiency"). Cells 1–130 of this pair were computed
  under 8b5f934, the rest under 4d74b6f; the run's `meta.json` records the last commit. Logs of both failed
  attempts are kept (`results/log_04_granite-3.1-2b__to__llama-3.2-3b.attempt{1,2}_svd_fail.txt`).
- **Per-cell cost is mostly the CPU SVD** (the 3072×2048 SVD alone took 10–11 s on CPU in isolation; cells took
  7–17 s). Milestone 2
  sweeps over more pairs should cache the SVD per (ℓA, ℓB) or compute it on the GPU (float64) to save time.
- **Llama key extraction (step 03) took 255 s** vs 27–32 s for the others (likely host-side copying of its wider
  keys); not a blocker.
- **Batch-composition noise.** Recall flips between two identical step-02 runs: 3, 8 and 8 of 6,565 facts per
  model; step-04 noise floor above.
- **P190 (twin city) dropped** from CounterFact as unstable/ill-defined (my judgement call, in DEVIATIONS.md).
- `llama-3.2-3b → granite-3.1-2b` meta.json has `git.dirty = true`: `scripts/05_report_m1.py` had an uncommitted
  plotting edit when it started; step-04 code was at 8b5f934 unchanged.
- The step-04 "run s" column in `table.md` is the final (resumed) process for granite → llama (1,733 s); the two
  failed attempts add 1,543 s + 42 s.
- `toy/toy_platos_key.py` is described in CLAUDE.md as already written but is not in the repository.
- The recall rule is a prefix rule as pre-registered (" Parisian" counts for "Paris"); noted for the paper.

### GPU time (L40S, measured wall time of each process)

| step | seconds |
|---|---|
| identity-patch checks (4 models, includes ~7 min Gemma-2-9B download) | 605 |
| 02 recall, LRE only (qwen / granite / llama) | 33 / 42 / 35 |
| 02 recall v2 (qwen / granite / llama) | 55 / 72 / 58 |
| 03 keys (qwen / granite / llama) | 27 / 32 / 255 |
| 04 smoke run | 89 |
| 04 qwen → granite | 1,888 |
| GPU control test | 17 |
| 04 granite → qwen | 2,217 |
| 04 qwen → llama | 3,310 |
| 04 llama → qwen | 4,447 |
| 04 llama → granite | 4,401 |
| 04 granite → llama (1,543 failed + 42 failed + 1,736) | 3,321 |
| **total** | **20,904 s = 5.81 h** |

Not timed: the SVD diagnosis (one model-load check and one 2-cell resume of the sweep in a scratch directory,
whose outputs were discarded), a few minutes. Within the 6 GPU-hour approval.

## Run IDs

- Step 1 (LRE only, superseded, kept as the record): `results/m1_facts` (seed 0, LRE commit 1b9ec3c). facts.parquet sha256 = `ff40bd5cee4da033c9e6aceac697aeca4928e8bba7375f473970ad77328ec308`.
- Step 1 (LRE + CounterFact, effective-answers filter; DEVIATIONS.md 2026-12-01): `results/m1_facts_v2` (seed 0, LRE commit 1b9ec3c, CounterFact sha256 `d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f`). facts.parquet sha256 = `5e1c225fa3e5035e533d32587add553722593e6a28de0d7d97c8c176243a0087`. 11,684 facts (9,032 primary, 2,652 exploratory), 10,566 subjects; splits train 7,014 / val 2,331 / test 2,339 (all facts).
- Step 2 (recall, LRE + CounterFact): `results/m1_recall_v2/<model>/`, pair counts `results/m1_recall_v2/pair_counts.md`.
- Step 3 (keys; arrays in `cache/keys/`, gitignored): `results/m1_keys/<model>/` (qwen 1,662 keys, 28×1,536; granite 2,040, 40×2,048; llama 3,032, 28×3,072).
- Step 4: `results/m1_sweep/<donor>__to__<recipient>/` for the six directed pairs (maps `.npz` gitignored).
- Step 5: `results/m1_report/` (`table.md`, `table.json`, `gate1.json`, heatmaps, self-swap plots).
