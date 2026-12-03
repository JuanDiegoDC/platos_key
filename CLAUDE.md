# CLAUDE.md: Plato's Key, why geometry misses function

## What this project is

A one-paper research project by Juan Diego Donneys (independent researcher).

We reimplement "Plato's Key" (Vivien Cheng, Jerry Liu, Morris Yau, Chris Ré; Hazy Research blog, 25 Nov 2026; no code or data released) and test one question: why does geometric similarity between two LLMs' hidden states fail to predict where one model can use the other's representations, and what does predict it?

Central hypothesis: the information that makes a swapped key work lives in low-variance directions of the hidden state. Standard similarity measures (mutual kNN, CKA) are dominated by a few high-variance directions that carry generic information, so they peak in the wrong layers.

The hypotheses, outcome measures and decision thresholds are fixed in two registrations. Never edit either file. Any departure from them goes in `DEVIATIONS.md` with the date and the reason.

- `PREREGISTRATION.md` = Registration 1 (OSF https://osf.io/zb4pu, 1 Dec 2026): the record for Milestone 1. Gate 1 failed (1 of 6 pairs), so P1–P4 on Milestone 1 pairs are exploratory.
- `PREREGISTRATION_2.md` = Registration 2 (OSF https://osf.io/vw5d4, filed 3 Dec 2026, embargoed; commit 5bd8420): the confirmatory plan for Milestone 2. Where Registration 2 and this file disagree, Registration 2 wins; fix this file.

Target: arXiv preprint and ICML 2027 submission (abstract 14 Jan 2027, full paper 22 Jan 2027).

## Ground rules

- Never invent, estimate or fill in a number. Every number in `results/`, in a figure or in the paper comes from a saved run.
- Every run writes to `results/<run_id>/`: `config.yaml`, git commit hash, package versions, seed, and outputs as JSON or parquet. Figures are made only by scripts that read saved results.
- Write the test before the code for anything that touches keys, maps, patching or metrics. All tests pass before any GPU run.
- Ask the human before any run expected to take more than about 1 GPU-hour, and before adding models, relations or analyses not listed here.
- No silent `try/except`. Fail loudly with a clear message.
- Small, typed, documented functions. Plain PyTorch and Hugging Face `transformers`. No heavy frameworks.
- Fix and record seeds (python, numpy, torch) for every run.
- Never change the evaluation protocol to improve a number. If a result looks wrong, stop and report it.
- The human must be able to defend every line in an interview. Comment non-obvious code. After each milestone, write `notes/milestone_N.md`: what was built, design choices, known issues, and the run IDs behind every number.

## The method we reimplement (from the post)

- Factual recall is treated as a key-value lookup. The key is the residual-stream hidden state at the last token of the subject, for example "France" in "The capital city of France is".
- Swap: run the recipient on a prompt for a different subject of the same relation ("The capital city of Germany is"). At recipient layer ℓB, replace its hidden state at the last subject token with the donor's mapped key from donor layer ℓA. Success means the recipient generates the donor's answer ("Paris").
- Map (orthogonal Procrustes plus one global scale), fitted in closed form on training facts that both models recall:
  - Key matrices with one row per fact: K_A is n×d_A, K_B is n×d_B. Means μ_A, μ_B. Centered: Z_A = K_A − μ_A, Z_B = K_B − μ_B.
  - SVD: Z_Bᵀ Z_A = U Σ Vᵀ. Rotation R = U Vᵀ, shape d_B×d_A (semi-orthogonal when widths differ).
  - Scale s = ‖Z_B‖_F / ‖Z_A‖_F.
  - Mapped key: ẑ_B = μ_B + s · R (z_A − μ_A).
- The layer pair (ℓA, ℓB) is chosen to maximize validation transfer accuracy. Report test accuracy at that pair. Splits are by subject.
- Self-swap reference: the same swap inside the recipient (its own key for subject s inserted into its own prompt for subject s'), with no map.
- Reference numbers from the post (20 pairs from 12 base models, 1.5B to 27B, 8 families): median rotation transfer 41% (range 34–46%) against a 55% self-swap reference; best control per pair 0.6–2.2%; mutual-kNN-selected layers peak in the first 5% of depth while transfer peaks at 22–38%; 256 principal components per model keep a median 74% of full-rotation accuracy.

## Repository layout

```
platos-key-tail/
  CLAUDE.md  PREREGISTRATION.md  PREREGISTRATION_2.md  DEVIATIONS.md  README.md
  requirements.txt            # pinned at setup
  configs/                    # models.yaml, relations.yaml, one yaml per experiment
  src/pkt/
    data.py                   # load LRE relations, build prompts, subject char spans, splits
    models.py                 # load model + tokenizer, access decoder blocks, dtype handling
    positions.py              # last-subject-token index via offset mapping
    keys.py                   # extract keys at every layer with block-output hooks
    maps.py                   # procrustes, ridge, random rotation, shuffled, PCA- and probe-restricted
    patching.py               # prefill-only patching hook + greedy decoding
    evaluate.py               # transfer accuracy, self-swap, controls
    metrics.py                # mutual kNN, linear CKA, Procrustes distance, standardized variants, spectra
    probes.py                 # ridge probes from key to answer unembedding
    stats.py                  # bootstrap CIs, permutation tests, Spearman
  scripts/                    # numbered, one step each (see milestones)
  tests/
  toy/toy_platos_key.py       # numpy toy models (already written; keep runnable)
  results/                    # run outputs (large arrays gitignored)
  cache/keys/                 # cached keys per model and relation (gitignored)
  notes/                      # milestone notes
  paper/                      # LaTeX (ICML template)
```

## Data

LRE relations (Hernandez et al., "Linearity of Relation Decoding in Transformer Language Models", ICLR 2024): https://github.com/evandez/relations, folder `data/factual/`. One JSON per relation with keys `name`, `prompt_templates`, `prompt_templates_zs`, `properties`, `samples`. Each sample has `subject` and `object`. Templates use `{}` for the subject.

- Use the first entry of `prompt_templates` (it ends right before the answer, e.g. "The capital city of {} is").
- Primary relations (at least 20 distinct answers, answers stable over time): `company_hq`, `landmark_in_country`, `person_native_language`, `person_occupation`, `product_by_company`, `star_constellation`, `person_university`, `superhero_archnemesis`, `superhero_person`, `pokemon_evolutions`, `country_capital_city`, `country_largest_city`, `country_currency`, `food_from_country`, `city_in_country`, `person_band_lead_singer`, `person_father`, `person_mother`.
- Excluded: `company_ceo` (answers change over time), `presidents_birth_year` and `presidents_election_year` (numeric answers), and relations with fewer than 20 distinct answers (`landmark_on_continent`, `person_plays_instrument`, `person_plays_pro_sport`, `person_plays_position_in_sport`, `country_language`), because a wrong guess hits the donor's answer too often.
- Recall filter: for each model, greedy-decode up to 8 new tokens. A fact counts as recalled if the continuation, stripped of leading whitespace and punctuation and lowercased, starts with the lowercased object. Keep facts recalled by both models of a pair.
- Splits by subject, fixed by seed: 60% train (fit maps and probes), 20% validation (choose layers and ridge λ), 20% test (report). No subject appears in two splits. Cap training facts at 5,000.
- If fewer than about 1,500 facts survive for a pair, tell the human. The fallback is to add CounterFact (Meng et al., 2022) facts with the same filter; that is a recorded deviation.

## Milestone 1: replication (target 3–9 Dec 2026)

Models (base models only; Hugging Face IDs):
- `Qwen/Qwen2.5-1.5B`
- `ibm-granite/granite-3.1-2b-base`
- `meta-llama/Llama-3.2-3B` (gated: the human requests access)

Pairs: all three, in both directions (each direction is its own pair).

Scripts, in order:
1. `scripts/01_build_facts.py`: load relations, build prompts, record the subject's character span in each prompt.
2. `scripts/02_recall_filter.py`: per model, greedy-decode and mark recalled facts.
3. `scripts/03_extract_keys.py`: per model, one forward pass per prompt; store the key at the last subject token for every layer as float16 `[n_facts, n_layers, d]` in `cache/keys/<model>/<relation>.npy`, plus an index file.
4. `scripts/04_sweep.py`: for each pair and each (ℓA, ℓB) on the grid, fit the map on train and score transfer on validation; pick the best pair; score test; run the self-swap reference over ℓB and all controls.
5. `scripts/05_report_m1.py`: replication table and layer heatmaps.

Layer grid: every layer for models with 28 layers or fewer, otherwise every second layer. Restrict to the first 70% of depth (the post's transfer peak is at 22–38%).

Recipient prompt pairing: for each donor fact (s, o) in a split, pick a recipient fact (s', o') from the same relation and split with o' ≠ o, fixed by seed. Insert the donor's mapped key for s into the recipient's prompt for s'. Success if the recipient's continuation starts with o (same normalization as the recall filter).

Controls (report all, every pair):
- random semi-orthogonal map with the same scale (5 seeds);
- Procrustes fitted on shuffled train correspondences;
- recipient mean key μ_B inserted in place of the mapped key;
- no swap: how often the unpatched recipient says o on prompt s' (should be about 0).

Gate 1 (pre-registered): on at least 2 of the 6 directed pairs, test transfer is at least 10× the best control and at least 0.5× the self-swap reference, with both selected layers between 15% and 50% of depth. Report the outcome to the human either way.

### Implementation details (most bugs live here)

- Last subject token: use the fast tokenizer's `return_offsets_mapping=True`. It is the last token whose character span overlaps the subject's span. Test on every tokenizer with subjects such as "Côte d'Ivoire", "São Tomé and Príncipe", "AT&T", "Mötley Crüe" and subjects ending in punctuation.
- Keep each tokenizer's default special tokens (Llama and Gemma add BOS; Qwen does not). Compute positions after tokenization, and recompute them after padding.
- Read and write the same tensor: extract keys with a forward hook on the decoder block (`model.model.layers[ℓ]`), the same hook used for patching. Do not use `output_hidden_states`, whose last entry is post-final-norm in many models. Check whether the block returns a tuple or a tensor (this varies across `transformers` versions) and handle both.
- Patch only during the prefill forward pass. Then greedy-decode new tokens with the KV cache and the hook removed. Patching on every decode step is a bug (positions shift).
- Batch with left padding for generation.
- Run models in bfloat16. Do all linear algebra (SVD, CKA, probes, PCA) in float64 on CPU or float32 on GPU.
- Model quirks: Granite applies embedding and residual multipliers inside its blocks (block outputs already include them, so patch block outputs). Gemma-2 should be loaded with `attn_implementation="eager"`. Falcon3 and DeepSeek-7B use the Llama architecture.

## Milestone 2: the core analysis (target 10–20 Dec 2026), governed by Registration 2

`PREREGISTRATION_2.md` fixes this milestone; the summary below must agree with it (if not, Registration 2 wins).
Milestone 1 is pilot data. Nothing has been run on the four Milestone 2 models as of 3 Dec 2026.

Models (base only): `Qwen/Qwen2.5-7B`, `mistralai/Mistral-7B-v0.3`, `google/gemma-2-9b` (gated, eager attention), `tiiuae/Falcon3-7B-Base`. Pairs: all **12 directed pairs** among them (all cross-family). Ask before adding more. Milestone 1 models are not in the confirmatory set.

Design changes from Milestone 1:
- **Facts:** LRE + CounterFact with the 20-effective-answers rule (`results/m1_facts_v2`, facts.parquet sha256 `5e1c225f…`). Recall filter, splits, swap, map, self-swap and controls unchanged.
- **Layer grid: full depth** of both models (every layer for ≤ 28 layers, otherwise every second layer). No 70% cap.
- **Per-fact validation outcomes are saved for every grid cell** (needed for the P5 bootstrap and for peak regions).
- The Procrustes SVD may run in the span of the training facts or on the GPU (tests show agreement with numpy); the gesvd fallback stays.

Decision rules (Section 3 of Registration 2):
- **Per-pair replication criteria:** test transfer at the validation-selected pair > 0, ≥ 10× best control, ≥ 0.5× self-swap reference. No depth window.
- **Gate 1b:** at least 6 of 12 pairs meet the per-pair criteria. Evaluated once, on the first complete Milestone 2 sweep (target 20 Dec 2026). If it fails, P1–P5 are run and reported as exploratory.
- **Included pairs (for P1–P5):** pairs that meet the per-pair criteria **and** have at least 200 test facts. All other pairs are reported but left out.
- **Peak location:** mean (donor depth, recipient depth) over all grid cells whose value is ≥ 90% of the surface maximum, on validation facts. Depth = (ℓ + 1) / n_layers.
- **P1:** mutual kNN (k = 10, cosine; primary) and linear CKA (secondary) per grid cell on validation facts; raw versus z-scored keys (train statistics; primary standardization; top-m PC removal, m ∈ {1, 2, 4, 8}, secondary). Support (judged on mutual kNN): z-scoring (a) shrinks the median similarity-peak-to-transfer-peak distance by ≥ 0.10 depth units and (b) raises the median Spearman ρ(similarity, transfer) over cells by ≥ 0.20.
- **P2:** RPA (recipient probe at ℓB on donor keys mapped from ℓA, validation, top-1 among the relation's candidate answers). Support: (a) median ρ(RPA, transfer) ≥ 0.70; (b) RPA's ρ exceeds raw mutual kNN's ρ by ≥ 0.30 in ≥ 75% of included pairs; (c) in ≥ 75% of included pairs, test transfer at the RPA-selected cell is within 5 points of test transfer at the validation-selected cell.
- **P3:** at the selected cell, keep the top-k directions of the mapped key in the recipient's PCA basis or probe basis, others at the recipient's training mean, k ∈ {8, 16, 32, 64, 128, 256}. Support: probe-restricted ≥ PCA-restricted + 5 points at every k ≤ 64 in ≥ 75% of included pairs, and the median-pair difference at k = 32 has a 95% bootstrap CI excluding zero. Report the variance captured by each basis.
- **P4:** spectral mismatch = mean |difference| between donor and recipient cumulative explained-variance curves at the selected layers, components 1 … min(d_A, d_B, n_train − 1). Support: Spearman ρ(rescaled ridge accuracy − rotation accuracy, mismatch) ≥ 0.5 (low power; say so).
- **P5 (new):** Δ = donor peak depth − recipient peak depth of the transfer surface, per included pair, with a 95% bootstrap CI over validation facts. Support: median Δ ≥ 0.15 and Δ > 0 in ≥ 75% of included pairs. Descriptive: per model, mean peak depth as donor minus as recipient.
- **Gate 2:** at least one of P1–P3 supported → full paper reporting the supported mechanism; none → report what does not explain the dissociation, plus the toy theory. P4 and P5 are reported against their thresholds either way.
- Statistics: 95% bootstrap CIs (1,000 resamples over facts); Spearman across grid cells within a pair, summarized by the median over included pairs; permutation p-values descriptive only.
- Exploratory only (Registration 2 §6): P1–P5 on Milestone 1 pairs, mixed Milestone 1/2 pairs, collapsed-map remedies, few-shot/second template, other seeds, per-relation breakdowns, any 27B pair.

Implement, with tests:
- Mutual kNN alignment (k = 10, cosine), as in Huh et al. 2024, between donor and recipient keys on the same facts.
- Linear CKA (Kornblith et al. 2019) and normalized orthogonal Procrustes distance (Williams et al. 2021).
- Each similarity measure on three versions of the keys: raw; z-scored per dimension (train statistics); and with the top m principal components removed, m ∈ {1, 2, 4, 8}.
- Answer probe per model and layer (one probe pooled over relations, as both registrations word it): ridge regression from the key to that model's unembedding vector for the first token of the answer. Score = top-1 accuracy among the relation's candidate answers (cosine, first-token ids). Fit on train, choose λ on validation. This works for answers never seen in training, which a classifier would not. Implementation choices are listed in DEVIATIONS.md (2026-12-03).
- Rotated-probe accuracy (RPA, the pre-registered P2 predictor): the recipient's probe at ℓB applied to the donor's Procrustes-mapped keys from ℓA, scored on validation facts.
- Restricted swaps (P3): keep only the top-k directions of the mapped key in (a) the recipient's PCA basis, or (b) the recipient's probe basis (top-k right singular vectors of the probe weight matrix, orthonormalized); all other components set to the recipient's training mean. k ∈ {8, 16, 32, 64, 128, 256}.
- Spectra: eigenvalues of each model's key covariance at every layer; spectral mismatch.
- Peak-region centroid, P5 Δ with bootstrap CI, Gate 1b and the included-pairs rule.

Analysis scripts:
- `06_p1_profiles.py`: similarity surfaces (raw, z-scored, PC-removed) against the transfer surface, per pair.
- `07_p2_predictors.py`: Spearman correlations between each predictor and transfer across grid cells, per pair; layer-selection quality.
- `08_p3_tail.py`: probe-restricted versus PCA-restricted transfer curves with bootstrap CIs.
- `09_p4_rotation.py`: rotation versus rescaled ridge accuracy gap, against spectral mismatch.
- `10_p5_peaks.py`: peak regions, Δ with bootstrap CI.

## Milestone 3: scale and robustness (21 Dec 2026 – 3 Jan 2027)

- Up to 8 models and about 16 directed pairs, mixing within-family and cross-family pairs.
- Robustness: second prompt template (`prompt_templates_zs`), different seeds for pairing and splits, per-relation breakdowns.
- Toy section for P4: extend `toy/toy_platos_key.py` with an initialization-scale sweep and a GELU network.
- Optional, only if the human approves: one 27B pair (`google/gemma-2-27b` needs an 80 GB GPU).

## Milestone 4: paper (4–22 Jan 2027)

- Figures first: (1) the puzzle and the answer; (2) similarity profiles raw versus standardized; (3) predictor versus transfer; (4) probe-restricted versus PCA-restricted curves; (5) toy theory.
- ICML LaTeX template in `paper/`. Every number in the paper is generated into a `.tex` macros file by a script reading `results/`.
- Generative-AI use must be disclosed in the submission, as ICML 2027 requires.

## Tests (`tests/`)

- `test_procrustes.py`: R recovers a known orthogonal Q from K and K·Qᵀ (error below 1e-6); R Rᵀ = I when d_B < d_A; s = 1 and R = I for identical inputs.
- `test_metrics.py`: CKA(X, X) = 1; CKA(X, X·Q) = 1 for orthogonal Q; mutual kNN(X, X) = 1; Procrustes distance is invariant to rotation.
- `test_positions.py`: last-subject-token index is correct for every model's tokenizer on the tricky subjects above.
- `test_patching.py`: inserting a model's own key at its own position and layer leaves the greedy output identical to the unpatched run (sample of facts, all layers); the hook is gone after prefill.
- `test_splits.py`: no subject appears in more than one split.
- `test_controls.py` (GPU, small): the random-rotation control stays below 3% on one pair.

## Compute

- One GPU with 48–80 GB (A100, H100 or L40S) covers models up to 9B in bfloat16. Gemma-2-27B needs 80 GB.
- Extract keys once and cache them; never recompute without a reason.
- Expected total: under about 80 GPU-hours (estimate). Log GPU time per run.

## Human setup (done before Claude Code starts)

- Hugging Face account and access granted for `meta-llama/Llama-3.2-3B` and `google/gemma-2-9b`; `HF_TOKEN` set.
- GPU rental account; Python 3.11 or newer.
- GitHub repo created; `PREREGISTRATION.md` (OSF https://osf.io/zb4pu) and `PREREGISTRATION_2.md` (OSF https://osf.io/vw5d4) committed and timestamped before Milestone 2 analyses.
- OpenReview profile created (moderation can take up to two weeks without an institutional email).
- arXiv endorser lined up for cs.LG.
