# Registration 2: why geometric similarity misses where one LLM can use another's representations

**Author:** Juan Diego Donneys (independent researcher)
**Written:** 2 December 2026, after Milestone 1 and before any Milestone 2 model was run.
**Relation to Registration 1:** Registration 1 (OSF, https://osf.io/zb4pu, 1 December 2026) remains the record for Milestone 1. This document fixes the confirmatory plan for Milestone 2. Code and results: github.com/JuanDiegoDC/platos_key (private until publication); Milestone 1 results at commit 308a598.

## 1. Why a second registration

Registration 1 made P1–P4 confirmatory only if a replication gate (Gate 1) passed on the six Milestone 1 directed pairs. Gate 1 failed: 1 of the 6 pairs passed, and the outcome is the same when the two pairs with fewer than 200 test facts are excluded (1 of 4). Under Registration 1's decision rule, Milestone 1 is reported as a replication result, and P1–P4 are not tested confirmatorily on Milestone 1 pairs. All Milestone 1 results are reported in full.

This registration sets out confirmatory tests on new data: the four Milestone 2 models. No recall, keys, maps, transfer or similarity have been computed for any of them. Gemma-2-9B was loaded once during Milestone 1 for an identity check (inserting the model's own hidden state at its own position leaves its output unchanged), which produced no data used here. Milestone 1 serves as pilot data.

## 2. Pilot data: Milestone 1

Test set, at the validation-selected layer pair. Depth = (ℓ + 1) / number of layers. Best control = the highest of the random-map (maximum over 5 seeds), shuffled-Procrustes, recipient-mean and no-swap controls.

| Directed pair | Test facts | Donor layer (depth) | Recipient layer (depth) | Transfer % [95% CI] | Self-swap % | Best control % |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B → Granite-3.1-2B | 182 | 0 (0.04) | 8 (0.23) | 4.5 [1.7, 7.9] | 33.1 | 0.0 |
| Granite-3.1-2B → Qwen2.5-1.5B | 182 | 22 (0.57) | 15 (0.57) | 17.4 [12.3, 23.0] | 42.1 | 0.6 |
| Qwen2.5-1.5B → Llama-3.2-3B | 210 | 10 (0.39) | 9 (0.36) | 41.1 [33.8, 47.4] | 58.5 | 1.0 |
| Llama-3.2-3B → Qwen2.5-1.5B | 210 | 18 (0.68) | 9 (0.36) | 34.3 [28.0, 40.6] | 32.9 | 1.0 |
| Granite-3.1-2B → Llama-3.2-3B | 269 | 24 (0.62) | 10 (0.39) | 37.1 [31.1, 43.1] | 52.4 | 1.1 |
| Llama-3.2-3B → Granite-3.1-2B | 269 | 18 (0.68) | 12 (0.33) | 32.2 [26.2, 37.8] | 34.1 | 0.7 |

What this registration takes from Milestone 1:

1. Transfer replicated. In five of six pairs it reached 17.4–41.1%, with every control at or below 1.1%. Four of six pairs met both transfer criteria of Gate 1.
2. Gate 1 failed on the depth window. In the four pairs that met the transfer criteria, the recipient layer sat at 0.33–0.39 of depth and the donor layer at 0.39–0.68, three of them at 0.62–0.68.
3. With Llama-3.2-3B as donor, the selected layer was the deepest in the grid, which stopped at 70% of depth, and the validation transfer surface for Llama→Qwen rises toward that edge.
4. Qwen→Granite transfer was near zero at every donor layer above 0, and its surface was almost constant across donor layers 1 to 18.
5. Transfer surfaces had broad plateaus, so the single best cell is a noisy estimate of where transfer peaks.
6. Restricting the rotation to the span of the training keys changed test transfer by at most 1.9 points, although the maps were fitted on 525–747 facts for keys 1,536–3,072 numbers wide.

## 3. Hypotheses and decision thresholds (Milestone 2)

All analyses use the 12 directed pairs among the four Milestone 2 models. "Support" requires every listed criterion.

**Per-pair replication criteria.** Test transfer at the validation-selected layer pair is above zero, at least 10× the best control, and at least 0.5× the self-swap reference. (Milestone 1: 4 of 6 pairs.)

**Gate 1b, replication.** At least 6 of the 12 pairs meet the per-pair criteria. Evaluated once, on the first complete Milestone 2 sweep. There is no depth window: where transfer peaks is now tested by P5. If Gate 1b fails, P1–P5 are run and reported as exploratory.

**Included pairs.** P1–P5 use the pairs that meet the per-pair criteria and have at least 200 test facts. All other pairs are reported but left out, because peak locations and correlations are undefined on a surface that is near zero everywhere (Milestone 1, Qwen→Granite).

**Peak location.** The peak of a surface over the layer grid is the mean (donor depth, recipient depth) of all grid cells whose value is at least 90% of the surface's maximum. Surfaces use validation facts.

**P1, similarity measures are dominated by high-variance directions.** For each included pair and each grid cell, compute mutual kNN (k = 10, cosine; primary) and linear CKA (secondary) between donor keys at ℓA and recipient keys at ℓB on validation facts, on raw keys and on per-dimension z-scored keys (train statistics; primary standardization; removing the top m ∈ {1, 2, 4, 8} principal components is secondary).
Support: moving from raw to z-scored keys (a) shrinks the median distance between the similarity peak and the transfer peak (Euclidean, in depth units) by at least 0.10, and (b) raises the median Spearman correlation between similarity and transfer across grid cells by at least 0.20. Both are judged on mutual kNN.

**P2, a function-aware score predicts transfer.** As in Registration 1: rotated-probe accuracy (RPA) is the recipient's answer probe at ℓB applied to the donor's Procrustes-mapped keys from ℓA, scored on validation facts as top-1 accuracy among the relation's candidate answers.
Support: (a) the median across included pairs of Spearman ρ(RPA, transfer) over grid cells is at least 0.70; (b) RPA's ρ exceeds raw mutual kNN's ρ by at least 0.30 in at least 75% of included pairs; (c) in at least 75% of included pairs, test transfer at the RPA-selected layer pair is within 5 percentage points of test transfer at the validation-selected pair.

**P3, the transferable information sits in low-variance directions.** As in Registration 1: at each pair's selected layers, swap only the top-k directions of the mapped key in (a) the recipient's PCA basis or (b) the recipient's probe basis (top-k right singular vectors of the probe weights, orthonormalized); all other components are set to the recipient's training mean; k ∈ {8, 16, 32, 64, 128, 256}.
Support: probe-restricted transfer exceeds PCA-restricted transfer by at least 5 percentage points at every k ≤ 64 in at least 75% of included pairs, and the median-pair difference at k = 32 has a 95% bootstrap CI that excludes zero. The variance captured by each basis is reported with every curve.

**P4, a rotation suffices when spectra match.** As in Registration 1: spectral mismatch is the mean absolute difference between the donor's and recipient's cumulative explained-variance curves at the selected layers, over components 1 to min(d_A, d_B, n_train − 1).
Support: Spearman ρ between (rescaled ridge accuracy − rotation accuracy) and spectral mismatch is at least 0.5. With at most 12 pairs this test is low-powered and will be reported as such.

**P5 (new), the best layer to read a key is deeper than the best layer to write it.** For each included pair, Δ = donor peak depth − recipient peak depth, using the transfer peak defined above.
Support: (a) the median Δ across included pairs is at least 0.15, and (b) Δ > 0 in at least 75% of included pairs. Each pair's Δ is reported with a 95% bootstrap CI over validation facts. Secondary and descriptive: for each model, its mean peak depth as donor (three pairs) minus its mean peak depth as recipient (three pairs). Pilot (Milestone 1, selected layers, the four pairs meeting the transfer criteria): Δ = 0.03, 0.23, 0.32 and 0.35.

**Decision rule (Gate 2).** As in Registration 1: if at least one of P1–P3 is supported, the paper reports the supported mechanism with all other results; if none is supported, the paper reports what does not explain the dissociation, together with the toy theory. P4 and P5 are reported against their thresholds in either case.

## 4. Design

Changes from Registration 1 are marked (changed).

- **Models (base only, changed):** Qwen/Qwen2.5-7B, mistralai/Mistral-7B-v0.3, google/gemma-2-9b (eager attention) and tiiuae/Falcon3-7B-Base. All 12 directed pairs, all cross-family. Milestone 1 models are not part of the confirmatory set.
- **Data (changed, recorded in DEVIATIONS.md on 1 December 2026 before any key, map or transfer result):** LRE factual relations plus CounterFact (Meng et al., 2022), keeping relations with at least 20 effective answers (1 / Σ p_o², where p_o is the share of a relation's facts with answer o) and answers that are stable over time. Facts file sha256 beginning 5e1c225f (commit 2dec260). Prompts: the first LRE template per relation and each CounterFact record's own prompt, with no in-context examples.
- **Unchanged from Registration 1:** recall filter (greedy decoding, 8 new tokens, normalized starts-with match, facts recalled by both models of a pair); splits (by subject, 60/20/20, fixed seed, at most 5,000 training facts); swap (prefill only, at the last subject token); map (orthogonal Procrustes with one global scale); self-swap reference; controls (random semi-orthogonal map with 5 seeds, Procrustes on shuffled correspondences, recipient mean key, no swap).
- **Layer grid (changed):** every layer for models with up to 28 layers, otherwise every second layer, over the full depth of both models. Registration 1 stopped at 70% of depth.
- **Reported alongside, not used in any decision:** the span-restricted map; a within-relation chance rate (the probability that another fact of the same relation has the donor's answer, computed without replacement and weighted by each relation's share of test facts); the noise-floor check (flagged if more than 2% of test outcomes change at batch size 1).
- **Computation:** the Procrustes SVD may be computed in the space spanned by the training facts or on the GPU, once tests show agreement with the reference implementation. When the default routine fails to converge, a slower LAPACK routine is used, as in Milestone 1. Neither changes any estimate.

## 5. Statistics

Unchanged from Registration 1. Accuracies carry 95% bootstrap CIs (1,000 resamples over facts). Correlations are Spearman's ρ across grid cells within each pair, summarized by the median across included pairs. Adjacent layers are not independent, so permutation p-values are descriptive. Decisions use the thresholds in Section 3, and the five predictions are tested separately. Everything not listed in Section 3 is exploratory.

## 6. Exclusions and reporting

- **Excluded a priori:** facts not recalled by both models; the relations excluded in CLAUDE.md and DEVIATIONS.md; from P1–P5, pairs with fewer than 200 test facts or that fail the per-pair criteria (these are still reported).
- **Reported regardless of outcome:** every pair, every prediction, every control, Gate 1b, and Milestone 1 in full, including its failed Gate 1.
- **Exploratory, not confirmatory:** P1–P5 on Milestone 1 pairs; pairs that mix Milestone 1 and Milestone 2 models, including within-family Qwen pairs; remedies for collapsed maps such as Milestone 1's Qwen→Granite (for example, Procrustes on z-scored keys); few-shot prompts and the second template; other seeds; per-relation breakdowns; rescue of "dark memories"; any 27B pair.

## 7. Deviations and timeline

Any change to models, data, splits, metrics, layer grid or thresholds is recorded in DEVIATIONS.md with its date and reason before the affected analysis is run. Gate 1b is evaluated once, on the first complete Milestone 2 sweep, with a target date of 20 December 2026.
