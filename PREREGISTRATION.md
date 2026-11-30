# Pre-registration: why geometric similarity misses where one LLM can use another's representations

**Author:** Juan Diego Donneys (independent researcher)
**Registered:** [date of first commit / OSF registration]
**Status:** written before any Milestone 2 analysis was run. The toy-model results cited below are pilot data, collected before registration.

## 1. Background

Cheng, Liu, Yau and Ré ("Plato's Key", Hazy Research blog, 25 November 2026) showed that a closed-form orthogonal rotation plus one global scale lets one base LLM use another's hidden state at the last subject token for factual recall: a median 41% transfer against a 55% self-swap reference, across 20 pairs of 12 models (1.5B–27B). They also found that the mutual-kNN similarity used to support the Platonic Representation Hypothesis selects layers in the first 5% of depth, while transfer peaks at 22–38% of depth. No code or data were released.

## 2. Question

Why does geometric similarity fail to predict where cross-model transfer works, and what does predict it?

## 3. Hypotheses and decision thresholds

All analyses use directed model pairs. "Support" requires every listed criterion.

**H0, replication (Gate 1).** On at least 2 of the 6 Milestone 1 directed pairs, test transfer at the validation-selected layer pair is at least 10× the best control and at least 0.5× the self-swap reference, with both selected layers between 15% and 50% of depth. Failure by 13 December 2026 means the project becomes a replication report, and P1–P4 are not run in the confirmatory form below.

**P1, similarity measures are dominated by high-variance directions.** For each pair, compute mutual kNN (k = 10, cosine; primary) and linear CKA (secondary) over the layer grid on raw keys and on per-dimension z-scored keys (primary standardization; removing the top m ∈ {1, 2, 4, 8} principal components is secondary).
Support: across pairs, moving from raw to z-scored keys (a) shrinks the median distance between the similarity peak and the transfer peak by at least 0.10 of model depth, and (b) raises the median Spearman correlation between similarity and transfer across grid cells by at least 0.20. Both are judged on the primary measure.

**P2, a function-aware score predicts transfer.** The primary predictor is rotated-probe accuracy (RPA). For each model, a ridge probe maps keys at each layer to the model's unembedding vector for the first answer token, scored as top-1 accuracy among the relation's candidate answers. RPA is the recipient's probe at ℓB applied to the donor's Procrustes-mapped keys from ℓA, on validation facts.
Support: (a) the median across pairs of Spearman ρ(RPA, transfer) over grid cells is at least 0.70; (b) RPA's ρ exceeds raw mutual kNN's ρ by at least 0.30 in at least 75% of pairs; (c) in at least 75% of pairs, the test transfer at the RPA-selected layer pair is within 5 percentage points of the test transfer at the validation-selected pair.

**P3, the transferable information sits in low-variance directions.** At each pair's selected layers, swap only the top-k directions of the mapped key in (a) the recipient's PCA basis or (b) the recipient's probe basis (top-k right singular vectors of the probe weights, orthonormalized). All other components are set to the recipient's training mean. k ∈ {8, 16, 32, 64, 128, 256}.
Support: probe-restricted transfer exceeds PCA-restricted transfer by at least 5 percentage points at every k ≤ 64 in at least 75% of pairs, and the median-pair difference at k = 32 has a 95% bootstrap CI that excludes zero.
Interpretation note: the probe basis is supervised and PCA is not. The claim is that directions carrying a small share of variance carry most of the transferable information, so the variance captured by each basis is reported alongside every curve.

**P4, a rotation suffices when spectra match.** Spectral mismatch between donor and recipient keys at the selected layers is the mean absolute difference between their cumulative explained-variance curves over components 1 to min(d_A, d_B, n_train − 1).
Support: across pairs, Spearman ρ between (rescaled ridge accuracy − rotation accuracy) and spectral mismatch is at least 0.5. With about 16 pairs this test is low-powered and will be reported as such. Pilot toy result, collected before registration: rotation matches an unconstrained linear map in rich-regime linear networks (100% vs 100%), but falls below it in the lazy regime (39% vs 100%) and in ReLU networks (22% vs 38%).

**Decision rule (Gate 2).** If at least one of P1–P3 is supported, the paper reports the supported mechanism with all other results. If none is supported, the paper becomes a report of what does not explain the dissociation, together with the toy theory, and every result is still reported.

## 4. Design

- **Models (base only):** Milestone 1 uses Qwen2.5-1.5B, Granite-3.1-2B and Llama-3.2-3B. Milestone 2 adds Qwen2.5-7B, Mistral-7B-v0.3, Gemma-2-9B and Falcon3-7B-Base. Pairs are directed and cover within- and cross-family combinations.
- **Data:** LRE factual relations (Hernandez et al., ICLR 2024). The primary relations (at least 20 distinct answers, stable over time) are listed in CLAUDE.md. Prompt: first template per relation; second template for robustness.
- **Recall filter:** greedy decoding, 8 new tokens. Success if the normalized continuation starts with the normalized answer. Facts must be recalled by both models of a pair.
- **Splits:** by subject, 60/20/20 (train / validation / test), seed fixed. At most 5,000 training facts.
- **Swap:** the donor's mapped key for subject s replaces the recipient's hidden state at the last subject token of its prompt for subject s' (same relation and split, different answer), during the prefill pass only. Success if the recipient generates s's answer.
- **Controls:** random semi-orthogonal map (5 seeds), Procrustes on shuffled correspondences, recipient mean key, and no swap.
- **Layer grid:** every layer up to 28 layers, otherwise every second layer, within the first 70% of depth.

## 5. Statistics

- Accuracies carry 95% bootstrap CIs (1,000 resamples over facts).
- Correlations are Spearman's ρ across grid cells within each pair, summarized by the median across pairs. Adjacent layers are not independent, so permutation p-values are descriptive. Decisions use the effect-size thresholds above.
- The four predictions are tested separately against their own thresholds. Everything not listed in Section 3 is labelled exploratory.

## 6. Exclusions and reporting

- **Excluded a priori:** facts not recalled by both models; the relations excluded in CLAUDE.md; pairs with fewer than 200 test facts (reported, but left out of medians).
- **Reported regardless of outcome:** every pair, every prediction, every control. Failed predictions are reported as failed.
- **Exploratory, not confirmatory:** rescue of "dark memories" in relation to probe-direction strength; within- versus cross-family differences; template robustness; any 27B pair.

## 7. Deviations

Any change to models, data, splits, metrics or thresholds is recorded in DEVIATIONS.md with its date and reason before the affected analysis is run.
