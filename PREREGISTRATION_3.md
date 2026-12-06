# Registration 3: why geometric similarity misses where one LLM can use another's representations

**Author:** Juan Diego Donneys (independent researcher)
**Written:** 5 December 2026, after Milestone 2 and its exploratory follow-ups (Blocks F and G), and before any Milestone 3 model was run.
**Relation to earlier registrations:** Registration 1 (https://osf.io/zb4pu) and Registration 2 (https://osf.io/vw5d4) remain the records for Milestones 1 and 2. This document fixes the confirmatory plan for Milestone 3. Code and results: github.com/JuanDiegoDC/platos_key (private until publication). Milestone 2 confirmatory results: tag m2-confirmatory (commit f4754a8). Exploratory follow-ups: Block F (commit 073e6ef, notes/m2x_report.md) and Block G (commit 53f163a, notes/m2x_scale_report.md).

## 1. Why a third registration

Registration 2's replication gate passed (9 of 12 pairs) and its prediction P5 was supported: the best layer to read a key in the donor is deeper than the best layer to write it in the recipient (median Δ 0.51; Δ > 0 in 9 of 9 included pairs). P1–P4, four candidate explanations of why geometric similarity misses where transfer works, were not supported. Under Registration 2's decision rule, the Milestone 2 report describes what does not explain the dissociation.

Exploratory analyses of the Milestone 2 data (Blocks F and G, labelled exploratory throughout) then produced three findings that this registration tests on new models:

1. **Direction.** For two models X and Y, transfer X→Y and transfer Y→X peak at widely separated cells of the same (X depth, Y depth) plane. Mutual kNN, CKA and any other score that gives a layer pair the same value whichever model is the donor has one surface for both directions, so it cannot sit near both peaks.
2. **Depth.** A template that depends only on (donor depth, recipient depth), built from other pairs' transfer surfaces, predicts a held-out pair's surface far better than any similarity score, and selects layers that transfer nearly as well as a full search.
3. **Start tokens.** In models whose tokenizer adds no start token, the few facts whose subject is the first token of the prompt have keys tens to hundreds of times larger than typical. These keys distort the mean, rotation and Frobenius scale of the map. All three Milestone 2 failures (transfer into Qwen2.5-7B) came from this. A map fitted without such keys (map A, Section 4) meets the per-pair criteria in all 12 pairs.

No recall, keys, maps, transfer or similarity have been computed for any Milestone 3 model. For the models in Section 4, only the Hugging Face configuration files (layer count, hidden size, tokenizer start-token settings) and access status were read.

## 2. Pilot data: Milestone 2 and its exploratory follow-ups

Test set, each map at its own validation-selected layer pair. Map F = span-restricted map with the Frobenius scale (Registration 2's reported variant); map A = Section 4. Gain = A − F. Δ = donor peak depth − recipient peak depth under map A (validation; every 95% bootstrap CI above zero).

| Directed pair | F: transfer % | A: transfer % | Gain (points) | A: transfer / self-swap | A: Δ |
|---|---|---|---|---|---|
| Qwen2.5-7B → Mistral-7B-v0.3 | 24.5 | 32.7 | 8.2 | 0.76 | 0.53 |
| Qwen2.5-7B → Gemma-2-9B | 27.7 | 33.7 | 6.0 | 0.66 | 0.40 |
| Qwen2.5-7B → Falcon3-7B | 32.4 | 38.6 | 6.2 | 0.89 | 0.35 |
| Mistral-7B-v0.3 → Qwen2.5-7B | 10.4 | 32.0 | 21.6 | 0.86 | 0.29 |
| Mistral-7B-v0.3 → Gemma-2-9B | 34.9 | 34.9 | 0.0 | 0.69 | 0.27 |
| Mistral-7B-v0.3 → Falcon3-7B | 29.2 | 36.4 | 7.2 | 0.71 | 0.43 |
| Gemma-2-9B → Qwen2.5-7B | 15.7 | 36.0 | 20.3 | 0.78 | 0.32 |
| Gemma-2-9B → Mistral-7B-v0.3 | 33.0 | 33.0 | 0.0 | 0.81 | 0.34 |
| Gemma-2-9B → Falcon3-7B | 38.8 | 42.1 | 3.3 | 0.81 | 0.40 |
| Falcon3-7B → Qwen2.5-7B | 12.9 | 26.2 | 13.3 | 0.66 | 0.39 |
| Falcon3-7B → Mistral-7B-v0.3 | 25.2 | 28.8 | 3.6 | 0.64 | 0.47 |
| Falcon3-7B → Gemma-2-9B | 34.3 | 34.3 | 0.0 | 0.68 | 0.47 |

What this registration takes from them:

1. **Map A.** All 12 pairs meet Registration 2's per-pair criteria (9 of 12 under the registered map). Test transfer 26.2–42.1% (median 34.0), a median 0.73 of the self-swap reference. The best control is at most 1.6%.
2. **Read late, write early.** Under map A, median Δ is 0.40 (0.27–0.53), and Δ > 0 in 12 of 12 pairs. Inside a single model (each model's own keys moved between its layers), the same asymmetry is about a fifth as large (Δ 0.05–0.12); this is not tested here.
3. **Depth.** Spearman ρ between a rank-1 depth template and a held-out pair's validation surface had a median of 0.91 leaving one pair out, and 0.89–0.92 leaving one model out (map A surfaces). Raw mutual kNN reached 0.17 and CKA −0.21 (Milestone 2 primary surfaces). A template fitted on Milestone 2 reached 0.84–0.93 on four Milestone 1 pairs (other models). At the template-selected cell, with the pair's model held out, test transfer had a median of 31.1% against 34.0% at the validation-selected cell. It was within 5 points in 8 and 9 of 12 pairs.
4. **Direction.** Under map A, the two directions' transfer peaks lie 0.43–0.65 apart (depth units) in all six unordered pairs. On the Milestone 2 primary surfaces, the two directions' surfaces were negatively rank-correlated in every unordered pair (−0.37 to −0.13).
5. **Start tokens.**
   - Qwen2.5-7B and Falcon3-7B add no start token. 10 and 16 of their recalled facts have the last subject token at sequence position 0, with keys about 168 and 21 times the median norm. Mistral-7B-v0.3 and Gemma-2-9B add one and have no such facts.
   - The gain of map A over map F has a median of 6.7 points over the 10 pairs that involve Qwen or Falcon, and 0.0 over the 2 pairs between Mistral and Gemma.

## 3. Hypotheses and decision thresholds (Milestone 3)

All analyses use the 12 directed pairs among the four Milestone 3 models and map A, unless stated. "Support" requires every listed criterion.

**Per-pair criteria (unchanged).** Test transfer at the validation-selected layer pair is above zero, at least 10× the best control, and at least 0.5× the self-swap reference.

**Gate 1c, replication.** At least 6 of the 12 pairs meet the per-pair criteria. It is evaluated once, on the first complete Milestone 3 sweep. If Gate 1c fails, H1–H5 are run and reported as exploratory.

**Included pairs.** Pairs that meet the per-pair criteria and have at least 200 test facts.

**Peak location (unchanged).** The mean (donor depth, recipient depth) of all grid cells whose validation transfer is at least 90% of the surface's maximum. Depth = (ℓ + 1) / number of layers.

**H1, read late, write early (replicates P5).** Δ = donor peak depth − recipient peak depth.
Support: the median Δ across included pairs is at least 0.15, and Δ > 0 in at least 75% of included pairs. Each Δ is reported with a 95% bootstrap CI over validation facts.

**H2, relative depth predicts where transfer works.** The template T (Section 4) comes from Milestone 2 pairs only and is frozen before any Milestone 3 computation. For each included pair:
- ρ_T is the Spearman ρ across grid cells between T, interpolated to the pair's layers, and the pair's validation transfer surface.
- ρ_kNN is the same quantity for raw mutual kNN (k = 10, cosine, validation facts).

Support: (a) the median ρ_T is at least 0.70; (b) ρ_T − ρ_kNN is at least 0.30 in at least 75% of included pairs.

**H3, good layers without a search.** The template-selected cell is the cell of the pair's grid where the interpolated T is largest (ties: lower donor layer, then lower recipient layer).
Support: (a) test transfer at the template-selected cell is within 5 percentage points of test transfer at the validation-selected cell in at least 50% of included pairs; (b) the median across included pairs of the ratio of the two is at least 0.80.

**H4, the two directions peak far apart.** For each unordered pair whose two directions are both included, D is the Euclidean distance between the two directions' transfer peaks on the (X depth, Y depth) plane.
Support: D ≥ 0.30 in at least 75% of such unordered pairs. At least two such pairs are needed; otherwise H4 is reported as untestable.
By the triangle inequality, any score that gives a layer pair the same value whichever model is the donor then misses the two transfer peaks by at least D/2 on average. The misses of mutual kNN and CKA, raw and z-scored, are reported against that floor (descriptive).

**H5, missing start tokens distort the Frobenius-scale map.** Each model's start-token status is read from its tokenizer's output on the prompts before any recall run. The configuration files lead us to expect that Qwen3-8B-Base and OLMo-2-1124-7B add none, and that DeepSeek-LLM-7B-base and Llama-3.1-8B add one. An "affected model" is a model without a start token that has at least 5 position-0 facts among its training facts. Map F (Section 4) is swept over the same grid as map A.
Support:
- (a) In every affected model, the keys of its position-0 training facts have a norm at least 10× the layer's median training-key norm at a majority of grid layers.
- (b) The gain in test transfer of map A over map F, each at its own validation-selected cell, has a median of at least 5 points over pairs that involve at least one affected model.
- (c) The median absolute gain is at most 2 points over pairs between two models that add a start token.

If no Milestone 3 model is affected, or no pair joins two start-token models, the parts that cannot be evaluated are reported as untestable.

**Decision rule.** H1–H5 are judged separately against their thresholds, and all of them are reported in every case. The paper reports Milestone 2 (replication; P5 supported; P1–P4 not supported) and Milestone 3 (Gate 1c and H1–H5) as separate confirmatory tests, and labels Blocks F and G exploratory.

## 4. Design

Changes from Registration 2 are marked (changed).

- **Models (changed):** meta-llama/Llama-3.1-8B, allenai/OLMo-2-1124-7B, deepseek-ai/deepseek-llm-7b-base and Qwen/Qwen3-8B-Base.
  - These are base models from four developers, none used in Milestones 1 or 2. Qwen3 is a new generation from the developer of Qwen2.5.
  - All 12 directed pairs are run.
  - If access to Llama-3.1-8B has not been granted when Milestone 3 starts, it is replaced by marin-community/marin-8b-base (Llama architecture and tokenizer, trained independently). The decision is recorded in DEVIATIONS.md before any recall run.
- **Unchanged from Registration 2:**
  - facts (sha256 beginning 5e1c225f, commit 2dec260), relations and filters;
  - prompts;
  - recall filter;
  - splits;
  - swap (prefill only, at the last subject token);
  - self-swap reference;
  - controls;
  - statistics;
  - layer grid rule: every layer for models with up to 28 layers, otherwise every second layer, over the full depth of both models. Here that gives 16, 16, 15 and 18 layers per axis.
- **Map A (changed; primary).** For each layer pair, drop from fitting the training facts whose key in either model has a norm above 5× the median norm of that model's training keys at that layer. This is the rule of Block F (2c) and Block G, implemented in commit 53f163a. On the remaining training facts:
  - centre each side;
  - fit the orthogonal Procrustes rotation in the span of the training keys (span-restricted, so the map is unique and needs no completion);
  - set one global scale to the ratio of the centred Frobenius norms.
  Every fact is mapped with these means, rotation and scale, including facts that were dropped from the fit. The random-map control (5 seeds) and the shuffled-correspondence control use map A's means and scale.
- **Map F (reported; used only in H5).** The same span-restricted map with no facts dropped.
- **Template T (new).** It is built from the Milestone 2 validation transfer surfaces under map A, all 12 pairs (Block G, commit 53f163a), using the Block F step 1d implementation (commit 073e6ef):
  1. Normalise each surface to its maximum.
  2. Average it within a 10 × 10 grid of depth bins of width 0.1 (donor × recipient).
  3. Average the 12 binned surfaces.
  4. Take the best rank-1 approximation, with nonnegative signs.
  5. For a new pair, evaluate it at each cell by bilinear interpolation between bin centres (0.05 to 0.95), held constant beyond the outer centres.

  T is computed, saved and committed, with its sha256 recorded in notes/milestone_3.md, before any Milestone 3 computation.
- **Similarity (for H2 and H4).** Mutual kNN (k = 10, cosine) and linear CKA, on raw keys and on per-dimension z-scored keys (training statistics), using validation facts, as in Registration 2's P1.
- **Reported alongside, not used in any decision:**
  - map F over the grid and at its selected cell;
  - Registration 2's seeded-completion map at map A's selected cell;
  - the within-relation chance rate, without replacement;
  - the noise-floor check (flagged if more than 2% of test outcomes change at batch size 1).
- **Computation.**
  - One NVIDIA L40S, with the library versions recorded in results/m2_sweep/*/meta.json where they support the new models; otherwise the nearest available, recorded.
  - The default attention implementation, unless a model fails the identity-patch check; then eager attention.
  - OLMo-2's float32 weights are loaded in bfloat16, like the other models.

## 5. Statistics

Unchanged from Registration 2:
- Accuracies carry 95% bootstrap CIs (1,000 resamples over facts).
- Correlations are Spearman's ρ across grid cells within each pair, summarised by the median across included pairs.
- Permutation p-values are descriptive.

Decisions use the thresholds in Section 3, and each hypothesis is tested separately. Everything not listed in Section 3 is exploratory.

## 6. Exclusions and reporting

- **Excluded a priori:**
  - facts not recalled by both models of a pair;
  - the relations excluded in CLAUDE.md and DEVIATIONS.md;
  - from H1–H5, pairs with fewer than 200 test facts or that fail the per-pair criteria (these are still reported).
- **Reported regardless of outcome:** every pair, every hypothesis, every control, and Gate 1c.
- **Exploratory, not confirmatory:**
  - analyses of the P1–P4 type (z-scored similarity, rotated-probe accuracy, probe- and PCA-restricted swaps, ridge maps);
  - within-model grids;
  - attention knockouts;
  - per-relation breakdowns;
  - pairs that mix Milestone 3 models with earlier ones;
  - other exclusion thresholds for map A;
  - toy models.

## 7. Deviations and timeline

Any change to models, data, splits, maps, template, layer grid or thresholds is recorded in DEVIATIONS.md, with its date and reason, before the affected analysis is run. Gate 1c is evaluated once, on the first complete Milestone 3 sweep, with a target date of 12 December 2026.
