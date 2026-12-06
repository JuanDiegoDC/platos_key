# Milestone 3 report (Block H) — confirmatory (Registration 3; Gate 1c passed)

Registration 3: https://osf.io/d37us (text `PREREGISTRATION_3.md`, commit c654c01), filed 6 December 2026 before any Milestone 3 computation. Models: meta-llama/Llama-3.1-8B, allenai/OLMo-2-1124-7B, deepseek-ai/deepseek-llm-7b-base, Qwen/Qwen3-8B-Base; 12 directed pairs. Every number below is read from a saved run under `results/m3_*/`.

## 1. Template, start tokens, position-0 facts

- Template T sha256 `94a2a4c7c56ce1088cd678b57a01639c559fdd3bb139a09abc683ff4aa28e8fa` (`results/m3_template/`, frozen and pushed before any Milestone 3 tokenizer or model was loaded). In-sample check on the 12 Milestone 2 surfaces: Spearman ρ median 0.923 (range 0.889 to 0.965).
- Identity-patch check: llama-3.1-8b passes with default attention; olmo-2-7b passes with default attention; deepseek-7b passes with default attention; qwen3-8b passes with default attention.

| model | adds a start token (tokenizer output) | Registration 3 expected | recalled primary facts | position-0 facts: train / val / test | affected (H5) |
|---|---|---|---|---|---|
| meta-llama/Llama-3.1-8B | yes | yes | 2988 | 0 / 0 / 0 | no |
| allenai/OLMo-2-1124-7B | no | no | 2007 | 8 / 0 / 2 | yes |
| deepseek-ai/deepseek-llm-7b-base | no | yes (**differs**) | 1868 | 3 / 0 / 0 | no |
| Qwen/Qwen3-8B-Base | no | no | 1639 | 10 / 0 / 1 | yes |

## 2. Recall and pair counts (primary facts)

Primary facts: 9032.

| model | recalled | recall % | train | val | test |
|---|---|---|---|---|---|
| llama-3.1-8b | 2988 | 33.1 | 1735 | 619 | 634 |
| olmo-2-7b | 2007 | 22.2 | 1170 | 418 | 419 |
| deepseek-7b | 1868 | 20.7 | 1075 | 409 | 384 |
| qwen3-8b | 1639 | 18.1 | 953 | 352 | 334 |

| unordered pair | shared facts | train | val | test | flags |
|---|---|---|---|---|---|
| deepseek-7b, llama-3.1-8b | 1578 | 907 | 346 | 325 | – |
| deepseek-7b, olmo-2-7b | 1342 | 771 | 295 | 276 | shared<1500 |
| deepseek-7b, qwen3-8b | 1115 | 647 | 243 | 225 | shared<1500 |
| llama-3.1-8b, olmo-2-7b | 1622 | 938 | 343 | 341 | – |
| llama-3.1-8b, qwen3-8b | 1349 | 795 | 282 | 272 | shared<1500 |
| olmo-2-7b, qwen3-8b | 1191 | 693 | 257 | 241 | shared<1500 |

## 3. Per pair under map A (primary map)

Cell = validation-selected (ℓA, ℓB) with (donor depth, recipient depth). Test transfer in % with a 95% bootstrap CI (1,000 resamples over facts). Controls on test at map A's selected cell.

| pair | cell | depths | val % | test % [95% CI] | test pairs | random map: 5 seeds (max) | shuffled | recipient mean | no swap | chance | self-swap ref. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-3.1-8b__to__olmo-2-7b | (20, 8) | (0.66, 0.28) | 45.0 | 42.2 [37.2, 47.5] | 341 | 0.0 0.3 0.9 0.6 0.0 (0.9) | 0.0 | 0.0 | 0.0 | 3.0 | 43.7 |
| llama-3.1-8b__to__deepseek-7b | (20, 8) | (0.66, 0.30) | 43.6 | 46.6 [41.6, 51.9] | 322 | 0.3 0.3 0.0 0.9 1.2 (1.2) | 1.2 | 0.3 | 0.0 | 3.2 | 54.0 |
| llama-3.1-8b__to__qwen3-8b | (20, 14) | (0.66, 0.42) | 31.8 | 36.1 [30.9, 41.6] | 269 | 0.0 0.7 1.5 0.4 0.7 (1.5) | 0.0 | 0.0 | 0.0 | 2.9 | 38.7 |
| olmo-2-7b__to__llama-3.1-8b | (22, 10) | (0.72, 0.34) | 42.4 | 40.8 [35.5, 46.3] | 341 | 0.9 0.6 1.2 0.6 0.3 (1.2) | 0.3 | 0.6 | 0.0 | 3.0 | 52.5 |
| olmo-2-7b__to__deepseek-7b | (24, 10) | (0.78, 0.37) | 48.3 | 44.3 [38.5, 50.5] | 273 | 0.0 0.0 0.0 0.4 0.4 (0.4) | 1.1 | 0.0 | 0.0 | 3.5 | 56.0 |
| olmo-2-7b__to__qwen3-8b | (20, 14) | (0.66, 0.42) | 31.1 | 29.7 [23.3, 35.6] | 236 | 0.4 0.4 0.4 0.4 0.4 (0.4) | 0.8 | 0.4 | 0.0 | 2.8 | 41.1 |
| deepseek-7b__to__llama-3.1-8b | (18, 10) | (0.63, 0.34) | 44.2 | 41.3 [36.3, 46.9] | 322 | 0.3 0.0 0.6 0.0 1.2 (1.2) | 0.6 | 0.0 | 0.0 | 3.2 | 57.5 |
| deepseek-7b__to__olmo-2-7b | (24, 8) | (0.83, 0.28) | 44.9 | 44.0 [38.1, 49.8] | 273 | 0.4 0.4 0.0 0.7 0.0 (0.7) | 0.4 | 0.0 | 0.0 | 3.5 | 51.3 |
| deepseek-7b__to__qwen3-8b | (22, 16) | (0.77, 0.47) | 32.8 | 34.1 [28.3, 40.8] | 223 | 0.9 0.0 0.0 0.0 0.9 (0.9) | 0.4 | 0.0 | 0.0 | 3.1 | 41.7 |
| qwen3-8b__to__llama-3.1-8b | (32, 10) | (0.92, 0.34) | 39.6 | 43.5 [37.2, 49.5] | 269 | 0.4 0.7 0.4 1.1 0.7 (1.1) | 0.4 | 0.7 | 0.0 | 2.9 | 53.5 |
| qwen3-8b__to__olmo-2-7b | (30, 8) | (0.86, 0.28) | 41.3 | 38.1 [31.4, 44.5] | 236 | 0.4 0.0 0.0 0.4 1.3 (1.3) | 0.8 | 0.4 | 0.0 | 2.8 | 47.5 |
| qwen3-8b__to__deepseek-7b | (30, 10) | (0.86, 0.37) | 45.8 | 43.9 [37.7, 50.7] | 223 | 0.4 0.4 0.4 0.4 0.4 (0.4) | 0.4 | 0.9 | 0.0 | 3.1 | 55.6 |

Per-pair criteria (test transfer > 0, ≥ 10× best control, ≥ 0.5× self-swap reference), noise floor, and maps reported alongside (map F at its own validation-selected cell; Registration 2's seeded-completion map at map A's cell).

| pair | test % (A) | 10× best control | 0.5× self-swap | criteria | test facts | included | noise floor (batch 1): outcomes changed | map F: cell, test % [95% CI] | seeded completion at A's cell: test % | facts dropped by A at its cell |
|---|---|---|---|---|---|---|---|---|---|---|
| llama-3.1-8b__to__olmo-2-7b | 42.2 | 8.8 | 21.8 | pass | 341 | yes | 1 of 341 (0.3%) | (20, 8) 42.2 [37.2, 47.5] | 41.1 | 0 of 938 |
| llama-3.1-8b__to__deepseek-7b | 46.6 | 12.4 | 27.0 | pass | 325 | yes | 2 of 322 (0.6%) | (20, 12) 38.2 [33.5, 43.8] | 34.5 | 3 of 907 |
| llama-3.1-8b__to__qwen3-8b | 36.1 | 14.9 | 19.3 | pass | 272 | yes | 8 of 269 (3.0%) FLAG | (14, 16) 4.5 [2.2, 7.1] | 0.4 | 7 of 795 |
| olmo-2-7b__to__llama-3.1-8b | 40.8 | 11.7 | 26.2 | pass | 341 | yes | 1 of 341 (0.3%) | (22, 10) 40.8 [35.5, 46.3] | 40.5 | 0 of 938 |
| olmo-2-7b__to__deepseek-7b | 44.3 | 11.0 | 28.0 | pass | 276 | yes | 3 of 273 (1.1%) | (22, 6) 32.2 [26.4, 37.7] | 27.1 | 4 of 771 |
| olmo-2-7b__to__qwen3-8b | 29.7 | 8.5 | 20.6 | pass | 241 | yes | 3 of 236 (1.3%) | (12, 12) 3.0 [0.8, 5.1] | 2.5 | 7 of 693 |
| deepseek-7b__to__llama-3.1-8b | 41.3 | 12.4 | 28.7 | pass | 325 | yes | 3 of 322 (0.9%) | (22, 10) 37.3 [32.3, 42.9] | 30.7 | 3 of 907 |
| deepseek-7b__to__olmo-2-7b | 44.0 | 7.3 | 25.6 | pass | 276 | yes | 0 of 273 (0.0%) | (24, 10) 41.4 [35.5, 47.3] | 35.5 | 4 of 771 |
| deepseek-7b__to__qwen3-8b | 34.1 | 9.0 | 20.9 | pass | 225 | yes | 3 of 223 (1.3%) | (10, 10) 21.5 [16.1, 26.9] | 3.1 | 6 of 647 |
| qwen3-8b__to__llama-3.1-8b | 43.5 | 11.2 | 26.8 | pass | 272 | yes | 0 of 269 (0.0%) | (34, 10) 34.9 [28.6, 40.9] | 29.4 | 7 of 795 |
| qwen3-8b__to__olmo-2-7b | 38.1 | 12.7 | 23.7 | pass | 241 | yes | 0 of 236 (0.0%) | (34, 12) 28.4 [22.5, 33.9] | 15.3 | 7 of 693 |
| qwen3-8b__to__deepseek-7b | 43.9 | 9.0 | 27.8 | pass | 225 | yes | 0 of 223 (0.0%) | (32, 8) 44.8 [38.6, 51.6] | 43.0 | 6 of 647 |

Over the 12 pairs under map A: test transfer 29.7–46.6% (median 41.8); transfer / self-swap 0.72–0.97 (median 0.81); best control at most 1.5%; largest random-map control 1.5% (stop rule: 3%).

## 4. Gate 1c and included pairs

**Gate 1c: PASS** — 12 of 12 pairs meet the per-pair criteria under map A (at least 6 needed). Evaluated once, on the complete set of 12 sweeps (2026-12-06T10:13:49+0000).
Included pairs (criteria met and at least 200 test facts): 12 of 12.
H1–H5 are therefore **confirmatory (Registration 3; Gate 1c passed)**.

## 5. H1–H5 against their thresholds

Gate 1c: PASS (12 of 12 pairs meet the per-pair criteria under map A). Included pairs: 12 of 12.
Template T sha256 `94a2a4c7c56ce1088cd678b57a01639c559fdd3bb139a09abc683ff4aa28e8fa`. Thresholds are inclusive. Decisions use included pairs only; other pairs are listed and marked.

| hypothesis | verdict | criteria |
|---|---|---|
| H1 read late, write early | **SUPPORTED** | median Δ +0.448 (≥ 0.15: met); Δ > 0 in 100% of 12 pairs (≥ 75%: met) |
| H2 relative depth predicts transfer | **SUPPORTED** | (a) median ρ_T 0.929 (≥ 0.70: met); (b) ρ_T − ρ_kNN ≥ 0.30 in 12 of 12 pairs (≥ 75%: met); median ρ_kNN 0.140 |
| H3 good layers without a search | **SUPPORTED** | (a) within 5 points in 10 of 12 pairs (≥ 50%: met); (b) median ratio 0.961 (≥ 0.80: met) |
| H4 the two directions peak far apart | **SUPPORTED** | D ≥ 0.30 in 6 of 6 unordered pairs (≥ 75%); D from 0.50 to 0.65 |
| H5 missing start tokens distort map F | **NOT SUPPORTED** on the testable parts; part(s) c untestable | affected models: olmo-2-7b, qwen3-8b; (a) not met; (b) median gain +9.1 points over 10 pairs (≥ 5: met); (c) median abs gain – over 0 pairs (≤ 2: untestable) |

### H1: transfer peaks and Δ (map A, validation; 95% bootstrap CI over validation facts)

| pair | donor peak depth | recipient peak depth | Δ | 95% CI |
|---|---|---|---|---|
| llama-3.1-8b__to__olmo-2-7b | 0.750 | 0.344 | +0.406 | [+0.344, +0.464] |
| llama-3.1-8b__to__deepseek-7b | 0.722 | 0.343 | +0.379 | [+0.337, +0.457] |
| llama-3.1-8b__to__qwen3-8b | 0.695 | 0.451 | +0.244 | [+0.167, +0.369] |
| olmo-2-7b__to__llama-3.1-8b | 0.776 | 0.339 | +0.437 | [+0.402, +0.495] |
| olmo-2-7b__to__deepseek-7b | 0.799 | 0.333 | +0.466 | [+0.414, +0.520] |
| olmo-2-7b__to__qwen3-8b | 0.731 | 0.456 | +0.276 | [+0.240, +0.366] |
| deepseek-7b__to__llama-3.1-8b | 0.785 | 0.315 | +0.470 | [+0.360, +0.488] |
| deepseek-7b__to__olmo-2-7b | 0.803 | 0.344 | +0.459 | [+0.405, +0.536] |
| deepseek-7b__to__qwen3-8b | 0.660 | 0.456 | +0.204 | [+0.156, +0.323] |
| qwen3-8b__to__llama-3.1-8b | 0.787 | 0.327 | +0.460 | [+0.343, +0.575] |
| qwen3-8b__to__olmo-2-7b | 0.893 | 0.362 | +0.531 | [+0.448, +0.587] |
| qwen3-8b__to__deepseek-7b | 0.889 | 0.333 | +0.556 | [+0.472, +0.589] |

### H2: Spearman ρ with the validation transfer surface (map A) across grid cells

| pair | ρ_T (template) | ρ_kNN (raw mutual kNN) | ρ_T − ρ_kNN | mutual kNN z-scored | CKA raw | CKA z-scored |
|---|---|---|---|---|---|---|
| llama-3.1-8b__to__olmo-2-7b | 0.955 | -0.019 | +0.974 | -0.175 | -0.105 | -0.188 |
| llama-3.1-8b__to__deepseek-7b | 0.972 | 0.135 | +0.837 | -0.052 | -0.747 | -0.131 |
| llama-3.1-8b__to__qwen3-8b | 0.918 | 0.154 | +0.765 | -0.000 | 0.177 | 0.020 |
| olmo-2-7b__to__llama-3.1-8b | 0.854 | 0.103 | +0.750 | 0.034 | 0.211 | 0.191 |
| olmo-2-7b__to__deepseek-7b | 0.951 | 0.185 | +0.766 | 0.089 | 0.193 | 0.166 |
| olmo-2-7b__to__qwen3-8b | 0.905 | 0.222 | +0.683 | 0.113 | 0.263 | 0.178 |
| deepseek-7b__to__llama-3.1-8b | 0.897 | 0.041 | +0.856 | -0.021 | 0.115 | 0.114 |
| deepseek-7b__to__olmo-2-7b | 0.953 | 0.030 | +0.923 | -0.027 | 0.080 | -0.038 |
| deepseek-7b__to__qwen3-8b | 0.896 | 0.150 | +0.746 | 0.040 | 0.203 | 0.054 |
| qwen3-8b__to__llama-3.1-8b | 0.847 | 0.143 | +0.704 | 0.059 | 0.229 | 0.143 |
| qwen3-8b__to__olmo-2-7b | 0.939 | 0.137 | +0.802 | 0.073 | 0.134 | 0.049 |
| qwen3-8b__to__deepseek-7b | 0.939 | 0.269 | +0.670 | 0.099 | 0.220 | 0.130 |
| **median, included pairs** | 0.929 | 0.140 | | 0.037 | 0.185 | 0.084 |

### H3: test transfer under map A at the template-selected cell and at the validation-selected cell

| pair | template cell (ℓA, ℓB) | depths | test % [95% CI] | validation cell | test % | difference (points) | ratio |
|---|---|---|---|---|---|---|---|
| llama-3.1-8b__to__olmo-2-7b | (26, 10) | (0.84, 0.34) | 40.8 [35.8, 45.8] | (20, 8) | 42.2 | -1.5 | 0.97 |
| llama-3.1-8b__to__deepseek-7b | (26, 10) | (0.84, 0.37) | 41.9 [37.0, 47.5] | (20, 8) | 46.6 | -4.7 | 0.90 |
| llama-3.1-8b__to__qwen3-8b | (26, 12) | (0.84, 0.36) | 30.5 [24.9, 36.1] | (20, 14) | 36.1 | -5.6 | 0.85 |
| olmo-2-7b__to__llama-3.1-8b | (26, 10) | (0.84, 0.34) | 39.0 [34.0, 44.6] | (22, 10) | 40.8 | -1.8 | 0.96 |
| olmo-2-7b__to__deepseek-7b | (26, 10) | (0.84, 0.37) | 43.2 [37.4, 49.1] | (24, 10) | 44.3 | -1.1 | 0.98 |
| olmo-2-7b__to__qwen3-8b | (26, 12) | (0.84, 0.36) | 25.8 [19.9, 31.4] | (20, 14) | 29.7 | -3.8 | 0.87 |
| deepseek-7b__to__llama-3.1-8b | (24, 10) | (0.83, 0.34) | 38.5 [33.5, 43.8] | (18, 10) | 41.3 | -2.8 | 0.93 |
| deepseek-7b__to__olmo-2-7b | (24, 10) | (0.83, 0.34) | 46.5 [40.3, 52.7] | (24, 8) | 44.0 | +2.6 | 1.06 |
| deepseek-7b__to__qwen3-8b | (24, 12) | (0.83, 0.36) | 24.7 [19.7, 30.9] | (22, 16) | 34.1 | -9.4 | 0.72 |
| qwen3-8b__to__llama-3.1-8b | (30, 10) | (0.86, 0.34) | 44.6 [38.3, 50.6] | (32, 10) | 43.5 | +1.1 | 1.03 |
| qwen3-8b__to__olmo-2-7b | (30, 10) | (0.86, 0.34) | 37.7 [30.5, 44.1] | (30, 8) | 38.1 | -0.4 | 0.99 |
| qwen3-8b__to__deepseek-7b | (30, 10) | (0.86, 0.37) | 43.9 [37.7, 50.7] | (30, 10) | 43.9 | +0.0 | 1.00 |
| **median, included pairs** | | | 39.9 | | 41.8 | | 0.96 |

### H4: distance D between the two directions' transfer peaks on the (X depth, Y depth) plane

Misses (descriptive): mean distance from a score's peak-region centroid to the two transfer peaks; any score that is the same for both directions misses by at least D/2.

| X, Y | both included | X→Y peak | Y→X peak | D | D/2 | mutual kNN raw | mutual kNN z | CKA raw | CKA z |
|---|---|---|---|---|---|---|---|---|---|
| llama-3.1-8b, olmo-2-7b | yes | (0.75, 0.34) | (0.34, 0.78) | 0.597 | 0.298 | 0.300 | 0.336 | 0.299 | 0.298 |
| llama-3.1-8b, deepseek-7b | yes | (0.72, 0.34) | (0.32, 0.78) | 0.601 | 0.300 | 0.322 | 0.418 | 0.780 | 0.311 |
| llama-3.1-8b, qwen3-8b | yes | (0.70, 0.45) | (0.33, 0.79) | 0.498 | 0.249 | 0.260 | 0.362 | 0.249 | 0.249 |
| olmo-2-7b, deepseek-7b | yes | (0.80, 0.33) | (0.34, 0.80) | 0.654 | 0.327 | 0.329 | 0.356 | 0.328 | 0.327 |
| olmo-2-7b, qwen3-8b | yes | (0.73, 0.46) | (0.36, 0.89) | 0.573 | 0.286 | 0.287 | 0.297 | 0.287 | 0.289 |
| deepseek-7b, qwen3-8b | yes | (0.66, 0.46) | (0.33, 0.89) | 0.543 | 0.271 | 0.274 | 0.411 | 0.272 | 0.271 |

### H5: start tokens, position-0 keys and the gain of map A over map F

| model | adds a start token | position-0 training facts | affected | grid layers where every position-0 key ≥ 10× median (median key) | median ratio over layers (smallest key; median key) |
|---|---|---|---|---|---|
| llama-3.1-8b | yes | 0 | no | – | – |
| olmo-2-7b | no | 8 | yes | 0 of 16 (0) | 0.3; 0.3 |
| deepseek-7b | no | 3 | no | – | – |
| qwen3-8b | no | 10 | yes | 14 of 18 (14) | 43.6; 47.1 |

| pair | map A cell | A test % | map F cell | F test % | gain (points) | involves an affected model | both add a start token |
|---|---|---|---|---|---|---|---|
| llama-3.1-8b__to__olmo-2-7b | (20, 8) | 42.2 | (20, 8) | 42.2 | +0.0 | yes | no |
| llama-3.1-8b__to__deepseek-7b | (20, 8) | 46.6 | (20, 12) | 38.2 | +8.4 | no | no |
| llama-3.1-8b__to__qwen3-8b | (20, 14) | 36.1 | (14, 16) | 4.5 | +31.6 | yes | no |
| olmo-2-7b__to__llama-3.1-8b | (22, 10) | 40.8 | (22, 10) | 40.8 | +0.0 | yes | no |
| olmo-2-7b__to__deepseek-7b | (24, 10) | 44.3 | (22, 6) | 32.2 | +12.1 | yes | no |
| olmo-2-7b__to__qwen3-8b | (20, 14) | 29.7 | (12, 12) | 3.0 | +26.7 | yes | no |
| deepseek-7b__to__llama-3.1-8b | (18, 10) | 41.3 | (22, 10) | 37.3 | +4.0 | no | no |
| deepseek-7b__to__olmo-2-7b | (24, 8) | 44.0 | (24, 10) | 41.4 | +2.6 | yes | no |
| deepseek-7b__to__qwen3-8b | (22, 16) | 34.1 | (10, 10) | 21.5 | +12.6 | yes | no |
| qwen3-8b__to__llama-3.1-8b | (32, 10) | 43.5 | (34, 10) | 34.9 | +8.6 | yes | no |
| qwen3-8b__to__olmo-2-7b | (30, 8) | 38.1 | (34, 12) | 28.4 | +9.7 | yes | no |
| qwen3-8b__to__deepseek-7b | (30, 10) | 43.9 | (32, 8) | 44.8 | -0.9 | yes | no |

Alongside, over all 12 pairs: median gain +9.1 points over 10 pairs with an affected model; median absolute gain – over 0 pairs between two start-token models.

## 6. GPU time

| step | runs | wall-clock seconds | hours |
|---|---|---|---|
| 3. identity-patch checks | 4 | 149 | 0.04 |
| 5. recall (02, 02b) | 5 | 431 | 0.12 |
| 5. keys (03) | 4 | 118 | 0.03 |
| 6. sweeps (04, maps A and F) | 12 | 11125 | 3.09 |
| **total** | | **11823** | **3.28** of the 10 h cap |

Per sweep (seconds, including model load, self-swap, both maps' grids, test, controls, batch-1 noise floor): llama-3.1-8b__to__olmo-2-7b 732, llama-3.1-8b__to__deepseek-7b 1041, llama-3.1-8b__to__qwen3-8b 1066, olmo-2-7b__to__llama-3.1-8b 703, olmo-2-7b__to__deepseek-7b 887, olmo-2-7b__to__qwen3-8b 923, deepseek-7b__to__llama-3.1-8b 1151, deepseek-7b__to__olmo-2-7b 978, deepseek-7b__to__qwen3-8b 944, qwen3-8b__to__llama-3.1-8b 1031, qwen3-8b__to__olmo-2-7b 878, qwen3-8b__to__deepseek-7b 791.
Template, start tokens, position-0 counts, Gate 1c, similarity and decisions ran on the CPU.

## 7. Provenance

- Sweep code commit(s): c60de19. GPU: NVIDIA L40S. torch 2.15.0, transformers 5.24.1, tokenizers 0.23.3, numpy 2.4.6 (the versions of the Milestone 2 runs; each run's `meta.json` has the full list).
- Run directories: `results/m3_template`, `m3_start_tokens`, `m3_identity`, `m3_recall`, `m3_keys`, `m3_sweep/{A_outlier_excluded,F_span_frobenius}/<pair>`, `m3_position0`, `m3_gate1c`, `m3_similarity/<pair>`, `m3_decisions`.
- Implementation choices and departures from expectations: DEVIATIONS.md, three entries dated 2026-12-06.


## 8. Flags

1. **DeepSeek adds no start token.** Registration 3 expected `deepseek-llm-7b-base` to add one; its tokenizer adds none. So only Llama-3.1-8B adds a start token, no pair has two start-token models, and **H5(c) is untestable**. No pipeline change (DEVIATIONS.md, 2026-12-06).
2. **H5(a) fails because of OLMo-2.** OLMo-2 is an affected model (8 position-0 training facts), but its position-0 keys are small (about 0.3× the layer median; 0 of 16 grid layers at ≥ 10×). Qwen3 behaves as predicted (14 of 18 layers; median ratio about 44×). Consistently, map A drops no fact for Llama↔OLMo-2 and A = F there (gain 0.0). H5(b) is met (median gain +9.1 points), driven by pairs with Qwen3 as recipient (+31.6, +26.7, +12.6) and several others; H5 as a whole is **not supported**.
3. **Gain of A over F without an affected model.** Llama→DeepSeek gains +8.4 points and DeepSeek→Llama +4.0, although DeepSeek (3 position-0 training facts) is below the "affected" count; map A drops 3 training facts there.
4. **Noise floor.** Llama→Qwen3: 8 of 269 test outcomes (3.0%) change between batch 64 and batch 1; every other pair is at or below 1.3%.
5. **Shared facts under 1,500** for four unordered pairs (1,115 to 1,349); all have at least 200 test facts (225 to 341), so all 12 pairs are included. No CounterFact-style fallback was applied (Registration 3 fixes the data).
6. **H3 misses**: template cell more than 5 points below the validation cell for Llama→Qwen3 (−5.6) and DeepSeek→Qwen3 (−9.4); both have Qwen3 as recipient, whose peak is deeper (about 0.45) than the template's (about 0.35).
7. **H4 misses** of mutual kNN and CKA are descriptive; raw CKA for Llama, DeepSeek misses by 0.780 (its peak sits in a far corner; ρ with transfer −0.747 for Llama→DeepSeek).
8. **DeepSeek decoder** emits U+FFFD for 13 accented letters, so 24 primary facts cannot be recalled by it; encoding and positions are correct (DEVIATIONS.md).
9. **Implementation choices** not fixed by Registration 3 (standard batches of 64, shuffled control within map A's kept facts, H3 judged on the absolute difference, H5(a) judged on every position-0 key, H5(b)/(c) on included pairs) were recorded in DEVIATIONS.md before the sweeps.
10. **Metadata**: `meta.json` of recall, keys and position-0 says `dirty: true` because the tracked step log `results/m3_logs/gpu_time.log` was being appended; code was unchanged from the recorded commit. The log was untracked before the sweeps, whose metadata is clean.
11. **Disk**: Milestone 2 weights of Gemma-2-9B and Qwen2.5-7B were deleted from the Hugging Face cache (tokenizers, results and keys kept).
12. **Not run**: a sweep smoke test on two Milestone 2 models was not executed (it would have loaded models outside the four); it was replaced by a CPU test on the tiny random test model. No model other than the four was loaded.
13. Test-pair counts (e.g. 322) can be below test-fact counts (325): transfer is scored on the donor facts for which the seeded pairing found a recipient prompt; the cause of each unpaired fact was not checked individually in this block.

