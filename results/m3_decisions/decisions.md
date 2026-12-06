# Milestone 3 decisions (Registration 3) — confirmatory (Registration 3; Gate 1c passed)

Gate 1c: PASS (12 of 12 pairs meet the per-pair criteria under map A). Included pairs: 12 of 12.
Template T sha256 `94a2a4c7c56ce1088cd678b57a01639c559fdd3bb139a09abc683ff4aa28e8fa`. Thresholds are inclusive. Decisions use included pairs only; other pairs are listed and marked.

| hypothesis | verdict | criteria |
|---|---|---|
| H1 read late, write early | **SUPPORTED** | median Δ +0.448 (≥ 0.15: met); Δ > 0 in 100% of 12 pairs (≥ 75%: met) |
| H2 relative depth predicts transfer | **SUPPORTED** | (a) median ρ_T 0.929 (≥ 0.70: met); (b) ρ_T − ρ_kNN ≥ 0.30 in 12 of 12 pairs (≥ 75%: met); median ρ_kNN 0.140 |
| H3 good layers without a search | **SUPPORTED** | (a) within 5 points in 10 of 12 pairs (≥ 50%: met); (b) median ratio 0.961 (≥ 0.80: met) |
| H4 the two directions peak far apart | **SUPPORTED** | D ≥ 0.30 in 6 of 6 unordered pairs (≥ 75%); D from 0.50 to 0.65 |
| H5 missing start tokens distort map F | **NOT SUPPORTED** on the testable parts; part(s) c untestable | affected models: olmo-2-7b, qwen3-8b; (a) not met; (b) median gain +9.1 points over 10 pairs (≥ 5: met); (c) median abs gain – over 0 pairs (≤ 2: untestable) |

## H1: transfer peaks and Δ (map A, validation; 95% bootstrap CI over validation facts)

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

## H2: Spearman ρ with the validation transfer surface (map A) across grid cells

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

## H3: test transfer under map A at the template-selected cell and at the validation-selected cell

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

## H4: distance D between the two directions' transfer peaks on the (X depth, Y depth) plane

Misses (descriptive): mean distance from a score's peak-region centroid to the two transfer peaks; any score that is the same for both directions misses by at least D/2.

| X, Y | both included | X→Y peak | Y→X peak | D | D/2 | mutual kNN raw | mutual kNN z | CKA raw | CKA z |
|---|---|---|---|---|---|---|---|---|---|
| llama-3.1-8b, olmo-2-7b | yes | (0.75, 0.34) | (0.34, 0.78) | 0.597 | 0.298 | 0.300 | 0.336 | 0.299 | 0.298 |
| llama-3.1-8b, deepseek-7b | yes | (0.72, 0.34) | (0.32, 0.78) | 0.601 | 0.300 | 0.322 | 0.418 | 0.780 | 0.311 |
| llama-3.1-8b, qwen3-8b | yes | (0.70, 0.45) | (0.33, 0.79) | 0.498 | 0.249 | 0.260 | 0.362 | 0.249 | 0.249 |
| olmo-2-7b, deepseek-7b | yes | (0.80, 0.33) | (0.34, 0.80) | 0.654 | 0.327 | 0.329 | 0.356 | 0.328 | 0.327 |
| olmo-2-7b, qwen3-8b | yes | (0.73, 0.46) | (0.36, 0.89) | 0.573 | 0.286 | 0.287 | 0.297 | 0.287 | 0.289 |
| deepseek-7b, qwen3-8b | yes | (0.66, 0.46) | (0.33, 0.89) | 0.543 | 0.271 | 0.274 | 0.411 | 0.272 | 0.271 |

## H5: start tokens, position-0 keys and the gain of map A over map F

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
