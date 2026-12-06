# Measured outliers against the gain of map A over map F — exploratory (after Milestone 3)

Pairs: 24 (12 Milestone 2, 12 Milestone 3); left out for lack of a map F sweep: none.

Gain in percentage points. Inflation = centred Frobenius norm of the pair's training keys over the same norm without the keys map A's rule flags, at map A's selected cell (donor at ℓA, recipient at ℓB).

| milestone | pair | A cell | val gain at A's cell | test gain (own cells) | F cell | donor: flagged (at pos. 0), inflation | recipient: flagged (at pos. 0), inflation |
|---|---|---|---|---|---|---|---|
| M2 | qwen2.5-7b__to__mistral-7b-v0.3 | (25, 8) | +29.3 | +8.3 | (27, 10) | 7 (7), 5.83 | 0 (0), 1.00 |
| M2 | qwen2.5-7b__to__gemma-2-9b | (24, 12) | +29.6 | +6.0 | (26, 16) | 7 (7), 6.93 | 0 (0), 1.00 |
| M2 | qwen2.5-7b__to__falcon3-7b | (9, 9) | +35.0 | +6.2 | (26, 6) | 4 (3), 18.66 | 7 (7), 3.14 |
| M2 | mistral-7b-v0.3__to__qwen2.5-7b | (24, 13) | +23.2 | +21.6 | (8, 17) | 0 (0), 1.00 | 7 (7), 20.72 |
| M2 | mistral-7b-v0.3__to__gemma-2-9b | (20, 14) | +0.0 | +0.0 | (20, 14) | 0 (0), 1.00 | 0 (0), 1.00 |
| M2 | mistral-7b-v0.3__to__falcon3-7b | (22, 7) | +7.2 | +7.2 | (24, 7) | 0 (0), 1.00 | 7 (7), 3.02 |
| M2 | gemma-2-9b__to__qwen2.5-7b | (34, 12) | +29.2 | +20.2 | (24, 14) | 0 (0), 1.00 | 7 (7), 20.98 |
| M2 | gemma-2-9b__to__mistral-7b-v0.3 | (32, 10) | +0.0 | +0.0 | (32, 10) | 0 (0), 1.00 | 0 (0), 1.00 |
| M2 | gemma-2-9b__to__falcon3-7b | (34, 8) | +9.6 | +3.3 | (34, 6) | 0 (0), 1.00 | 6 (6), 2.73 |
| M2 | falcon3-7b__to__qwen2.5-7b | (23, 12) | +24.3 | +13.3 | (4, 7) | 7 (7), 1.77 | 4 (3), 17.99 |
| M2 | falcon3-7b__to__mistral-7b-v0.3 | (23, 12) | +7.2 | +3.6 | (26, 12) | 7 (7), 1.70 | 0 (0), 1.00 |
| M2 | falcon3-7b__to__gemma-2-9b | (23, 16) | +0.0 | +0.0 | (23, 16) | 6 (6), 1.61 | 2 (0), 1.04 |
| M3 | llama-3.1-8b__to__olmo-2-7b | (20, 8) | +0.0 | +0.0 | (20, 8) | 0 (0), 1.00 | 0 (0), 1.00 |
| M3 | llama-3.1-8b__to__deepseek-7b | (20, 8) | +4.9 | +8.4 | (20, 12) | 0 (0), 1.00 | 3 (2), 4.11 |
| M3 | llama-3.1-8b__to__qwen3-8b | (20, 14) | +29.3 | +31.6 | (14, 16) | 0 (0), 1.00 | 7 (7), 11.95 |
| M3 | olmo-2-7b__to__llama-3.1-8b | (22, 10) | +0.0 | +0.0 | (22, 10) | 0 (0), 1.00 | 0 (0), 1.00 |
| M3 | olmo-2-7b__to__deepseek-7b | (24, 10) | +14.4 | +12.1 | (22, 6) | 0 (0), 1.00 | 4 (3), 4.10 |
| M3 | olmo-2-7b__to__qwen3-8b | (20, 14) | +28.3 | +26.7 | (12, 12) | 0 (0), 1.00 | 7 (7), 12.89 |
| M3 | deepseek-7b__to__llama-3.1-8b | (18, 10) | +11.9 | +4.0 | (22, 10) | 3 (2), 2.01 | 0 (0), 1.00 |
| M3 | deepseek-7b__to__olmo-2-7b | (24, 8) | +7.5 | +2.6 | (24, 10) | 4 (3), 1.41 | 0 (0), 1.00 |
| M3 | deepseek-7b__to__qwen3-8b | (22, 16) | +26.1 | +12.6 | (10, 10) | 3 (3), 1.44 | 4 (4), 10.43 |
| M3 | qwen3-8b__to__llama-3.1-8b | (32, 10) | +11.4 | +8.6 | (34, 10) | 7 (7), 2.14 | 0 (0), 1.00 |
| M3 | qwen3-8b__to__olmo-2-7b | (30, 8) | +28.7 | +9.7 | (34, 12) | 7 (7), 2.76 | 0 (0), 1.00 |
| M3 | qwen3-8b__to__deepseek-7b | (30, 10) | +0.4 | -0.9 | (32, 8) | 4 (4), 2.32 | 3 (3), 3.49 |

## Spearman ρ across pairs

| pairs | n | val gain vs recipient inflation | val gain vs donor inflation | test gain vs recipient inflation | test gain vs donor inflation |
|---|---|---|---|---|---|
| both milestones | 24 | 0.35 | 0.44 | 0.67 | -0.09 |
| M2 | 12 | 0.31 | 0.67 | 0.70 | 0.10 |
| M3 | 12 | 0.51 | 0.13 | 0.68 | -0.20 |

## H5(b) and H5(c) with "affected" measured (a side is affected if map A's rule flags at least one of the pair's training keys at A's selected cell)

(b) is close to circular under this definition: where nothing is flagged, A and F are the same map at that cell. (c) is the informative part.

| pairs | (b) pairs with a flagged side | (b) median test gain (≥ 5) | (c) pairs with nothing flagged | (c) median abs test gain (≤ 2) | (c) with nothing flagged at F's cell either: pairs, median abs gain |
|---|---|---|---|---|---|
| M3 | 10 | 9.1 | 2 | 0.0 | 2, 0.0 |
| M2 | 10 | 6.7 | 2 | 0.0 | 2, 0.0 |
| both milestones | 20 | 8.3 | 4 | 0.0 | 4, 0.0 |

## Per model and grid layer (the model's own training facts)

| milestone | model | grid layers | training keys | at position 0 | layers with a flagged key | max flagged at a layer | flagged keys at position 0 (share over layers) | max inflation | median inflation |
|---|---|---|---|---|---|---|---|---|---|
| M2 | qwen2.5-7b | 28 | 987 | 9 | 24 | 10 | 216 of 240 | 30.25 | 20.98 |
| M2 | mistral-7b-v0.3 | 16 | 1563 | 0 | 0 | 0 | 0 of 0 | 1.00 | 1.00 |
| M2 | gemma-2-9b | 21 | 1490 | 0 | 4 | 23 | 0 of 52 | 1.37 | 1.00 |
| M2 | falcon3-7b | 28 | 966 | 10 | 25 | 10 | 249 of 249 | 4.27 | 3.01 |
| M3 | llama-3.1-8b | 16 | 1735 | 0 | 0 | 0 | 0 of 0 | 1.00 | 1.00 |
| M3 | olmo-2-7b | 16 | 1170 | 8 | 0 | 0 | 0 of 0 | 1.00 | 1.00 |
| M3 | deepseek-7b | 15 | 1075 | 3 | 14 | 4 | 39 of 53 | 9.64 | 2.38 |
| M3 | qwen3-8b | 18 | 953 | 10 | 14 | 10 | 140 of 140 | 19.11 | 7.33 |
