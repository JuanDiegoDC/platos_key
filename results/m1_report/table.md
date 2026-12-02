# Milestone 1 replication table

Accuracies in %, test set, at the validation-selected layer pair; CIs are 95% percentile bootstrap over test facts. Self-swap = recipient's own key, test, at the recipient layer best on validation. Chance = same-relation chance rate (descriptive, not in Gate 1). Depth = (ℓ+1)/n_layers.

| pair | shared test | ℓA (depth) | ℓB (depth) | transfer [CI] | self-swap [CI] | random max | shuffled | recipient mean | no swap | chance | noise flips | span-restricted [CI] (rank) | ≥10× ctrl | ≥½ self | depth | Gate 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b->granite-3.1-2b | 182 | 0 (0.04) | 8 (0.23) | 4.5 [1.7, 7.9] | 33.1 [25.8, 40.4] | 0.0 | 0.0 | 0.0 | 0.0 | 3.9 | 1/178 (0.6) | 5.1 [2.2, 8.4] (524/1536) | yes | no | no | **fail** |
| granite-3.1-2b->qwen2.5-1.5b | 182 | 22 (0.57) | 15 (0.57) | 17.4 [12.3, 23.0] | 42.1 [34.8, 49.4] | 0.6 | 0.0 | 0.0 | 0.0 | 3.9 | 2/178 (1.1) | 18.5 [13.5, 24.2] (524/1536) | yes | no | no | **fail** |
| qwen2.5-1.5b->llama-3.2-3b | 210 | 10 (0.39) | 9 (0.36) | 41.1 [33.8, 47.4] | 58.5 [52.2, 64.7] | 0.0 | 1.0 | 0.5 | 0.0 | 3.7 | 1/207 (0.5) | 42.0 [35.3, 48.3] (606/1536) | yes | yes | yes | **pass** |
| llama-3.2-3b->qwen2.5-1.5b | 210 | 18 (0.68) | 9 (0.36) | 34.3 [28.0, 40.6] | 32.9 [26.6, 38.6] | 1.0 | 1.0 | 0.5 | 0.0 | 3.7 | 3/207 (1.4) | 32.9 [26.6, 39.1] (606/1536) | yes | yes | no | **fail** |
| granite-3.1-2b->llama-3.2-3b | 269 | 24 (0.62) | 10 (0.39) | 37.1 [31.1, 43.1] | 52.4 [46.4, 58.4] | 1.1 | 0.7 | 0.7 | 0.0 | 3.3 | 2/267 (0.7) | 39.0 [32.6, 44.9] (745/2048) | yes | yes | no | **fail** |
| llama-3.2-3b->granite-3.1-2b | 269 | 18 (0.68) | 12 (0.33) | 32.2 [26.2, 37.8] | 34.1 [28.1, 39.7] | 0.7 | 0.4 | 0.4 | 0.0 | 3.3 | 5/267 (1.9) | 33.3 [27.3, 39.3] (745/2048) | yes | yes | no | **fail** |

## Gate 1 (pre-registered: at least 2 of the 6 directed pairs pass)

- All six pairs: 1/6 pass (qwen2.5-1.5b->llama-3.2-3b) → **Gate 1 failed**.
- Excluding pairs under 200 shared test facts (qwen2.5-1.5b->granite-3.1-2b, granite-3.1-2b->qwen2.5-1.5b): 1/4 pass → failed; the outcome does not change.

## Wall time per pair (step 04, GPU)

| pair | sweep s | run s |
|---|---|---|
| qwen2.5-1.5b->granite-3.1-2b | 1798.3 | 1884.0 |
| granite-3.1-2b->qwen2.5-1.5b | 2135.3 | 2214.0 |
| qwen2.5-1.5b->llama-3.2-3b | 3216.5 | 3306.7 |
| llama-3.2-3b->qwen2.5-1.5b | 4343.6 | 4444.1 |
| granite-3.1-2b->llama-3.2-3b | 1619.8 | 1732.6 |
| llama-3.2-3b->granite-3.1-2b | 4256.0 | 4397.1 |
