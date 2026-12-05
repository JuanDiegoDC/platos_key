# 1b. Chance rate (within relation) — exploratory (after Milestone 2)

| pair | test facts | with replacement (old column) | without replacement (test facts) | controls table (all splits pooled) | new − controls (points) |
|---|---|---|---|---|---|
| falcon\|gemma | 246 | 9.79 | 3.02 | 3.16 | -0.14 |
| falcon\|mistral | 252 | 10.28 | 3.27 | 3.06 | +0.21 |
| falcon\|qwen | 212 | 10.55 | 3.12 | 3.29 | -0.17 |
| gemma\|mistral | 425 | 6.63 | 2.20 | 2.31 | -0.10 |
| gemma\|qwen | 269 | 8.75 | 2.51 | 2.66 | -0.15 |
| mistral\|qwen | 279 | 8.54 | 2.53 | 2.70 | -0.17 |

All values in %. The controls-table value recomputed from the recall files equals the saved controls.json value for both directions of every pair: True.
