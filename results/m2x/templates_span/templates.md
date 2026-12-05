# 1d. Depth templates — exploratory (after Milestone 2)

Spearman ρ between each predictor and the pair's validation transfer surface (results/m2x/span_sweep). Templates are fitted on included pairs only (the held-out pair, or every pair involving the held-out model, removed). LOPO = leave one pair out; LOMO = leave one model out (two folds per pair). (excl.) = not an included pair.

| pair | (i) mean, LOPO | (ii) rank-1, LOPO | (i) LOMO donor out | (i) LOMO recipient out | (ii) LOMO donor out | (ii) LOMO recipient out | (iii) matched depth | mkNN raw | mkNN z | CKA raw | CKA z | RPA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen→mistral | 0.60 | 0.59 | 0.57 | 0.56 | 0.57 | 0.55 | -0.15 | -0.16 | -0.26 | -0.09 | -0.13 | 0.23 |
| qwen→gemma | 0.74 | 0.73 | 0.71 | 0.74 | 0.70 | 0.73 | -0.02 | -0.12 | -0.17 | -0.51 | -0.17 | 0.40 |
| qwen→falcon | 0.76 | 0.77 | 0.75 | 0.73 | 0.74 | 0.74 | -0.03 | 0.19 | -0.01 | -0.71 | -0.30 | 0.66 |
| mistral→qwen (excl.) | 0.51 | 0.51 | 0.56 | 0.53 | 0.56 | 0.53 | 0.32 | 0.41 | 0.35 | 0.44 | 0.34 | – |
| mistral→gemma | 0.93 | 0.93 | 0.90 | 0.89 | 0.91 | 0.89 | 0.20 | 0.05 | 0.06 | -0.41 | 0.03 | 0.35 |
| mistral→falcon | 0.89 | 0.89 | 0.87 | 0.86 | 0.88 | 0.87 | 0.17 | 0.27 | 0.12 | -0.72 | -0.14 | 0.44 |
| gemma→qwen (excl.) | 0.59 | 0.59 | 0.60 | 0.61 | 0.58 | 0.61 | 0.28 | 0.34 | 0.26 | 0.13 | 0.31 | – |
| gemma→mistral | 0.92 | 0.91 | 0.88 | 0.87 | 0.88 | 0.87 | 0.09 | 0.13 | 0.05 | 0.14 | 0.12 | 0.19 |
| gemma→falcon | 0.89 | 0.90 | 0.88 | 0.87 | 0.87 | 0.88 | 0.17 | 0.28 | 0.08 | -0.30 | -0.19 | 0.36 |
| falcon→qwen (excl.) | 0.65 | 0.65 | 0.57 | 0.67 | 0.59 | 0.66 | 0.35 | 0.54 | 0.44 | 0.18 | 0.50 | – |
| falcon→mistral | 0.89 | 0.89 | 0.93 | 0.84 | 0.92 | 0.84 | -0.07 | 0.21 | 0.01 | 0.35 | 0.24 | 0.26 |
| falcon→gemma | 0.93 | 0.93 | 0.91 | 0.91 | 0.92 | 0.91 | 0.06 | 0.16 | 0.15 | 0.56 | 0.37 | 0.46 |
| **median, included pairs** | **0.89** | **0.89** | **0.88** | **0.86** | **0.88** | **0.87** | **0.06** | **0.16** | **0.05** | **-0.30** | **-0.13** | **0.36** |

## Cell each predictor selects (ℓA, ℓB)

| pair | validation-selected | (i) LOPO | (ii) LOPO | (ii) LOMO donor out | (ii) LOMO recipient out | (iii) | mkNN raw | mkNN z | CKA raw |
|---|---|---|---|---|---|---|---|---|---|
| qwen→mistral | (27, 10) | (26, 10) | (26, 10) | (23, 10) | (26, 12) | (7, 8) | (19, 16) | (24, 22) | (10, 6) |
| qwen→gemma | (26, 16) | (26, 14) | (26, 14) | (23, 14) | (26, 14) | (1, 2) | (22, 28) | (25, 38) | (13, 12) |
| qwen→falcon | (26, 6) | (26, 9) | (26, 9) | (23, 9) | (26, 9) | (0, 0) | (14, 12) | (26, 26) | (2, 0) |
| mistral→qwen | (8, 17) | (30, 9) | (30, 9) | (30, 11) | (26, 9) | (8, 7) | (16, 19) | (22, 24) | (6, 10) |
| mistral→gemma | (20, 14) | (30, 14) | (30, 14) | (30, 18) | (30, 14) | (12, 16) | (18, 28) | (24, 36) | (18, 30) |
| mistral→falcon | (24, 7) | (30, 9) | (30, 9) | (30, 11) | (30, 9) | (8, 7) | (6, 9) | (24, 23) | (2, 0) |
| gemma→qwen | (24, 14) | (40, 9) | (40, 9) | (40, 9) | (34, 9) | (2, 1) | (28, 22) | (38, 25) | (12, 13) |
| gemma→mistral | (32, 10) | (40, 10) | (40, 10) | (40, 10) | (40, 12) | (16, 12) | (28, 18) | (36, 24) | (30, 18) |
| gemma→falcon | (34, 6) | (40, 9) | (40, 9) | (40, 9) | (40, 9) | (2, 1) | (8, 7) | (34, 23) | (18, 25) |
| falcon→qwen | (4, 7) | (26, 9) | (26, 9) | (26, 9) | (23, 9) | (0, 0) | (12, 14) | (26, 26) | (0, 2) |
| falcon→mistral | (26, 12) | (26, 10) | (26, 10) | (26, 10) | (26, 12) | (7, 8) | (9, 6) | (23, 24) | (0, 2) |
| falcon→gemma | (23, 16) | (26, 14) | (26, 14) | (26, 14) | (26, 14) | (1, 2) | (7, 8) | (23, 34) | (25, 18) |

## Milestone 1 pairs (exploratory sweeps), templates fitted on all nine included Milestone 2 pairs

| pair | grid max depth (A, B) | (i) mean | (ii) rank-1 | (iii) matched depth | mkNN raw | mkNN z | CKA raw | CKA z | RPA | cell (ii) / validation-selected |
|---|---|---|---|---|---|---|---|---|---|---|
| granite→llama | (0.68, 0.68) | 0.92 | 0.93 | 0.27 | 0.35 | 0.32 | 0.42 | 0.37 | 0.48 | (26, 9) / (22, 10) |
| llama→granite | (1.00, 0.68) | 0.88 | 0.88 | -0.01 | 0.42 | 0.45 | 0.27 | 0.21 | 0.62 | (26, 14) / (18, 12) |
| llama→qwen1.5 | (1.00, 0.68) | 0.83 | 0.83 | 0.05 | 0.32 | 0.46 | 0.18 | 0.33 | 0.57 | (26, 9) / (21, 6) |
| qwen1.5→llama | (0.68, 0.68) | 0.91 | 0.92 | 0.29 | 0.48 | 0.48 | 0.42 | 0.31 | 0.56 | (18, 9) / (15, 10) |
