# 1d. Depth templates — exploratory (after Milestone 2)

Spearman ρ between each predictor and the pair's validation transfer surface (results/m2_sweep). Templates are fitted on included pairs only (the held-out pair, or every pair involving the held-out model, removed). LOPO = leave one pair out; LOMO = leave one model out (two folds per pair). (excl.) = not an included pair.

| pair | (i) mean, LOPO | (ii) rank-1, LOPO | (i) LOMO donor out | (i) LOMO recipient out | (ii) LOMO donor out | (ii) LOMO recipient out | (iii) matched depth | mkNN raw | mkNN z | CKA raw | CKA z | RPA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen→mistral | 0.59 | 0.58 | 0.57 | 0.55 | 0.56 | 0.55 | -0.17 | -0.19 | -0.29 | -0.11 | -0.16 | 0.21 |
| qwen→gemma | 0.72 | 0.72 | 0.69 | 0.72 | 0.69 | 0.72 | -0.02 | -0.12 | -0.17 | -0.51 | -0.16 | 0.39 |
| qwen→falcon | 0.79 | 0.79 | 0.78 | 0.75 | 0.77 | 0.76 | -0.02 | 0.23 | 0.02 | -0.72 | -0.29 | 0.67 |
| mistral→qwen (excl.) | 0.50 | 0.49 | 0.55 | 0.53 | 0.54 | 0.52 | 0.31 | 0.30 | 0.26 | 0.36 | 0.26 | – |
| mistral→gemma | 0.94 | 0.94 | 0.91 | 0.90 | 0.92 | 0.90 | 0.18 | 0.04 | 0.04 | -0.42 | 0.02 | 0.34 |
| mistral→falcon | 0.89 | 0.90 | 0.89 | 0.86 | 0.89 | 0.87 | 0.19 | 0.27 | 0.13 | -0.74 | -0.15 | 0.49 |
| gemma→qwen (excl.) | 0.58 | 0.57 | 0.60 | 0.59 | 0.58 | 0.58 | 0.24 | 0.18 | 0.11 | 0.07 | 0.17 | – |
| gemma→mistral | 0.91 | 0.91 | 0.87 | 0.86 | 0.87 | 0.86 | 0.07 | 0.12 | 0.03 | 0.12 | 0.10 | 0.18 |
| gemma→falcon | 0.91 | 0.91 | 0.90 | 0.88 | 0.90 | 0.89 | 0.17 | 0.27 | 0.10 | -0.21 | -0.20 | 0.37 |
| falcon→qwen (excl.) | 0.60 | 0.59 | 0.52 | 0.62 | 0.53 | 0.61 | 0.36 | 0.56 | 0.42 | 0.17 | 0.46 | – |
| falcon→mistral | 0.89 | 0.89 | 0.93 | 0.85 | 0.93 | 0.85 | -0.06 | 0.22 | 0.01 | 0.34 | 0.25 | 0.26 |
| falcon→gemma | 0.93 | 0.93 | 0.91 | 0.91 | 0.92 | 0.91 | 0.05 | 0.17 | 0.15 | 0.55 | 0.37 | 0.46 |
| **median, included pairs** | **0.89** | **0.90** | **0.89** | **0.86** | **0.89** | **0.86** | **0.05** | **0.17** | **0.03** | **-0.21** | **-0.15** | **0.37** |

## Cell each predictor selects (ℓA, ℓB)

| pair | validation-selected | (i) LOPO | (ii) LOPO | (ii) LOMO donor out | (ii) LOMO recipient out | (iii) | mkNN raw | mkNN z | CKA raw |
|---|---|---|---|---|---|---|---|---|---|
| qwen→mistral | (27, 10) | (26, 10) | (26, 10) | (23, 10) | (26, 12) | (7, 8) | (19, 16) | (24, 22) | (10, 6) |
| qwen→gemma | (26, 16) | (26, 14) | (26, 14) | (23, 14) | (26, 14) | (1, 2) | (22, 28) | (25, 38) | (13, 12) |
| qwen→falcon | (25, 9) | (26, 9) | (26, 9) | (23, 9) | (26, 9) | (0, 0) | (14, 12) | (26, 26) | (2, 0) |
| mistral→qwen | (20, 18) | (30, 9) | (30, 9) | (30, 11) | (26, 9) | (8, 7) | (16, 19) | (22, 24) | (6, 10) |
| mistral→gemma | (20, 14) | (30, 14) | (30, 14) | (30, 16) | (30, 14) | (12, 16) | (18, 28) | (24, 36) | (18, 30) |
| mistral→falcon | (24, 6) | (30, 9) | (30, 9) | (30, 11) | (30, 9) | (8, 7) | (6, 9) | (24, 23) | (2, 0) |
| gemma→qwen | (24, 16) | (40, 9) | (40, 9) | (40, 9) | (34, 9) | (2, 1) | (28, 22) | (38, 25) | (12, 13) |
| gemma→mistral | (32, 10) | (40, 10) | (40, 10) | (40, 10) | (40, 12) | (16, 12) | (28, 18) | (36, 24) | (30, 18) |
| gemma→falcon | (32, 6) | (40, 9) | (40, 9) | (40, 9) | (40, 9) | (2, 1) | (8, 7) | (34, 23) | (18, 25) |
| falcon→qwen | (21, 14) | (26, 9) | (26, 9) | (26, 9) | (23, 9) | (0, 0) | (12, 14) | (26, 26) | (0, 2) |
| falcon→mistral | (26, 12) | (26, 10) | (26, 10) | (26, 10) | (26, 12) | (7, 8) | (9, 6) | (23, 24) | (0, 2) |
| falcon→gemma | (23, 16) | (26, 14) | (26, 14) | (26, 14) | (26, 14) | (1, 2) | (7, 8) | (23, 34) | (25, 18) |

## Milestone 1 pairs (exploratory sweeps), templates fitted on all nine included Milestone 2 pairs

| pair | grid max depth (A, B) | (i) mean | (ii) rank-1 | (iii) matched depth | mkNN raw | mkNN z | CKA raw | CKA z | RPA | cell (ii) / validation-selected |
|---|---|---|---|---|---|---|---|---|---|---|
| granite→llama | (0.68, 0.68) | 0.93 | 0.93 | 0.27 | 0.35 | 0.32 | 0.42 | 0.37 | 0.48 | (26, 9) / (22, 10) |
| llama→granite | (1.00, 0.68) | 0.89 | 0.89 | -0.01 | 0.42 | 0.45 | 0.27 | 0.21 | 0.62 | (26, 14) / (18, 12) |
| llama→qwen1.5 | (1.00, 0.68) | 0.84 | 0.84 | 0.05 | 0.32 | 0.46 | 0.18 | 0.33 | 0.57 | (26, 9) / (21, 6) |
| qwen1.5→llama | (0.68, 0.68) | 0.92 | 0.92 | 0.29 | 0.48 | 0.48 | 0.42 | 0.31 | 0.56 | (18, 9) / (15, 10) |
