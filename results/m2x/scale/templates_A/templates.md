# 1d. Depth templates — exploratory (after Milestone 2)

Spearman ρ between each predictor and the pair's validation transfer surface (results/m2x/scale/A_outlier_excluded). Templates are fitted on included pairs only (the held-out pair, or every pair involving the held-out model, removed). LOPO = leave one pair out; LOMO = leave one model out (two folds per pair). (excl.) = not an included pair.

| pair | (i) mean, LOPO | (ii) rank-1, LOPO | (i) LOMO donor out | (i) LOMO recipient out | (ii) LOMO donor out | (ii) LOMO recipient out | (iii) matched depth | mkNN raw | mkNN z | CKA raw | CKA z | RPA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen→mistral | 0.88 | 0.88 | 0.92 | 0.86 | 0.92 | 0.85 | 0.01 | 0.22 | 0.05 | 0.27 | 0.16 | 0.16 |
| qwen→gemma | 0.93 | 0.93 | 0.94 | 0.92 | 0.94 | 0.92 | 0.07 | 0.23 | 0.14 | -0.30 | 0.12 | 0.23 |
| qwen→falcon | 0.94 | 0.93 | 0.92 | 0.93 | 0.92 | 0.94 | 0.16 | 0.45 | 0.20 | -0.74 | -0.12 | 0.62 |
| mistral→qwen | 0.88 | 0.88 | 0.92 | 0.85 | 0.92 | 0.85 | 0.28 | 0.23 | 0.20 | 0.32 | 0.27 | – |
| mistral→gemma | 0.96 | 0.96 | 0.95 | 0.95 | 0.95 | 0.95 | 0.20 | 0.05 | 0.05 | -0.42 | 0.03 | 0.35 |
| mistral→falcon | 0.94 | 0.93 | 0.94 | 0.93 | 0.94 | 0.93 | 0.16 | 0.25 | 0.09 | -0.75 | -0.19 | 0.51 |
| gemma→qwen | 0.88 | 0.88 | 0.91 | 0.86 | 0.91 | 0.85 | 0.24 | 0.26 | 0.21 | 0.25 | 0.33 | – |
| gemma→mistral | 0.90 | 0.89 | 0.88 | 0.87 | 0.87 | 0.87 | 0.09 | 0.13 | 0.05 | 0.12 | 0.12 | 0.18 |
| gemma→falcon | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.94 | 0.14 | 0.31 | 0.10 | -0.39 | -0.22 | 0.44 |
| falcon→qwen | 0.90 | 0.90 | 0.90 | 0.87 | 0.90 | 0.87 | 0.23 | 0.38 | 0.37 | 0.34 | 0.48 | – |
| falcon→mistral | 0.88 | 0.88 | 0.91 | 0.86 | 0.91 | 0.85 | 0.05 | 0.31 | 0.07 | 0.22 | 0.27 | 0.20 |
| falcon→gemma | 0.95 | 0.95 | 0.96 | 0.94 | 0.96 | 0.94 | 0.13 | 0.26 | 0.20 | 0.40 | 0.35 | 0.39 |
| **median, included pairs** | **0.91** | **0.91** | **0.92** | **0.90** | **0.92** | **0.89** | **0.15** | **0.25** | **0.12** | **0.17** | **0.14** | **nan** |

## Cell each predictor selects (ℓA, ℓB)

| pair | validation-selected | (i) LOPO | (ii) LOPO | (ii) LOMO donor out | (ii) LOMO recipient out | (iii) | mkNN raw | mkNN z | CKA raw |
|---|---|---|---|---|---|---|---|---|---|
| qwen→mistral | (25, 8) | (22, 10) | (23, 10) | (22, 10) | (23, 10) | (7, 8) | (19, 16) | (24, 22) | (10, 6) |
| qwen→gemma | (24, 12) | (22, 14) | (23, 14) | (22, 14) | (23, 16) | (1, 2) | (22, 28) | (25, 38) | (13, 12) |
| qwen→falcon | (9, 9) | (22, 9) | (23, 9) | (22, 9) | (22, 9) | (0, 0) | (14, 12) | (26, 26) | (2, 0) |
| mistral→qwen | (24, 13) | (26, 9) | (26, 9) | (26, 9) | (26, 9) | (8, 7) | (16, 19) | (22, 24) | (6, 10) |
| mistral→gemma | (20, 14) | (26, 14) | (26, 14) | (26, 14) | (26, 16) | (12, 16) | (18, 28) | (24, 36) | (18, 30) |
| mistral→falcon | (22, 7) | (26, 9) | (26, 9) | (26, 9) | (26, 9) | (8, 7) | (6, 9) | (24, 23) | (2, 0) |
| gemma→qwen | (34, 12) | (34, 9) | (34, 9) | (34, 11) | (34, 9) | (2, 1) | (28, 22) | (38, 25) | (12, 13) |
| gemma→mistral | (32, 10) | (34, 12) | (34, 10) | (34, 12) | (34, 10) | (16, 12) | (28, 18) | (36, 24) | (30, 18) |
| gemma→falcon | (34, 8) | (34, 9) | (34, 9) | (34, 11) | (34, 9) | (2, 1) | (8, 7) | (34, 23) | (18, 25) |
| falcon→qwen | (23, 12) | (22, 9) | (23, 9) | (22, 9) | (22, 9) | (0, 0) | (12, 14) | (26, 26) | (0, 2) |
| falcon→mistral | (23, 12) | (22, 10) | (23, 10) | (22, 12) | (23, 10) | (7, 8) | (9, 6) | (23, 24) | (0, 2) |
| falcon→gemma | (23, 16) | (22, 14) | (23, 14) | (22, 14) | (23, 16) | (1, 2) | (7, 8) | (23, 34) | (25, 18) |

## Milestone 1 pairs (exploratory sweeps), templates fitted on all 12 included Milestone 2 pairs

| pair | grid max depth (A, B) | (i) mean | (ii) rank-1 | (iii) matched depth | mkNN raw | mkNN z | CKA raw | CKA z | RPA | cell (ii) / validation-selected |
|---|---|---|---|---|---|---|---|---|---|---|
| granite→llama | (0.68, 0.68) | 0.87 | 0.87 | 0.27 | 0.35 | 0.32 | 0.42 | 0.37 | 0.48 | (26, 9) / (22, 10) |
| llama→granite | (1.00, 0.68) | 0.91 | 0.90 | -0.01 | 0.42 | 0.45 | 0.27 | 0.21 | 0.62 | (23, 14) / (18, 12) |
| llama→qwen1.5 | (1.00, 0.68) | 0.91 | 0.91 | 0.05 | 0.32 | 0.46 | 0.18 | 0.33 | 0.57 | (23, 9) / (21, 6) |
| qwen1.5→llama | (0.68, 0.68) | 0.86 | 0.86 | 0.29 | 0.48 | 0.48 | 0.42 | 0.31 | 0.56 | (18, 9) / (15, 10) |
