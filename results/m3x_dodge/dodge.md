# Can map F dodge outliers by choosing another cell? — exploratory (after Milestone 3)

Inflation = centred Frobenius norm of the pair's training keys at a layer over the same norm without the keys map A's rule flags there (1.00 = nothing flagged). Useful cells = cells whose map A validation transfer is at least 50% of the pair's maximum. "min useful" = the smallest inflation of that side over the layers of the useful cells (in brackets: the layer, and the best map A validation transfer among useful cells at that layer).

## Donor side

| milestone | pair | flagged at A's cell | A cell | F cell | donor inflation at A's cell | at F's cell | min useful (layer; val) |
|---|---|---|---|---|---|---|---|
| M2 | qwen2.5-7b__to__mistral-7b-v0.3 | donor only | (25, 8) | (27, 10) | 5.83 | 1.00 | 1.00 (27; 28.3) |
| M2 | qwen2.5-7b__to__gemma-2-9b | donor only | (24, 12) | (26, 16) | 6.93 | 1.72 | 1.00 (27; 24.1) |
| M2 | qwen2.5-7b__to__falcon3-7b | both | (9, 9) | (26, 6) | 18.66 | 1.54 | 1.00 (27; 34.0) |
| M2 | mistral-7b-v0.3__to__qwen2.5-7b | recipient only | (24, 13) | (8, 17) | 1.00 | 1.00 | 1.00 (6; 25.0) |
| M2 | mistral-7b-v0.3__to__gemma-2-9b | neither | (20, 14) | (20, 14) | 1.00 | 1.00 | 1.00 (4; 18.8) |
| M2 | mistral-7b-v0.3__to__falcon3-7b | recipient only | (22, 7) | (24, 7) | 1.00 | 1.00 | 1.00 (4; 21.2) |
| M2 | gemma-2-9b__to__qwen2.5-7b | recipient only | (34, 12) | (24, 14) | 1.00 | 1.00 | 1.00 (4; 18.7) |
| M2 | gemma-2-9b__to__mistral-7b-v0.3 | neither | (32, 10) | (32, 10) | 1.00 | 1.00 | 1.00 (6; 22.6) |
| M2 | gemma-2-9b__to__falcon3-7b | recipient only | (34, 8) | (34, 6) | 1.00 | 1.00 | 1.00 (4; 27.9) |
| M2 | falcon3-7b__to__qwen2.5-7b | both | (23, 12) | (4, 7) | 1.77 | 3.46 | 1.00 (26; 28.2) |
| M2 | falcon3-7b__to__mistral-7b-v0.3 | donor only | (23, 12) | (26, 12) | 1.70 | 1.00 | 1.00 (26; 32.8) |
| M2 | falcon3-7b__to__gemma-2-9b | both | (23, 16) | (23, 16) | 1.61 | 1.61 | 1.00 (26; 29.6) |
| M3 | llama-3.1-8b__to__olmo-2-7b | neither | (20, 8) | (20, 8) | 1.00 | 1.00 | 1.00 (6; 31.3) |
| M3 | llama-3.1-8b__to__deepseek-7b | recipient only | (20, 8) | (20, 12) | 1.00 | 1.00 | 1.00 (6; 32.0) |
| M3 | llama-3.1-8b__to__qwen3-8b | recipient only | (20, 14) | (14, 16) | 1.00 | 1.00 | 1.00 (4; 18.6) |
| M3 | olmo-2-7b__to__llama-3.1-8b | neither | (22, 10) | (22, 10) | 1.00 | 1.00 | 1.00 (6; 26.3) |
| M3 | olmo-2-7b__to__deepseek-7b | recipient only | (24, 10) | (22, 6) | 1.00 | 1.00 | 1.00 (6; 28.4) |
| M3 | olmo-2-7b__to__qwen3-8b | recipient only | (20, 14) | (12, 12) | 1.00 | 1.00 | 1.00 (6; 16.1) |
| M3 | deepseek-7b__to__llama-3.1-8b | donor only | (18, 10) | (22, 10) | 2.01 | 1.45 | 1.08 (28; 41.0) |
| M3 | deepseek-7b__to__olmo-2-7b | donor only | (24, 8) | (24, 10) | 1.41 | 1.41 | 1.10 (28; 39.7) |
| M3 | deepseek-7b__to__qwen3-8b | both | (22, 16) | (10, 10) | 1.44 | 3.49 | 1.00 (28; 26.9) |
| M3 | qwen3-8b__to__llama-3.1-8b | donor only | (32, 10) | (34, 10) | 2.14 | 1.00 | 1.00 (34; 33.6) |
| M3 | qwen3-8b__to__olmo-2-7b | donor only | (30, 8) | (34, 12) | 2.76 | 1.00 | 1.00 (34; 30.7) |
| M3 | qwen3-8b__to__deepseek-7b | both | (30, 10) | (32, 8) | 2.32 | 1.93 | 1.00 (34; 37.4) |

## Recipient side

| milestone | pair | flagged at A's cell | useful cells | recipient inflation at A's cell | at F's cell | min useful (layer; val) | map A val: max / at F's cell | map F val at its cell |
|---|---|---|---|---|---|---|---|---|
| M2 | qwen2.5-7b__to__mistral-7b-v0.3 | donor only | 108 of 448 | 1.00 | 1.00 | 1.00 (4; 18.1) | 33.7 / 28.3 | 28.3 |
| M2 | qwen2.5-7b__to__gemma-2-9b | donor only | 207 of 588 | 1.00 | 1.03 | 1.00 (4; 21.4) | 33.1 / 28.8 | 27.2 |
| M2 | qwen2.5-7b__to__falcon3-7b | both | 331 of 784 | 3.14 | 3.27 | 2.93 (18; 24.3) | 41.7 / 35.4 | 36.9 |
| M2 | mistral-7b-v0.3__to__qwen2.5-7b | recipient only | 147 of 448 | 20.72 | 19.71 | 18.61 (18; 20.3) | 32.6 / 19.9 | 13.4 |
| M2 | mistral-7b-v0.3__to__gemma-2-9b | neither | 126 of 336 | 1.00 | 1.00 | 1.00 (6; 22.8) | 36.1 / 36.1 | 36.1 |
| M2 | mistral-7b-v0.3__to__falcon3-7b | recipient only | 189 of 448 | 3.02 | 3.02 | 2.74 (18; 25.2) | 41.2 / 40.8 | 36.0 |
| M2 | gemma-2-9b__to__qwen2.5-7b | recipient only | 216 of 588 | 20.98 | 20.80 | 18.73 (18; 23.3) | 35.8 / 25.7 | 15.2 |
| M2 | gemma-2-9b__to__mistral-7b-v0.3 | neither | 96 of 336 | 1.00 | 1.00 | 1.00 (4; 21.4) | 35.9 / 35.9 | 35.9 |
| M2 | gemma-2-9b__to__falcon3-7b | recipient only | 287 of 588 | 2.73 | 2.85 | 2.56 (18; 26.7) | 42.1 / 40.0 | 37.5 |
| M2 | falcon3-7b__to__qwen2.5-7b | both | 283 of 784 | 17.99 | 19.18 | 15.97 (18; 20.4) | 32.0 / 23.3 | 12.1 |
| M2 | falcon3-7b__to__mistral-7b-v0.3 | donor only | 132 of 448 | 1.00 | 1.00 | 1.00 (4; 20.4) | 35.6 / 32.8 | 32.8 |
| M2 | falcon3-7b__to__gemma-2-9b | both | 230 of 588 | 1.04 | 1.04 | 1.00 (4; 19.6) | 34.6 / 34.6 | 34.6 |
| M3 | llama-3.1-8b__to__olmo-2-7b | neither | 88 of 256 | 1.00 | 1.00 | 1.00 (4; 36.0) | 45.0 / 45.0 | 45.0 |
| M3 | llama-3.1-8b__to__deepseek-7b | recipient only | 85 of 240 | 4.11 | 3.12 | 2.36 (16; 33.7) | 43.6 / 41.3 | 40.1 |
| M3 | llama-3.1-8b__to__qwen3-8b | recipient only | 101 of 288 | 11.95 | 11.86 | 7.93 (22; 22.1) | 31.8 / 25.0 | 5.7 |
| M3 | olmo-2-7b__to__llama-3.1-8b | neither | 64 of 256 | 1.00 | 1.00 | 1.00 (4; 27.5) | 42.4 / 42.4 | 42.4 |
| M3 | olmo-2-7b__to__deepseek-7b | recipient only | 71 of 240 | 4.10 | 6.38 | 2.75 (16; 32.5) | 48.3 / 44.2 | 37.7 |
| M3 | olmo-2-7b__to__qwen3-8b | recipient only | 74 of 288 | 12.89 | 13.68 | 8.52 (22; 22.0) | 31.1 / 16.5 | 3.9 |
| M3 | deepseek-7b__to__llama-3.1-8b | donor only | 59 of 240 | 1.00 | 1.00 | 1.00 (4; 28.2) | 44.2 / 42.7 | 40.7 |
| M3 | deepseek-7b__to__olmo-2-7b | donor only | 80 of 240 | 1.00 | 1.00 | 1.00 (2; 25.0) | 44.9 / 43.2 | 39.4 |
| M3 | deepseek-7b__to__qwen3-8b | both | 84 of 270 | 10.43 | 12.16 | 6.96 (22; 24.8) | 32.8 / 17.2 | 25.2 |
| M3 | qwen3-8b__to__llama-3.1-8b | donor only | 71 of 288 | 1.00 | 1.00 | 1.00 (4; 24.3) | 39.6 / 33.6 | 33.6 |
| M3 | qwen3-8b__to__olmo-2-7b | donor only | 90 of 288 | 1.00 | 1.00 | 1.00 (4; 33.9) | 41.3 / 30.7 | 30.7 |
| M3 | qwen3-8b__to__deepseek-7b | both | 77 of 270 | 3.49 | 4.14 | 2.37 (16; 31.5) | 45.8 / 43.3 | 48.3 |
