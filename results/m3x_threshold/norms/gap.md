# Gap around map A's 5× threshold — exploratory (after Milestone 3)

Ratio = key norm over the median norm of the model's own training keys at the layer; flagged = ratio above 5 (map A's rule). Over grid layers: the largest ratio among unflagged training keys and the smallest among flagged ones (with the layer). Counts of keys above a threshold are summed over grid layers (the counts under one threshold are nested in those under a smaller one, so equal sums mean equal sets at every layer).

| milestone | model | grid layers | training keys | layers with a flagged key | largest unflagged ratio (layer) | smallest flagged ratio (layer) | keys above 3× / 5× / 10× / 20× | layers where 3× / 10× / 20× flags another set than 5× |
|---|---|---|---|---|---|---|---|---|
| M2 | qwen2.5-7b | 28 | 987 | 24 | 2.49 (1) | 9.13 (26) | 240 / 240 / 230 / 230 | 0 / 1 / 1 |
| M2 | mistral-7b-v0.3 | 16 | 1563 | 0 | 1.66 (4) | – | 0 / 0 / 0 / 0 | 0 / 0 / 0 |
| M2 | gemma-2-9b | 21 | 1490 | 4 | 4.998 (22) | 5.004 (16) | 92 / 52 / 0 / 0 | 3 / 4 / 4 |
| M2 | falcon3-7b | 28 | 966 | 25 | 4.966 (25) | 5.11 (25) | 250 / 249 / 210 / 137 | 1 / 5 / 20 |
| M3 | llama-3.1-8b | 16 | 1735 | 0 | 1.65 (0) | – | 0 / 0 / 0 / 0 | 0 / 0 / 0 |
| M3 | olmo-2-7b | 16 | 1170 | 0 | 1.89 (0) | – | 0 / 0 / 0 / 0 | 0 / 0 / 0 |
| M3 | deepseek-7b | 15 | 1075 | 14 | 1.49 (2) | 7.00 (26) | 53 / 53 / 46 / 34 | 0 / 3 / 6 |
| M3 | qwen3-8b | 18 | 953 | 14 | 4.25 (34) | 11.18 (32) | 150 / 140 / 140 / 120 | 1 / 0 / 2 |
| M3x-start-token | deepseek-7b | 15 | 1206 | 14 | 1.60 (0) | 8.54 (28) | 28 / 28 / 26 / 20 | 0 / 1 / 4 |
