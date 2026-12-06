# Position-0 facts per model (recalled primary facts)

| model | start token | recalled | position 0 | train | val | test | affected (no start token, ≥ 5 in train) |
|---|---|---|---|---|---|---|---|
| llama-3.1-8b | yes | 2988 | 0 | 0 of 1735 | 0 of 619 | 0 of 634 | no |
| olmo-2-7b | no | 2007 | 10 | 8 of 1170 | 0 of 418 | 2 of 419 | yes |
| deepseek-7b | no | 1868 | 3 | 3 of 1075 | 0 of 409 | 0 of 384 | no |
| qwen3-8b | no | 1639 | 11 | 10 of 953 | 0 of 352 | 1 of 334 | yes |

## H5 (a): position-0 training-key norms against the layer's median training-key norm

| model | grid layers | layers where every position-0 key ≥ 10× median | layers where the median position-0 key ≥ 10× median | median over layers: smallest key / median | median over layers: median key / median |
|---|---|---|---|---|---|
| olmo-2-7b | 16 | 0 | 0 | 0.3 | 0.3 |
| deepseek-7b | 15 | 11 | 11 | 22.9 | 23.9 |
| qwen3-8b | 18 | 14 | 14 | 43.6 | 47.1 |
