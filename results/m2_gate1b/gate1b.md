# Gate 1b (Registration 2), evaluated once on the 12 Milestone 2 directed pairs

| pair | test facts | transfer | best control | self-swap | > 0 | ≥ 10× control | ≥ 0.5× self-swap | criteria | included |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-7b__to__mistral-7b-v0.3 | 279 | 0.237 | 0.011 | 0.428 | yes | yes | yes | pass | yes |
| qwen2.5-7b__to__gemma-2-9b | 269 | 0.277 | 0.007 | 0.509 | yes | yes | yes | pass | yes |
| qwen2.5-7b__to__falcon3-7b | 212 | 0.352 | 0.014 | 0.433 | yes | yes | yes | pass | yes |
| mistral-7b-v0.3__to__qwen2.5-7b | 279 | 0.061 | 0.004 | 0.371 | yes | yes | no | fail | no: criteria |
| mistral-7b-v0.3__to__gemma-2-9b | 425 | 0.344 | 0.005 | 0.509 | yes | yes | yes | pass | yes |
| mistral-7b-v0.3__to__falcon3-7b | 252 | 0.264 | 0.012 | 0.516 | yes | yes | yes | pass | yes |
| gemma-2-9b__to__qwen2.5-7b | 269 | 0.139 | 0.004 | 0.461 | yes | yes | no | fail | no: criteria |
| gemma-2-9b__to__mistral-7b-v0.3 | 425 | 0.316 | 0.012 | 0.408 | yes | yes | yes | pass | yes |
| gemma-2-9b__to__falcon3-7b | 246 | 0.347 | 0.008 | 0.517 | yes | yes | yes | pass | yes |
| falcon3-7b__to__qwen2.5-7b | 212 | 0.114 | 0.005 | 0.400 | yes | yes | no | fail | no: criteria |
| falcon3-7b__to__mistral-7b-v0.3 | 252 | 0.244 | 0.012 | 0.452 | yes | yes | yes | pass | yes |
| falcon3-7b__to__gemma-2-9b | 246 | 0.331 | 0.004 | 0.508 | yes | yes | yes | pass | yes |

Gate 1b: **pass** (9 of 12 pairs meet the per-pair criteria; at least 6 needed).

Included pairs for P1–P5: 9. P1–P5 are labelled **confirmatory**.
