# Registration 2 decisions (CONFIRMATORY)

## Per pair (Registration 2 criteria)

| pair | test facts | transfer | best control | self-swap | selected (depth) | criteria | included |
|---|---|---|---|---|---|---|---|
| qwen2.5-7b__to__mistral-7b-v0.3 | 279 | 0.237 | 0.011 | 0.428 | 27, 10 (1.00, 0.34) | pass | yes |
| qwen2.5-7b__to__gemma-2-9b | 269 | 0.277 | 0.007 | 0.509 | 26, 16 (0.96, 0.40) | pass | yes |
| qwen2.5-7b__to__falcon3-7b | 212 | 0.352 | 0.014 | 0.433 | 25, 9 (0.93, 0.36) | pass | yes |
| mistral-7b-v0.3__to__qwen2.5-7b | 279 | 0.061 | 0.004 | 0.371 | 20, 18 (0.66, 0.68) | fail | no: criteria |
| mistral-7b-v0.3__to__gemma-2-9b | 425 | 0.344 | 0.005 | 0.509 | 20, 14 (0.66, 0.36) | pass | yes |
| mistral-7b-v0.3__to__falcon3-7b | 252 | 0.264 | 0.012 | 0.516 | 24, 6 (0.78, 0.25) | pass | yes |
| gemma-2-9b__to__qwen2.5-7b | 269 | 0.139 | 0.004 | 0.461 | 24, 16 (0.60, 0.61) | fail | no: criteria |
| gemma-2-9b__to__mistral-7b-v0.3 | 425 | 0.316 | 0.012 | 0.408 | 32, 10 (0.79, 0.34) | pass | yes |
| gemma-2-9b__to__falcon3-7b | 246 | 0.347 | 0.008 | 0.517 | 32, 6 (0.79, 0.25) | pass | yes |
| falcon3-7b__to__qwen2.5-7b | 212 | 0.114 | 0.005 | 0.400 | 21, 14 (0.79, 0.54) | fail | no: criteria |
| falcon3-7b__to__mistral-7b-v0.3 | 252 | 0.244 | 0.012 | 0.452 | 26, 12 (0.96, 0.41) | pass | yes |
| falcon3-7b__to__gemma-2-9b | 246 | 0.331 | 0.004 | 0.508 | 23, 16 (0.86, 0.40) | pass | yes |

Gate 1b: pass (9/12)

## P1 (mutual kNN, raw vs z-scored)

| pair | dist raw | dist z | ρ raw | ρ z |
|---|---|---|---|---|
| qwen2.5-7b__to__mistral-7b-v0.3 | 0.349 | 0.370 | -0.185 | -0.293 |
| qwen2.5-7b__to__gemma-2-9b | 0.342 | 0.330 | -0.118 | -0.174 |
| qwen2.5-7b__to__falcon3-7b | 0.403 | 0.430 | 0.225 | 0.019 |
| mistral-7b-v0.3__to__gemma-2-9b | 0.367 | 0.393 | 0.044 | 0.044 |
| mistral-7b-v0.3__to__falcon3-7b | 0.484 | 0.462 | 0.267 | 0.130 |
| gemma-2-9b__to__mistral-7b-v0.3 | 0.284 | 0.350 | 0.116 | 0.028 |
| gemma-2-9b__to__falcon3-7b | 0.346 | 0.469 | 0.275 | 0.096 |
| falcon3-7b__to__mistral-7b-v0.3 | 0.483 | 0.333 | 0.217 | 0.011 |
| falcon3-7b__to__gemma-2-9b | 0.365 | 0.315 | 0.171 | 0.152 |

Median distance shrink -0.005 (need ≥ 0.10), median ρ rise -0.143 (need ≥ 0.20): **not supported**.

## P2 (RPA)

| pair | ρ RPA | ρ mkNN raw | RPA cell | test at RPA cell | test at val cell |
|---|---|---|---|---|---|
| qwen2.5-7b__to__mistral-7b-v0.3 | 0.210 | -0.185 | [26, 12] | 0.237 | 0.237 |
| qwen2.5-7b__to__gemma-2-9b | 0.388 | -0.118 | [26, 16] | 0.277 | 0.277 |
| qwen2.5-7b__to__falcon3-7b | 0.669 | 0.225 | [24, 7] | 0.305 | 0.352 |
| mistral-7b-v0.3__to__gemma-2-9b | 0.342 | 0.044 | [22, 26] | 0.031 | 0.344 |
| mistral-7b-v0.3__to__falcon3-7b | 0.486 | 0.267 | [24, 16] | 0.180 | 0.264 |
| gemma-2-9b__to__mistral-7b-v0.3 | 0.180 | 0.116 | [32, 14] | 0.281 | 0.316 |
| gemma-2-9b__to__falcon3-7b | 0.374 | 0.275 | [32, 20] | 0.153 | 0.347 |
| falcon3-7b__to__mistral-7b-v0.3 | 0.259 | 0.217 | [24, 12] | 0.228 | 0.244 |
| falcon3-7b__to__gemma-2-9b | 0.463 | 0.171 | [23, 20] | 0.240 | 0.331 |

(a) median ρ 0.374 (≥ 0.70: False); (b) share with gap ≥ 0.30 0.333; (c) share within 5 points 0.556: **not supported**.

## P3 (probe − PCA restricted transfer, test)

| pair | k=8 | k=16 | k=32 | k=64 | k=128 | k=256 |
|---|---|---|---|---|---|---|
| qwen2.5-7b__to__mistral-7b-v0.3 | +0.000 | +0.000 | -0.061 | -0.104 | -0.140 | -0.137 |
| qwen2.5-7b__to__gemma-2-9b | +0.026 | +0.056 | -0.015 | -0.049 | -0.097 | -0.120 |
| qwen2.5-7b__to__falcon3-7b | +0.029 | -0.010 | -0.119 | -0.167 | -0.200 | -0.181 |
| mistral-7b-v0.3__to__gemma-2-9b | +0.017 | +0.047 | +0.035 | -0.014 | -0.075 | -0.139 |
| mistral-7b-v0.3__to__falcon3-7b | +0.072 | +0.068 | +0.084 | +0.060 | -0.028 | -0.036 |
| gemma-2-9b__to__mistral-7b-v0.3 | +0.014 | +0.026 | +0.000 | -0.087 | -0.151 | -0.160 |
| gemma-2-9b__to__falcon3-7b | +0.116 | +0.103 | +0.095 | +0.004 | -0.074 | -0.087 |
| falcon3-7b__to__mistral-7b-v0.3 | -0.012 | -0.008 | -0.072 | -0.116 | -0.180 | -0.192 |
| falcon3-7b__to__gemma-2-9b | +0.033 | +0.037 | +0.017 | -0.045 | -0.099 | -0.161 |

Share of pairs ≥ 5 points at every k ≤ 64: 0.111; median-pair difference at k = 32: 0.000 [-0.019, 0.019]: **not supported**.

## P4 (ridge − rotation vs spectral mismatch)

| pair | ridge | rotation | mismatch |
|---|---|---|---|
| qwen2.5-7b__to__mistral-7b-v0.3 | 0.309 | 0.237 | 0.094 |
| qwen2.5-7b__to__gemma-2-9b | 0.270 | 0.277 | 0.041 |
| qwen2.5-7b__to__falcon3-7b | 0.310 | 0.352 | 0.011 |
| mistral-7b-v0.3__to__gemma-2-9b | 0.347 | 0.344 | 0.004 |
| mistral-7b-v0.3__to__falcon3-7b | 0.248 | 0.264 | 0.143 |
| gemma-2-9b__to__mistral-7b-v0.3 | 0.318 | 0.316 | 0.022 |
| gemma-2-9b__to__falcon3-7b | 0.318 | 0.347 | 0.131 |
| falcon3-7b__to__mistral-7b-v0.3 | 0.256 | 0.244 | 0.036 |
| falcon3-7b__to__gemma-2-9b | 0.335 | 0.331 | 0.043 |

Spearman ρ = -0.017 over 9 pairs (need ≥ 0.5; low power): **not supported**.

## P5 (donor peak depth − recipient peak depth)

| pair | Δ [95% CI] | donor peak | recipient peak | grid max depth A, B |
|---|---|---|---|---|
| qwen2.5-7b__to__mistral-7b-v0.3 | +0.607 [+0.585, +0.656] | 0.982 | 0.375 | 1.00, 0.97 |
| qwen2.5-7b__to__gemma-2-9b | +0.560 [+0.512, +0.648] | 0.964 | 0.405 | 1.00, 0.98 |
| qwen2.5-7b__to__falcon3-7b | +0.607 [+0.571, +0.661] | 0.929 | 0.321 | 1.00, 1.00 |
| mistral-7b-v0.3__to__gemma-2-9b | +0.279 [+0.172, +0.341] | 0.644 | 0.364 | 0.97, 0.98 |
| mistral-7b-v0.3__to__falcon3-7b | +0.507 [+0.382, +0.562] | 0.766 | 0.259 | 0.97, 1.00 |
| gemma-2-9b__to__mistral-7b-v0.3 | +0.354 [+0.246, +0.460] | 0.717 | 0.363 | 0.98, 0.97 |
| gemma-2-9b__to__falcon3-7b | +0.435 [+0.263, +0.575] | 0.711 | 0.276 | 0.98, 1.00 |
| falcon3-7b__to__mistral-7b-v0.3 | +0.567 [+0.504, +0.622] | 0.952 | 0.385 | 1.00, 0.97 |
| falcon3-7b__to__gemma-2-9b | +0.446 [+0.423, +0.485] | 0.875 | 0.429 | 1.00, 0.98 |

Median Δ 0.507 (≥ 0.15), share Δ > 0 1.000 (≥ 0.75): **supported**.

Gate 2 (any of P1–P3 supported): False.
