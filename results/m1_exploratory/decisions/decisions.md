# Registration 2 decisions (EXPLORATORY)

**Exploratory under Registrations 1 and 2: these are Milestone 1 pairs (pilot data), not the confirmatory Milestone 2 set. Thresholds are applied only to rehearse the analysis.**

## Per pair (Registration 2 criteria)

| pair | test facts | transfer | best control | self-swap | selected (depth) | criteria | included |
|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b__to__llama-3.2-3b | 210 | 0.411 | 0.005 | 0.585 | 15, 10 (0.57, 0.39) | pass | yes |
| granite-3.1-2b__to__llama-3.2-3b | 269 | 0.363 | 0.007 | 0.524 | 22, 10 (0.57, 0.39) | pass | yes |
| llama-3.2-3b__to__qwen2.5-1.5b | 210 | 0.304 | 0.019 | 0.329 | 21, 6 (0.79, 0.25) | pass | yes |
| llama-3.2-3b__to__granite-3.1-2b | 269 | 0.322 | 0.007 | 0.341 | 18, 12 (0.68, 0.33) | pass | yes |

Gate 1b: {'evaluated': False, 'reason': '4 pairs given; Gate 1b needs the 12 Milestone 2 pairs'}

## P1 (mutual kNN, raw vs z-scored)

| pair | dist raw | dist z | ρ raw | ρ z |
|---|---|---|---|---|
| qwen2.5-1.5b__to__llama-3.2-3b | 0.571 | 0.041 | 0.480 | 0.476 |
| granite-3.1-2b__to__llama-3.2-3b | 0.226 | 0.228 | 0.346 | 0.324 |
| llama-3.2-3b__to__qwen2.5-1.5b | 0.782 | 0.416 | 0.321 | 0.462 |
| llama-3.2-3b__to__granite-3.1-2b | 0.191 | 0.178 | 0.422 | 0.452 |

Median distance shrink 0.196 (need ≥ 0.10), median ρ rise 0.073 (need ≥ 0.20): **not supported**.

## P2 (RPA)

| pair | ρ RPA | ρ mkNN raw | RPA cell | test at RPA cell | test at val cell |
|---|---|---|---|---|---|
| qwen2.5-1.5b__to__llama-3.2-3b | 0.561 | 0.480 | [9, 13] | 0.261 | 0.411 |
| granite-3.1-2b__to__llama-3.2-3b | 0.478 | 0.346 | [24, 15] | 0.037 | 0.363 |
| llama-3.2-3b__to__qwen2.5-1.5b | 0.566 | 0.321 | [18, 16] | 0.256 | 0.304 |
| llama-3.2-3b__to__granite-3.1-2b | 0.623 | 0.422 | [18, 18] | 0.236 | 0.322 |

(a) median ρ 0.564 (≥ 0.70: False); (b) share with gap ≥ 0.30 0.000; (c) share within 5 points 0.250: **not supported**.

## P3 (probe − PCA restricted transfer, test)

| pair | k=8 | k=16 | k=32 | k=64 | k=128 | k=256 |
|---|---|---|---|---|---|---|
| qwen2.5-1.5b__to__llama-3.2-3b | +0.005 | -0.053 | -0.111 | -0.184 | -0.251 | -0.246 |
| granite-3.1-2b__to__llama-3.2-3b | +0.019 | +0.026 | -0.041 | -0.116 | -0.120 | -0.135 |
| llama-3.2-3b__to__qwen2.5-1.5b | +0.034 | +0.034 | +0.010 | +0.010 | -0.048 | +nan |
| llama-3.2-3b__to__granite-3.1-2b | -0.004 | -0.011 | -0.064 | -0.094 | -0.187 | +nan |

Share of pairs ≥ 5 points at every k ≤ 64: 0.000; median-pair difference at k = 32: -0.052 [-0.077, -0.026]: **not supported**.

## P4 (ridge − rotation vs spectral mismatch)

| pair | ridge | rotation | mismatch |
|---|---|---|---|
| qwen2.5-1.5b__to__llama-3.2-3b | 0.391 | 0.411 | 0.054 |
| granite-3.1-2b__to__llama-3.2-3b | 0.348 | 0.363 | 0.041 |
| llama-3.2-3b__to__qwen2.5-1.5b | 0.329 | 0.304 | 0.030 |
| llama-3.2-3b__to__granite-3.1-2b | 0.288 | 0.322 | 0.009 |

Spearman ρ = 0.200 over 4 pairs (need ≥ 0.5; low power): **not supported**.

## P5 (donor peak depth − recipient peak depth)

| pair | Δ [95% CI] | donor peak | recipient peak | grid max depth A, B |
|---|---|---|---|---|
| qwen2.5-1.5b__to__llama-3.2-3b | +0.148 [+0.088, +0.214] | 0.517 | 0.369 | 0.68, 0.68 |
| granite-3.1-2b__to__llama-3.2-3b | +0.278 [+0.232, +0.325] | 0.618 | 0.340 | 0.68, 0.68 |
| llama-3.2-3b__to__qwen2.5-1.5b | +0.476 [+0.338, +0.548] | 0.777 | 0.301 | 1.00, 0.68 |
| llama-3.2-3b__to__granite-3.1-2b | +0.357 [+0.298, +0.412] | 0.727 | 0.370 | 1.00, 0.68 |

Median Δ 0.317 (≥ 0.15), share Δ > 0 1.000 (≥ 0.75): **supported**.

Gate 2 (any of P1–P3 supported): False.
