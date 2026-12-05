# 1c. Symmetry of the two directions (primary map, Milestone 2 validation surfaces) — exploratory (after Milestone 2)

For the unordered pair X|Y both transfer surfaces are put on the plane (X depth, Y depth). Peaks follow Registration 2 (mean depth of cells ≥ 90% of the maximum). A symmetric score has one surface for both directions, so its mean peak distance is at least half the distance between the two transfer peaks, and its mean ρ over the two directions is at most sqrt((1 + c)/2), c = Spearman ρ between the two directions' surfaces. Antisymmetric share = (1 − c)/2. (excl.) = direction not among the included pairs.

## qwen | mistral

- qwen→mistral transfer peak at (qwen 0.98, mistral 0.38); mistral→qwen (excl.) transfer peak at (qwen 0.67, mistral 0.69).
- Distance between the two peaks 0.446; half of it (lower bound on any symmetric score's mean peak distance) 0.223.
- Spearman ρ between the two directions' surfaces c = -0.370; bound on mean ρ 0.561; share of rank variance in the antisymmetric part 0.685.

| symmetric score | peak (qwen, mistral) | distance to qwen→mistral peak | distance to mistral→qwen peak | mean peak distance (bound 0.223) | ρ with qwen→mistral | ρ with mistral→qwen | mean ρ (bound 0.561) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.67, 0.53) | 0.349 | 0.166 | 0.257 | -0.185 | +0.303 | +0.059 |
| mknn/zscore | (0.81, 0.70) | 0.370 | 0.142 | 0.256 | -0.293 | +0.258 | -0.018 |
| cka/raw | (0.61, 0.49) | 0.393 | 0.208 | 0.300 | -0.114 | +0.356 | +0.121 |
| cka/zscore | (0.60, 0.52) | 0.406 | 0.182 | 0.294 | -0.157 | +0.261 | +0.052 |

## qwen | gemma

- qwen→gemma transfer peak at (qwen 0.96, gemma 0.40); gemma→qwen (excl.) transfer peak at (qwen 0.49, gemma 0.64).
- Distance between the two peaks 0.531; half of it (lower bound on any symmetric score's mean peak distance) 0.265.
- Spearman ρ between the two directions' surfaces c = -0.171; bound on mean ρ 0.644; share of rank variance in the antisymmetric part 0.585.

| symmetric score | peak (qwen, gemma) | distance to qwen→gemma peak | distance to gemma→qwen peak | mean peak distance (bound 0.265) | ρ with qwen→gemma | ρ with gemma→qwen | mean ρ (bound 0.644) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.70, 0.62) | 0.342 | 0.212 | 0.277 | -0.118 | +0.184 | +0.033 |
| mknn/zscore | (0.72, 0.63) | 0.330 | 0.234 | 0.282 | -0.174 | +0.114 | -0.030 |
| cka/raw | (0.58, 0.56) | 0.412 | 0.124 | 0.268 | -0.511 | +0.068 | -0.221 |
| cka/zscore | (0.58, 0.54) | 0.403 | 0.141 | 0.272 | -0.163 | +0.172 | +0.004 |

## qwen | falcon

- qwen→falcon transfer peak at (qwen 0.93, falcon 0.32); falcon→qwen (excl.) transfer peak at (qwen 0.57, falcon 0.79).
- Distance between the two peaks 0.586; half of it (lower bound on any symmetric score's mean peak distance) 0.293.
- Spearman ρ between the two directions' surfaces c = -0.137; bound on mean ρ 0.657; share of rank variance in the antisymmetric part 0.568.

| symmetric score | peak (qwen, falcon) | distance to qwen→falcon peak | distance to falcon→qwen peak | mean peak distance (bound 0.293) | ρ with qwen→falcon | ρ with falcon→qwen | mean ρ (bound 0.657) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.60, 0.55) | 0.403 | 0.238 | 0.320 | +0.225 | +0.559 | +0.392 |
| mknn/zscore | (0.67, 0.66) | 0.430 | 0.156 | 0.293 | +0.019 | +0.424 | +0.221 |
| cka/raw | (0.52, 0.63) | 0.506 | 0.166 | 0.336 | -0.723 | +0.165 | -0.279 |
| cka/zscore | (0.58, 0.67) | 0.489 | 0.118 | 0.304 | -0.286 | +0.458 | +0.086 |

## mistral | gemma

- mistral→gemma transfer peak at (mistral 0.64, gemma 0.36); gemma→mistral transfer peak at (mistral 0.36, gemma 0.72).
- Distance between the two peaks 0.451; half of it (lower bound on any symmetric score's mean peak distance) 0.225.
- Spearman ρ between the two directions' surfaces c = -0.129; bound on mean ρ 0.660; share of rank variance in the antisymmetric part 0.565.

| symmetric score | peak (mistral, gemma) | distance to mistral→gemma peak | distance to gemma→mistral peak | mean peak distance (bound 0.225) | ρ with mistral→gemma | ρ with gemma→mistral | mean ρ (bound 0.660) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.65, 0.73) | 0.367 | 0.284 | 0.326 | +0.044 | +0.116 | +0.080 |
| mknn/zscore | (0.71, 0.75) | 0.393 | 0.350 | 0.372 | +0.044 | +0.028 | +0.036 |
| cka/raw | (0.60, 0.66) | 0.303 | 0.241 | 0.272 | -0.420 | +0.117 | -0.151 |
| cka/zscore | (0.55, 0.59) | 0.242 | 0.230 | 0.236 | +0.018 | +0.104 | +0.061 |

## mistral | falcon

- mistral→falcon transfer peak at (mistral 0.77, falcon 0.26); falcon→mistral transfer peak at (mistral 0.39, falcon 0.95).
- Distance between the two peaks 0.791; half of it (lower bound on any symmetric score's mean peak distance) 0.395.
- Spearman ρ between the two directions' surfaces c = -0.327; bound on mean ρ 0.580; share of rank variance in the antisymmetric part 0.663.

| symmetric score | peak (mistral, falcon) | distance to mistral→falcon peak | distance to falcon→mistral peak | mean peak distance (bound 0.395) | ρ with mistral→falcon | ρ with falcon→mistral | mean ρ (bound 0.580) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.33, 0.47) | 0.484 | 0.483 | 0.483 | +0.267 | +0.217 | +0.242 |
| mknn/zscore | (0.58, 0.68) | 0.462 | 0.333 | 0.397 | +0.130 | +0.011 | +0.071 |
| cka/raw | (0.50, 0.78) | 0.583 | 0.209 | 0.396 | -0.743 | +0.344 | -0.200 |
| cka/zscore | (0.49, 0.67) | 0.496 | 0.300 | 0.398 | -0.146 | +0.249 | +0.051 |

## gemma | falcon

- gemma→falcon transfer peak at (gemma 0.71, falcon 0.28); falcon→gemma transfer peak at (gemma 0.43, falcon 0.88).
- Distance between the two peaks 0.663; half of it (lower bound on any symmetric score's mean peak distance) 0.331.
- Spearman ρ between the two directions' surfaces c = -0.192; bound on mean ρ 0.636; share of rank variance in the antisymmetric part 0.596.

| symmetric score | peak (gemma, falcon) | distance to gemma→falcon peak | distance to falcon→gemma peak | mean peak distance (bound 0.331) | ρ with gemma→falcon | ρ with falcon→gemma | mean ρ (bound 0.636) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.46, 0.51) | 0.346 | 0.365 | 0.355 | +0.275 | +0.171 | +0.223 |
| mknn/zscore | (0.72, 0.74) | 0.469 | 0.315 | 0.392 | +0.096 | +0.152 | +0.124 |
| cka/raw | (0.48, 0.54) | 0.346 | 0.344 | 0.345 | -0.206 | +0.546 | +0.170 |
| cka/zscore | (0.52, 0.70) | 0.468 | 0.195 | 0.331 | -0.204 | +0.366 | +0.081 |

