# 1c. Symmetry of the two directions (variant B: B: span-restricted mean and rotation, median scale; validation surfaces) — exploratory (after Milestone 2)

For the unordered pair X|Y both transfer surfaces are put on the plane (X depth, Y depth). Peaks follow Registration 2 (mean depth of cells ≥ 90% of the maximum). A symmetric score has one surface for both directions, so its mean peak distance is at least half the distance between the two transfer peaks, and its mean ρ over the two directions is at most sqrt((1 + c)/2), c = Spearman ρ between the two directions' surfaces. Antisymmetric share = (1 − c)/2. (excl.) = direction not among the included pairs.

## qwen | mistral

- qwen→mistral transfer peak at (qwen 0.96, mistral 0.34); mistral→qwen transfer peak at (qwen 0.65, mistral 0.70).
- Distance between the two peaks 0.471; half of it (lower bound on any symmetric score's mean peak distance) 0.235.
- Spearman ρ between the two directions' surfaces c = -0.210; bound on mean ρ 0.628; share of rank variance in the antisymmetric part 0.605.

| symmetric score | peak (qwen, mistral) | distance to qwen→mistral peak | distance to mistral→qwen peak | mean peak distance (bound 0.235) | ρ with qwen→mistral | ρ with mistral→qwen | mean ρ (bound 0.628) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.67, 0.53) | 0.341 | 0.176 | 0.258 | +0.084 | +0.363 | +0.223 |
| mknn/zscore | (0.81, 0.70) | 0.387 | 0.161 | 0.274 | -0.046 | +0.285 | +0.120 |
| cka/raw | (0.61, 0.49) | 0.379 | 0.213 | 0.296 | +0.102 | +0.387 | +0.244 |
| cka/zscore | (0.60, 0.52) | 0.394 | 0.185 | 0.290 | +0.021 | +0.284 | +0.152 |

## qwen | gemma

- qwen→gemma transfer peak at (qwen 0.89, gemma 0.37); gemma→qwen (excl.) transfer peak at (qwen 0.66, gemma 0.81).
- Distance between the two peaks 0.501; half of it (lower bound on any symmetric score's mean peak distance) 0.251.
- Spearman ρ between the two directions' surfaces c = -0.163; bound on mean ρ 0.647; share of rank variance in the antisymmetric part 0.582.

| symmetric score | peak (qwen, gemma) | distance to qwen→gemma peak | distance to gemma→qwen peak | mean peak distance (bound 0.251) | ρ with qwen→gemma | ρ with gemma→qwen | mean ρ (bound 0.647) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.70, 0.62) | 0.321 | 0.191 | 0.256 | +0.092 | +0.282 | +0.187 |
| mknn/zscore | (0.72, 0.63) | 0.315 | 0.190 | 0.252 | +0.029 | +0.205 | +0.117 |
| cka/raw | (0.58, 0.56) | 0.366 | 0.261 | 0.314 | -0.488 | +0.198 | -0.145 |
| cka/zscore | (0.58, 0.54) | 0.354 | 0.281 | 0.317 | -0.039 | +0.268 | +0.114 |

## qwen | falcon

- qwen→falcon transfer peak at (qwen 0.85, falcon 0.33); falcon→qwen transfer peak at (qwen 0.61, falcon 0.83).
- Distance between the two peaks 0.556; half of it (lower bound on any symmetric score's mean peak distance) 0.278.
- Spearman ρ between the two directions' surfaces c = -0.011; bound on mean ρ 0.703; share of rank variance in the antisymmetric part 0.506.

| symmetric score | peak (qwen, falcon) | distance to qwen→falcon peak | distance to falcon→qwen peak | mean peak distance (bound 0.278) | ρ with qwen→falcon | ρ with falcon→qwen | mean ρ (bound 0.703) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.60, 0.55) | 0.335 | 0.282 | 0.309 | +0.354 | +0.526 | +0.440 |
| mknn/zscore | (0.67, 0.66) | 0.381 | 0.177 | 0.279 | +0.122 | +0.412 | +0.267 |
| cka/raw | (0.52, 0.63) | 0.440 | 0.223 | 0.331 | -0.784 | +0.176 | -0.304 |
| cka/zscore | (0.58, 0.67) | 0.430 | 0.166 | 0.298 | -0.203 | +0.475 | +0.136 |

## mistral | gemma

- mistral→gemma transfer peak at (mistral 0.62, gemma 0.36); gemma→mistral transfer peak at (mistral 0.36, gemma 0.69).
- Distance between the two peaks 0.421; half of it (lower bound on any symmetric score's mean peak distance) 0.210.
- Spearman ρ between the two directions' surfaces c = -0.120; bound on mean ρ 0.663; share of rank variance in the antisymmetric part 0.560.

| symmetric score | peak (mistral, gemma) | distance to mistral→gemma peak | distance to gemma→mistral peak | mean peak distance (bound 0.210) | ρ with mistral→gemma | ρ with gemma→mistral | mean ρ (bound 0.663) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.65, 0.73) | 0.372 | 0.291 | 0.331 | +0.052 | +0.138 | +0.095 |
| mknn/zscore | (0.71, 0.75) | 0.402 | 0.358 | 0.380 | +0.055 | +0.051 | +0.053 |
| cka/raw | (0.60, 0.66) | 0.304 | 0.240 | 0.272 | -0.415 | +0.107 | -0.154 |
| cka/zscore | (0.55, 0.59) | 0.238 | 0.219 | 0.229 | +0.029 | +0.125 | +0.077 |

## mistral | falcon

- mistral→falcon transfer peak at (mistral 0.75, falcon 0.30); falcon→mistral transfer peak at (mistral 0.36, falcon 0.84).
- Distance between the two peaks 0.670; half of it (lower bound on any symmetric score's mean peak distance) 0.335.
- Spearman ρ between the two directions' surfaces c = -0.246; bound on mean ρ 0.614; share of rank variance in the antisymmetric part 0.623.

| symmetric score | peak (mistral, falcon) | distance to mistral→falcon peak | distance to falcon→mistral peak | mean peak distance (bound 0.335) | ρ with mistral→falcon | ρ with falcon→mistral | mean ρ (bound 0.614) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.33, 0.47) | 0.454 | 0.369 | 0.412 | +0.252 | +0.300 | +0.276 |
| mknn/zscore | (0.58, 0.68) | 0.421 | 0.271 | 0.346 | +0.091 | +0.066 | +0.079 |
| cka/raw | (0.50, 0.78) | 0.542 | 0.156 | 0.349 | -0.734 | +0.229 | -0.252 |
| cka/zscore | (0.49, 0.67) | 0.456 | 0.214 | 0.335 | -0.182 | +0.269 | +0.044 |

## gemma | falcon

- gemma→falcon transfer peak at (gemma 0.72, falcon 0.32); falcon→gemma transfer peak at (gemma 0.40, falcon 0.84).
- Distance between the two peaks 0.616; half of it (lower bound on any symmetric score's mean peak distance) 0.308.
- Spearman ρ between the two directions' surfaces c = -0.203; bound on mean ρ 0.631; share of rank variance in the antisymmetric part 0.602.

| symmetric score | peak (gemma, falcon) | distance to gemma→falcon peak | distance to falcon→gemma peak | mean peak distance (bound 0.308) | ρ with gemma→falcon | ρ with falcon→gemma | mean ρ (bound 0.631) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.46, 0.51) | 0.325 | 0.338 | 0.331 | +0.303 | +0.258 | +0.281 |
| mknn/zscore | (0.72, 0.74) | 0.425 | 0.335 | 0.380 | +0.095 | +0.200 | +0.147 |
| cka/raw | (0.48, 0.54) | 0.321 | 0.320 | 0.321 | -0.365 | +0.439 | +0.037 |
| cka/zscore | (0.52, 0.70) | 0.432 | 0.188 | 0.310 | -0.221 | +0.351 | +0.065 |

