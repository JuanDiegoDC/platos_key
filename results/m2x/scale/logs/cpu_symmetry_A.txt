# 1c. Symmetry of the two directions (variant A: A: outlier keys excluded from mean, rotation and scale; validation surfaces) — exploratory (after Milestone 2)

For the unordered pair X|Y both transfer surfaces are put on the plane (X depth, Y depth). Peaks follow Registration 2 (mean depth of cells ≥ 90% of the maximum). A symmetric score has one surface for both directions, so its mean peak distance is at least half the distance between the two transfer peaks, and its mean ρ over the two directions is at most sqrt((1 + c)/2), c = Spearman ρ between the two directions' surfaces. Antisymmetric share = (1 − c)/2. (excl.) = direction not among the included pairs.

## qwen | mistral

- qwen→mistral transfer peak at (qwen 0.88, mistral 0.35); mistral→qwen transfer peak at (qwen 0.46, mistral 0.75).
- Distance between the two peaks 0.578; half of it (lower bound on any symmetric score's mean peak distance) 0.289.
- Spearman ρ between the two directions' surfaces c = -0.158; bound on mean ρ 0.649; share of rank variance in the antisymmetric part 0.579.

| symmetric score | peak (qwen, mistral) | distance to qwen→mistral peak | distance to mistral→qwen peak | mean peak distance (bound 0.289) | ρ with qwen→mistral | ρ with mistral→qwen | mean ρ (bound 0.649) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.67, 0.53) | 0.274 | 0.305 | 0.290 | +0.218 | +0.233 | +0.226 |
| mknn/zscore | (0.81, 0.70) | 0.357 | 0.353 | 0.355 | +0.054 | +0.197 | +0.125 |
| cka/raw | (0.61, 0.49) | 0.307 | 0.296 | 0.301 | +0.269 | +0.319 | +0.294 |
| cka/zscore | (0.60, 0.52) | 0.324 | 0.270 | 0.297 | +0.156 | +0.271 | +0.214 |

## qwen | gemma

- qwen→gemma transfer peak at (qwen 0.75, gemma 0.35); gemma→qwen transfer peak at (qwen 0.44, gemma 0.76).
- Distance between the two peaks 0.516; half of it (lower bound on any symmetric score's mean peak distance) 0.258.
- Spearman ρ between the two directions' surfaces c = -0.107; bound on mean ρ 0.668; share of rank variance in the antisymmetric part 0.553.

| symmetric score | peak (qwen, gemma) | distance to qwen→gemma peak | distance to gemma→qwen peak | mean peak distance (bound 0.258) | ρ with qwen→gemma | ρ with gemma→qwen | mean ρ (bound 0.668) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.70, 0.62) | 0.281 | 0.294 | 0.287 | +0.230 | +0.256 | +0.243 |
| mknn/zscore | (0.72, 0.63) | 0.285 | 0.311 | 0.298 | +0.143 | +0.211 | +0.177 |
| cka/raw | (0.58, 0.56) | 0.271 | 0.245 | 0.258 | -0.299 | +0.252 | -0.023 |
| cka/zscore | (0.58, 0.54) | 0.254 | 0.263 | 0.258 | +0.125 | +0.329 | +0.227 |

## qwen | falcon

- qwen→falcon transfer peak at (qwen 0.67, falcon 0.31); falcon→qwen transfer peak at (qwen 0.46, falcon 0.85).
- Distance between the two peaks 0.578; half of it (lower bound on any symmetric score's mean peak distance) 0.289.
- Spearman ρ between the two directions' surfaces c = -0.053; bound on mean ρ 0.688; share of rank variance in the antisymmetric part 0.527.

| symmetric score | peak (qwen, falcon) | distance to qwen→falcon peak | distance to falcon→qwen peak | mean peak distance (bound 0.289) | ρ with qwen→falcon | ρ with falcon→qwen | mean ρ (bound 0.688) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.60, 0.55) | 0.247 | 0.332 | 0.290 | +0.452 | +0.381 | +0.416 |
| mknn/zscore | (0.67, 0.66) | 0.351 | 0.279 | 0.315 | +0.196 | +0.367 | +0.281 |
| cka/raw | (0.52, 0.63) | 0.345 | 0.236 | 0.290 | -0.742 | +0.342 | -0.200 |
| cka/zscore | (0.58, 0.67) | 0.365 | 0.222 | 0.293 | -0.116 | +0.480 | +0.182 |

## mistral | gemma

- mistral→gemma transfer peak at (mistral 0.62, gemma 0.35); gemma→mistral transfer peak at (mistral 0.36, gemma 0.70).
- Distance between the two peaks 0.433; half of it (lower bound on any symmetric score's mean peak distance) 0.217.
- Spearman ρ between the two directions' surfaces c = -0.126; bound on mean ρ 0.661; share of rank variance in the antisymmetric part 0.563.

| symmetric score | peak (mistral, gemma) | distance to mistral→gemma peak | distance to gemma→mistral peak | mean peak distance (bound 0.217) | ρ with mistral→gemma | ρ with gemma→mistral | mean ρ (bound 0.661) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.65, 0.73) | 0.378 | 0.289 | 0.333 | +0.052 | +0.132 | +0.092 |
| mknn/zscore | (0.71, 0.75) | 0.407 | 0.355 | 0.381 | +0.055 | +0.046 | +0.050 |
| cka/raw | (0.60, 0.66) | 0.311 | 0.240 | 0.276 | -0.416 | +0.117 | -0.150 |
| cka/zscore | (0.55, 0.59) | 0.246 | 0.221 | 0.233 | +0.029 | +0.121 | +0.075 |

## mistral | falcon

- mistral→falcon transfer peak at (mistral 0.73, falcon 0.30); falcon→mistral transfer peak at (mistral 0.35, falcon 0.82).
- Distance between the two peaks 0.645; half of it (lower bound on any symmetric score's mean peak distance) 0.323.
- Spearman ρ between the two directions' surfaces c = -0.227; bound on mean ρ 0.622; share of rank variance in the antisymmetric part 0.613.

| symmetric score | peak (mistral, falcon) | distance to mistral→falcon peak | distance to falcon→mistral peak | mean peak distance (bound 0.323) | ρ with mistral→falcon | ρ with falcon→mistral | mean ρ (bound 0.622) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.33, 0.47) | 0.436 | 0.351 | 0.394 | +0.251 | +0.307 | +0.279 |
| mknn/zscore | (0.58, 0.68) | 0.411 | 0.265 | 0.338 | +0.094 | +0.070 | +0.082 |
| cka/raw | (0.50, 0.78) | 0.531 | 0.155 | 0.343 | -0.746 | +0.216 | -0.265 |
| cka/zscore | (0.49, 0.67) | 0.443 | 0.205 | 0.324 | -0.187 | +0.271 | +0.042 |

## gemma | falcon

- gemma→falcon transfer peak at (gemma 0.73, falcon 0.32); falcon→gemma transfer peak at (gemma 0.38, falcon 0.85).
- Distance between the two peaks 0.630; half of it (lower bound on any symmetric score's mean peak distance) 0.315.
- Spearman ρ between the two directions' surfaces c = -0.196; bound on mean ρ 0.634; share of rank variance in the antisymmetric part 0.598.

| symmetric score | peak (gemma, falcon) | distance to gemma→falcon peak | distance to falcon→gemma peak | mean peak distance (bound 0.315) | ρ with gemma→falcon | ρ with falcon→gemma | mean ρ (bound 0.634) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.46, 0.51) | 0.328 | 0.345 | 0.337 | +0.310 | +0.264 | +0.287 |
| mknn/zscore | (0.72, 0.74) | 0.422 | 0.355 | 0.389 | +0.102 | +0.201 | +0.151 |
| cka/raw | (0.48, 0.54) | 0.324 | 0.329 | 0.326 | -0.389 | +0.401 | +0.006 |
| cka/zscore | (0.52, 0.70) | 0.432 | 0.204 | 0.318 | -0.221 | +0.349 | +0.064 |

