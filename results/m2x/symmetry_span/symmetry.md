# 1c. Symmetry of the two directions (span-restricted map, validation surfaces (step 2d)) — exploratory (after Milestone 2)

For the unordered pair X|Y both transfer surfaces are put on the plane (X depth, Y depth). Peaks follow Registration 2 (mean depth of cells ≥ 90% of the maximum). A symmetric score has one surface for both directions, so its mean peak distance is at least half the distance between the two transfer peaks, and its mean ρ over the two directions is at most sqrt((1 + c)/2), c = Spearman ρ between the two directions' surfaces. Antisymmetric share = (1 − c)/2. (excl.) = direction not among the included pairs.

## qwen | mistral

- qwen→mistral transfer peak at (qwen 1.00, mistral 0.38); mistral→qwen (excl.) transfer peak at (qwen 0.65, mistral 0.64).
- Distance between the two peaks 0.436; half of it (lower bound on any symmetric score's mean peak distance) 0.218.
- Spearman ρ between the two directions' surfaces c = -0.342; bound on mean ρ 0.574; share of rank variance in the antisymmetric part 0.671.

| symmetric score | peak (qwen, mistral) | distance to qwen→mistral peak | distance to mistral→qwen peak | mean peak distance (bound 0.218) | ρ with qwen→mistral | ρ with mistral→qwen | mean ρ (bound 0.574) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.67, 0.53) | 0.365 | 0.115 | 0.240 | -0.163 | +0.408 | +0.122 |
| mknn/zscore | (0.81, 0.70) | 0.379 | 0.167 | 0.273 | -0.263 | +0.345 | +0.041 |
| cka/raw | (0.61, 0.49) | 0.410 | 0.155 | 0.282 | -0.091 | +0.443 | +0.176 |
| cka/zscore | (0.60, 0.52) | 0.423 | 0.129 | 0.276 | -0.131 | +0.344 | +0.106 |

## qwen | gemma

- qwen→gemma transfer peak at (qwen 0.96, gemma 0.40); gemma→qwen (excl.) transfer peak at (qwen 0.56, gemma 0.60).
- Distance between the two peaks 0.445; half of it (lower bound on any symmetric score's mean peak distance) 0.222.
- Spearman ρ between the two directions' surfaces c = -0.166; bound on mean ρ 0.646; share of rank variance in the antisymmetric part 0.583.

| symmetric score | peak (qwen, gemma) | distance to qwen→gemma peak | distance to gemma→qwen peak | mean peak distance (bound 0.222) | ρ with qwen→gemma | ρ with gemma→qwen | mean ρ (bound 0.646) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.70, 0.62) | 0.342 | 0.141 | 0.242 | -0.115 | +0.338 | +0.111 |
| mknn/zscore | (0.72, 0.63) | 0.330 | 0.165 | 0.247 | -0.170 | +0.262 | +0.046 |
| cka/raw | (0.58, 0.56) | 0.412 | 0.040 | 0.226 | -0.514 | +0.134 | -0.190 |
| cka/zscore | (0.58, 0.54) | 0.403 | 0.060 | 0.231 | -0.167 | +0.313 | +0.073 |

## qwen | falcon

- qwen→falcon transfer peak at (qwen 0.95, falcon 0.29); falcon→qwen (excl.) transfer peak at (qwen 0.44, falcon 0.56).
- Distance between the two peaks 0.577; half of it (lower bound on any symmetric score's mean peak distance) 0.289.
- Spearman ρ between the two directions' surfaces c = -0.251; bound on mean ρ 0.612; share of rank variance in the antisymmetric part 0.626.

| symmetric score | peak (qwen, falcon) | distance to qwen→falcon peak | distance to falcon→qwen peak | mean peak distance (bound 0.289) | ρ with qwen→falcon | ρ with falcon→qwen | mean ρ (bound 0.612) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.60, 0.55) | 0.439 | 0.159 | 0.299 | +0.189 | +0.537 | +0.363 |
| mknn/zscore | (0.67, 0.66) | 0.469 | 0.253 | 0.361 | -0.007 | +0.441 | +0.217 |
| cka/raw | (0.52, 0.63) | 0.543 | 0.111 | 0.327 | -0.713 | +0.177 | -0.268 |
| cka/zscore | (0.58, 0.67) | 0.527 | 0.183 | 0.355 | -0.302 | +0.503 | +0.100 |

## mistral | gemma

- mistral→gemma transfer peak at (mistral 0.62, gemma 0.36); gemma→mistral transfer peak at (mistral 0.36, gemma 0.70).
- Distance between the two peaks 0.429; half of it (lower bound on any symmetric score's mean peak distance) 0.215.
- Spearman ρ between the two directions' surfaces c = -0.133; bound on mean ρ 0.658; share of rank variance in the antisymmetric part 0.567.

| symmetric score | peak (mistral, gemma) | distance to mistral→gemma peak | distance to gemma→mistral peak | mean peak distance (bound 0.215) | ρ with mistral→gemma | ρ with gemma→mistral | mean ρ (bound 0.658) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.65, 0.73) | 0.375 | 0.289 | 0.332 | +0.054 | +0.131 | +0.093 |
| mknn/zscore | (0.71, 0.75) | 0.404 | 0.355 | 0.380 | +0.057 | +0.045 | +0.051 |
| cka/raw | (0.60, 0.66) | 0.307 | 0.240 | 0.274 | -0.413 | +0.138 | -0.138 |
| cka/zscore | (0.55, 0.59) | 0.242 | 0.221 | 0.231 | +0.032 | +0.123 | +0.077 |

## mistral | falcon

- mistral→falcon transfer peak at (mistral 0.68, falcon 0.28); falcon→mistral transfer peak at (mistral 0.41, falcon 0.95).
- Distance between the two peaks 0.718; half of it (lower bound on any symmetric score's mean peak distance) 0.359.
- Spearman ρ between the two directions' surfaces c = -0.293; bound on mean ρ 0.594; share of rank variance in the antisymmetric part 0.647.

| symmetric score | peak (mistral, falcon) | distance to mistral→falcon peak | distance to falcon→mistral peak | mean peak distance (bound 0.359) | ρ with mistral→falcon | ρ with falcon→mistral | mean ρ (bound 0.594) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.33, 0.47) | 0.395 | 0.480 | 0.437 | +0.274 | +0.207 | +0.241 |
| mknn/zscore | (0.58, 0.68) | 0.411 | 0.316 | 0.364 | +0.117 | +0.005 | +0.061 |
| cka/raw | (0.50, 0.78) | 0.527 | 0.193 | 0.360 | -0.720 | +0.352 | -0.184 |
| cka/zscore | (0.49, 0.67) | 0.432 | 0.288 | 0.360 | -0.138 | +0.244 | +0.053 |

## gemma | falcon

- gemma→falcon transfer peak at (gemma 0.70, falcon 0.26); falcon→gemma transfer peak at (gemma 0.41, falcon 0.87).
- Distance between the two peaks 0.675; half of it (lower bound on any symmetric score's mean peak distance) 0.337.
- Spearman ρ between the two directions' surfaces c = -0.187; bound on mean ρ 0.637; share of rank variance in the antisymmetric part 0.594.

| symmetric score | peak (gemma, falcon) | distance to gemma→falcon peak | distance to falcon→gemma peak | mean peak distance (bound 0.337) | ρ with gemma→falcon | ρ with falcon→gemma | mean ρ (bound 0.637) |
|---|---|---|---|---|---|---|---|
| mknn/raw | (0.46, 0.51) | 0.350 | 0.363 | 0.356 | +0.279 | +0.164 | +0.221 |
| mknn/zscore | (0.72, 0.74) | 0.483 | 0.327 | 0.405 | +0.082 | +0.150 | +0.116 |
| cka/raw | (0.48, 0.54) | 0.351 | 0.343 | 0.347 | -0.296 | +0.555 | +0.130 |
| cka/zscore | (0.52, 0.70) | 0.477 | 0.199 | 0.338 | -0.195 | +0.368 | +0.087 |

