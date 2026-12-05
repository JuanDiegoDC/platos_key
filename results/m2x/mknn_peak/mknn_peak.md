# 1f. Where raw mutual kNN is highest — exploratory (after Milestone 2)

Highest cell of the raw mutual kNN surface (k = 10, cosine, validation facts; ties to the lowest layers). Plato's Key reports that the mutual-kNN-selected layers usually fall in the first 5% of depth. The first grid layer sits at depth 1/n_layers (0.036 for 28 layers, 0.031 for Mistral, 0.024 for Gemma), so only layer 0 is within 5%. (excl.) pairs use the transposed surface of the reverse direction.

| pair | highest cell (ℓA, ℓB) | donor depth | recipient depth | value | peak region (donor, recipient) | transfer peak (donor, recipient) |
|---|---|---|---|---|---|---|
| qwen→mistral | (19, 16) | 0.71 | 0.53 | 0.554 | (0.67, 0.53) | (0.98, 0.38) |
| qwen→gemma | (22, 28) | 0.82 | 0.69 | 0.579 | (0.70, 0.62) | (0.96, 0.40) |
| qwen→falcon | (14, 12) | 0.54 | 0.46 | 0.552 | (0.60, 0.55) | (0.93, 0.32) |
| mistral→qwen (excl.) | (16, 19) | 0.53 | 0.71 | 0.554 | (0.53, 0.67) | (0.69, 0.67) |
| mistral→gemma | (18, 28) | 0.59 | 0.69 | 0.574 | (0.65, 0.73) | (0.64, 0.36) |
| mistral→falcon | (6, 9) | 0.22 | 0.36 | 0.483 | (0.33, 0.47) | (0.77, 0.26) |
| gemma→qwen (excl.) | (28, 22) | 0.69 | 0.82 | 0.579 | (0.62, 0.70) | (0.64, 0.49) |
| gemma→mistral | (28, 18) | 0.69 | 0.59 | 0.574 | (0.73, 0.65) | (0.72, 0.36) |
| gemma→falcon | (8, 7) | 0.21 | 0.29 | 0.495 | (0.46, 0.51) | (0.71, 0.28) |
| falcon→qwen (excl.) | (12, 14) | 0.46 | 0.54 | 0.552 | (0.55, 0.60) | (0.79, 0.57) |
| falcon→mistral | (9, 6) | 0.36 | 0.22 | 0.483 | (0.47, 0.33) | (0.95, 0.39) |
| falcon→gemma | (7, 8) | 0.29 | 0.21 | 0.495 | (0.51, 0.46) | (0.88, 0.43) |

Highest cell within the first 5% of the recipient's depth: 0 of 12 pairs; of the donor's depth: 0 of 12.
