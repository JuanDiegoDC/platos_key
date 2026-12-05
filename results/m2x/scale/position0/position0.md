# Step 1. Subjects at sequence position 0 — exploratory (after Milestone 2)

A fact is at position 0 for a model when the last token of its subject is the first token of the sequence (a one-token subject at the start of the prompt, in a tokenizer that adds no BOS). Facts: primary facts the model recalls.

| model | facts | position 0 | share (%) | train | val | test |
|---|---|---|---|---|---|---|
| qwen | 1698 | 10 | 0.59 | 9 of 987 | 0 of 355 | 1 of 356 |
| mistral | 2675 | 0 | 0.00 | 0 of 1563 | 0 of 548 | 0 of 564 |
| gemma | 2536 | 0 | 0.00 | 0 of 1490 | 0 of 513 | 0 of 533 |
| falcon | 1647 | 16 | 0.97 | 10 of 966 | 2 of 336 | 4 of 345 |

By relation (relations with at least one position-0 fact in some model; position-0 facts of the relation's recalled facts, with train / val / test in brackets):

| relation | qwen | mistral | gemma | falcon |
|---|---|---|---|---|
| cf_capital | 1 of 56 (1 / 0 / 0) | 0 of 45 (0 / 0 / 0) | 0 of 43 (0 / 0 / 0) | 6 of 73 (4 / 1 / 1) |
| cf_located_in_admin_entity | 0 of 25 (0 / 0 / 0) | 0 of 33 (0 / 0 / 0) | 0 of 20 (0 / 0 / 0) | 1 of 32 (1 / 0 / 0) |
| company_hq | 2 of 312 (1 / 0 / 1) | 0 of 447 (0 / 0 / 0) | 0 of 438 (0 / 0 / 0) | 3 of 225 (2 / 1 / 0) |
| food_from_country | 1 of 7 (1 / 0 / 0) | 0 of 16 (0 / 0 / 0) | 0 of 12 (0 / 0 / 0) | 0 of 8 (0 / 0 / 0) |
| landmark_in_country | 1 of 542 (1 / 0 / 0) | 0 of 491 (0 / 0 / 0) | 0 of 519 (0 / 0 / 0) | 1 of 416 (0 / 0 / 1) |
| person_father | 2 of 109 (2 / 0 / 0) | 0 of 386 (0 / 0 / 0) | 0 of 365 (0 / 0 / 0) | 2 of 193 (2 / 0 / 0) |
| person_mother | 2 of 60 (2 / 0 / 0) | 0 of 226 (0 / 0 / 0) | 0 of 231 (0 / 0 / 0) | 1 of 95 (0 / 0 / 1) |
| superhero_person | 1 of 26 (1 / 0 / 0) | 0 of 38 (0 / 0 / 0) | 0 of 24 (0 / 0 / 0) | 2 of 14 (1 / 0 / 1) |

## Test transfer at the selected cell by position-0 status: Milestone 2 primary map (seeded completion)

Successes / test facts (%). Donor side: the donor fact's subject is at position 0 in the donor model (the key is read there). Recipient side: the recipient prompt's subject is at position 0 in the recipient model (the key is written there).

| pair | cell | all | donor at position 0 | donor elsewhere | recipient at position 0 | recipient elsewhere |
|---|---|---|---|---|---|---|
| qwen→mistral | (27, 10) | 66/278 (23.7) | 0/1 (0.0) | 66/277 (23.8) | 0 facts | 66/278 (23.7) |
| qwen→gemma | (26, 16) | 74/267 (27.7) | 0/1 (0.0) | 74/266 (27.8) | 0 facts | 74/267 (27.7) |
| qwen→falcon | (25, 9) | 74/210 (35.2) | 0 facts | 74/210 (35.2) | 0/2 (0.0) | 74/208 (35.6) |
| mistral→qwen | (20, 18) | 17/278 (6.1) | 0 facts | 17/278 (6.1) | 0 facts | 17/278 (6.1) |
| mistral→gemma | (20, 14) | 146/424 (34.4) | 0 facts | 146/424 (34.4) | 0 facts | 146/424 (34.4) |
| mistral→falcon | (24, 6) | 66/250 (26.4) | 0 facts | 66/250 (26.4) | 0 facts | 66/250 (26.4) |
| gemma→qwen | (24, 16) | 37/267 (13.9) | 0 facts | 37/267 (13.9) | 0/3 (0.0) | 37/264 (14.0) |
| gemma→mistral | (32, 10) | 134/424 (31.6) | 0 facts | 134/424 (31.6) | 0 facts | 134/424 (31.6) |
| gemma→falcon | (32, 6) | 84/242 (34.7) | 0 facts | 84/242 (34.7) | 0 facts | 84/242 (34.7) |
| falcon→qwen | (21, 14) | 24/210 (11.4) | 0/2 (0.0) | 24/208 (11.5) | 0 facts | 24/210 (11.4) |
| falcon→mistral | (26, 12) | 61/250 (24.4) | 0/2 (0.0) | 61/248 (24.6) | 0 facts | 61/250 (24.4) |
| falcon→gemma | (23, 16) | 80/242 (33.1) | 0 facts | 80/242 (33.1) | 0 facts | 80/242 (33.1) |

## Test transfer at the selected cell by position-0 status: span-restricted map, Frobenius scale (Block F 2d)

Successes / test facts (%). Donor side: the donor fact's subject is at position 0 in the donor model (the key is read there). Recipient side: the recipient prompt's subject is at position 0 in the recipient model (the key is written there).

| pair | cell | all | donor at position 0 | donor elsewhere | recipient at position 0 | recipient elsewhere |
|---|---|---|---|---|---|---|
| qwen→mistral | (27, 10) | 68/278 (24.5) | 0/1 (0.0) | 68/277 (24.5) | 0 facts | 68/278 (24.5) |
| qwen→gemma | (26, 16) | 74/267 (27.7) | 0/1 (0.0) | 74/266 (27.8) | 0 facts | 74/267 (27.7) |
| qwen→falcon | (26, 6) | 68/210 (32.4) | 0 facts | 68/210 (32.4) | 0/2 (0.0) | 68/208 (32.7) |
| mistral→qwen | (8, 17) | 29/278 (10.4) | 0 facts | 29/278 (10.4) | 0 facts | 29/278 (10.4) |
| mistral→gemma | (20, 14) | 148/424 (34.9) | 0 facts | 148/424 (34.9) | 0 facts | 148/424 (34.9) |
| mistral→falcon | (24, 7) | 73/250 (29.2) | 0 facts | 73/250 (29.2) | 0 facts | 73/250 (29.2) |
| gemma→qwen | (24, 14) | 42/267 (15.7) | 0 facts | 42/267 (15.7) | 0/3 (0.0) | 42/264 (15.9) |
| gemma→mistral | (32, 10) | 140/424 (33.0) | 0 facts | 140/424 (33.0) | 0 facts | 140/424 (33.0) |
| gemma→falcon | (34, 6) | 94/242 (38.8) | 0 facts | 94/242 (38.8) | 0 facts | 94/242 (38.8) |
| falcon→qwen | (4, 7) | 27/210 (12.9) | 0/2 (0.0) | 27/208 (13.0) | 0 facts | 27/210 (12.9) |
| falcon→mistral | (26, 12) | 63/250 (25.2) | 0/2 (0.0) | 63/248 (25.4) | 0 facts | 63/250 (25.2) |
| falcon→gemma | (23, 16) | 83/242 (34.3) | 0 facts | 83/242 (34.3) | 0 facts | 83/242 (34.3) |
