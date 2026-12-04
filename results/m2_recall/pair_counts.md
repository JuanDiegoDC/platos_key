# Recall counts

Primary facts: 9032. Exploratory facts (relations below 20 effective answers, not used in any primary analysis): 2652.

## Per model (primary facts)

| model | recalled | recall | counterfact recalled | lre recalled | train | val | test | exploratory recalled |
|---|---|---|---|---|---|---|---|---|
| falcon3-7b | 1647 | 18.2% | 623/5119 (12.2%) | 1024/3913 (26.2%) | 966 | 336 | 345 | 375 |
| gemma-2-9b | 2536 | 28.1% | 842/5119 (16.4%) | 1694/3913 (43.3%) | 1490 | 513 | 533 | 362 |
| mistral-7b-v0.3 | 2675 | 29.6% | 963/5119 (18.8%) | 1712/3913 (43.8%) | 1563 | 548 | 564 | 599 |
| qwen2.5-7b | 1698 | 18.8% | 573/5119 (11.2%) | 1125/3913 (28.8%) | 987 | 355 | 356 | 623 |

## Per pair, primary facts (flags: shared < 1500, test < 200)

Chance = sum of p_o^2 over the pair's test answers (pooled; and within relation, weighted by test facts, which matches the same-relation pairing).

| pair | shared | counterfact | lre | train | val | test | chance (pooled) | chance (within relation) | exploratory shared | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| falcon3-7b|gemma-2-9b | 1210 | 423 | 787 | 719 | 245 | 246 | 0.0146 | 0.0979 | 223 | shared<1500 |
| falcon3-7b|mistral-7b-v0.3 | 1233 | 437 | 796 | 727 | 254 | 252 | 0.0148 | 0.1028 | 331 | shared<1500 |
| falcon3-7b|qwen2.5-7b | 1045 | 342 | 703 | 622 | 211 | 212 | 0.0170 | 0.1055 | 332 | shared<1500 |
| gemma-2-9b|mistral-7b-v0.3 | 2036 | 665 | 1371 | 1186 | 425 | 425 | 0.0094 | 0.0663 | 315 | - |
| gemma-2-9b|qwen2.5-7b | 1266 | 377 | 889 | 735 | 262 | 269 | 0.0128 | 0.0875 | 297 | shared<1500 |
| mistral-7b-v0.3|qwen2.5-7b | 1319 | 414 | 905 | 761 | 279 | 279 | 0.0134 | 0.0854 | 501 | shared<1500 |

## Per relation (shared primary facts per pair)

| relation | falcon3-7b|gemma-2-9b | falcon3-7b|mistral-7b-v0.3 | falcon3-7b|qwen2.5-7b | gemma-2-9b|mistral-7b-v0.3 | gemma-2-9b|qwen2.5-7b | mistral-7b-v0.3|qwen2.5-7b |
|---|---|---|---|---|---|---|
| cf_capital | 35 | 33 | 50 | 36 | 31 | 28 |
| cf_country | 3 | 3 | 3 | 3 | 3 | 3 |
| cf_country_of_citizenship | 249 | 265 | 179 | 399 | 222 | 259 |
| cf_headquarters_location | 26 | 26 | 24 | 30 | 28 | 29 |
| cf_located_in_admin_entity | 7 | 12 | 13 | 14 | 10 | 10 |
| cf_location | 26 | 23 | 28 | 38 | 28 | 27 |
| cf_location_of_formation | 1 | 1 | 1 | 15 | 4 | 6 |
| cf_named_after | 2 | 1 | 1 | 1 | 1 | 1 |
| cf_place_of_birth | 37 | 36 | 18 | 90 | 29 | 27 |
| cf_place_of_death | 37 | 37 | 25 | 39 | 21 | 24 |
| company_hq | 207 | 206 | 185 | 396 | 286 | 291 |
| country_capital_city | 6 | 10 | 19 | 5 | 6 | 8 |
| country_largest_city | 21 | 22 | 11 | 19 | 10 | 11 |
| food_from_country | 7 | 8 | 5 | 12 | 5 | 7 |
| landmark_in_country | 318 | 307 | 367 | 412 | 408 | 395 |
| person_band_lead_singer | 4 | 4 | 0 | 7 | 0 | 0 |
| person_father | 140 | 147 | 67 | 293 | 83 | 96 |
| person_mother | 67 | 66 | 29 | 154 | 46 | 44 |
| person_university | 6 | 5 | 5 | 13 | 7 | 7 |
| pokemon_evolutions | 5 | 6 | 5 | 36 | 27 | 27 |
| superhero_archnemesis | 3 | 5 | 0 | 7 | 0 | 1 |
| superhero_person | 3 | 10 | 10 | 17 | 11 | 18 |
