# Recall counts

Primary facts: 9032. Exploratory facts (relations below 20 effective answers, not used in any primary analysis): 2652.

## Per model (primary facts)

| model | recalled | recall | counterfact recalled | lre recalled | train | val | test | exploratory recalled |
|---|---|---|---|---|---|---|---|---|
| deepseek-7b | 1868 | 20.7% | 613/5119 (12.0%) | 1255/3913 (32.1%) | 1075 | 409 | 384 | 504 |
| llama-3.1-8b | 2988 | 33.1% | 1089/5119 (21.3%) | 1899/3913 (48.5%) | 1735 | 619 | 634 | 613 |
| olmo-2-7b | 2007 | 22.2% | 763/5119 (14.9%) | 1244/3913 (31.8%) | 1170 | 418 | 419 | 432 |
| qwen3-8b | 1639 | 18.1% | 572/5119 (11.2%) | 1067/3913 (27.3%) | 953 | 352 | 334 | 421 |

## Per pair, primary facts (flags: shared < 1500, test < 200)

Chance = sum of p_o^2 over the pair's test answers (pooled; and within relation, weighted by test facts, which matches the same-relation pairing).

| pair | shared | counterfact | lre | train | val | test | chance (pooled) | chance (within relation) | exploratory shared | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-7b|llama-3.1-8b | 1578 | 495 | 1083 | 907 | 346 | 325 | 0.0165 | 0.0875 | 409 | - |
| deepseek-7b|olmo-2-7b | 1342 | 422 | 920 | 771 | 295 | 276 | 0.0194 | 0.0980 | 292 | shared<1500 |
| deepseek-7b|qwen3-8b | 1115 | 305 | 810 | 647 | 243 | 225 | 0.0178 | 0.0999 | 318 | shared<1500 |
| llama-3.1-8b|olmo-2-7b | 1622 | 558 | 1064 | 938 | 343 | 341 | 0.0153 | 0.0885 | 340 | - |
| llama-3.1-8b|qwen3-8b | 1349 | 401 | 948 | 795 | 282 | 272 | 0.0155 | 0.0908 | 366 | shared<1500 |
| olmo-2-7b|qwen3-8b | 1191 | 374 | 817 | 693 | 257 | 241 | 0.0162 | 0.1019 | 292 | shared<1500 |

## Per relation (shared primary facts per pair)

| relation | deepseek-7b|llama-3.1-8b | deepseek-7b|olmo-2-7b | deepseek-7b|qwen3-8b | llama-3.1-8b|olmo-2-7b | llama-3.1-8b|qwen3-8b | olmo-2-7b|qwen3-8b |
|---|---|---|---|---|---|---|
| cf_capital | 43 | 48 | 34 | 51 | 35 | 48 |
| cf_country | 4 | 3 | 3 | 3 | 3 | 3 |
| cf_country_of_citizenship | 296 | 246 | 179 | 314 | 240 | 217 |
| cf_headquarters_location | 41 | 37 | 30 | 35 | 27 | 24 |
| cf_located_in_admin_entity | 10 | 8 | 3 | 15 | 9 | 10 |
| cf_location | 26 | 19 | 15 | 44 | 26 | 28 |
| cf_location_of_formation | 5 | 3 | 4 | 8 | 5 | 6 |
| cf_named_after | 0 | 0 | 0 | 1 | 0 | 1 |
| cf_place_of_birth | 36 | 28 | 16 | 52 | 35 | 21 |
| cf_place_of_death | 34 | 30 | 21 | 35 | 21 | 16 |
| company_hq | 286 | 216 | 226 | 264 | 283 | 209 |
| country_capital_city | 13 | 14 | 10 | 17 | 12 | 15 |
| country_largest_city | 20 | 24 | 8 | 20 | 6 | 8 |
| food_from_country | 5 | 6 | 1 | 11 | 2 | 2 |
| landmark_in_country | 557 | 504 | 455 | 540 | 494 | 441 |
| person_band_lead_singer | 2 | 2 | 1 | 3 | 1 | 1 |
| person_father | 107 | 84 | 54 | 108 | 73 | 63 |
| person_mother | 75 | 37 | 26 | 60 | 35 | 25 |
| person_university | 10 | 11 | 8 | 12 | 10 | 8 |
| pokemon_evolutions | 2 | 3 | 3 | 18 | 23 | 18 |
| superhero_archnemesis | 1 | 2 | 0 | 3 | 0 | 4 |
| superhero_person | 5 | 17 | 18 | 8 | 9 | 23 |
